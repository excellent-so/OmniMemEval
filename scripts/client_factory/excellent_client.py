"""Excellent, local: Excellent's memory engine run as a command-line program on this machine.

Excellent's memory (the app calls the feature Recall) indexes coding-agent session logs on the machine where it runs and answers a question with
a reading packet: whole past sessions, dated and in time order, cut to a token budget. It calls no
generative model and no embedding model to store or to search (keyword ranking over the original
words), so the baseline's memory-service model does not apply.

How the harness maps onto it. Every ``user_id`` gets its own folder under ``EXCELLENT_WORK_DIR`` that
serves as a private home and state folder for the engine, so one user's search never reads another
user's sessions.

- ``add`` writes one session as one session log in that home, in the JSON Lines shape the engine reads
  from Claude Code (one line per message: role, text, time), then runs ``excellent-engine recall
  ingest`` until it reports nothing left, so the session is searchable when ``add`` returns. Each
  message keeps its ``chat_time``; messages that share a time are spaced 1 ms apart so their order
  survives. Empty messages are skipped.
- ``search`` runs ``excellent-engine recall context`` with the question
  verbatim, ``--scope all`` and ``--as-of`` one day after the newest stored message (a question is
  asked just after the history it is about). The packet text is returned as one block. The
  harness's ``top_k`` is not passed: the token budget decides how much comes back.
- ``delete`` removes the user's folder.

Configurable env vars:
    EXCELLENT_ENGINE           - path to the ``excellent-engine`` program (required)
    EXCELLENT_WORK_DIR         - folder for the per-user homes and indexes (required)
    EXCELLENT_BUDGET           - ``--budget`` in tokens; unset, the engine's default (25,000)
    EXCELLENT_AS_OF            - which history the question may see (``--as-of``):
                                 ``last+1d`` (default): one day after the newest stored message
                                 ``now``: the engine's own clock
                                 ``question``: the question's own date and time (LongMemEval ``question_date``)
                                 ``question-eod``: the end (23:59:59 UTC) of the question's own day
                                 Both ``question`` modes fall back to ``last+1d`` when the harness gives no
                                 question date (BEAM has none) and fail on a date that cannot be read.
    EXCELLENT_ASKED_AT         - ``off`` (default) or ``question``: with ``question`` and an engine that has
                                 ``--asked-at``, the question's own date is also passed as ``--asked-at`` (it
                                 sets when the question is asked, not which history is visible)
    EXCELLENT_TIMEOUT_SECONDS  - per engine call (default 1800)

The engine runs with a scrubbed environment. Exactly one thing crosses it: every other ``EXCELLENT_*``
variable set when the harness starts (this includes ``EXCELLENT_RECALL_*`` feature flags) is passed to the
engine unchanged, so default-off engine flags can be switched on for a run. The names above, and the
folder variables the adapter sets itself, never pass through from the outside. What was passed is written
to ``<EXCELLENT_WORK_DIR>/engine-env.json`` so a run records its flags.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from functools import cached_property
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .base_client import env_float, env_str, require_env

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_FALLBACK_TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)
# LongMemEval question_date, e.g. "2023/04/10 (Mon) 23:07"; ISO forms are read by _parse_time.
_LME_DATE = re.compile(r"^\s*(\d{4})/(\d{2})/(\d{2})(?:\s*\([A-Za-z]{3}\))?(?:\s+(\d{2}):(\d{2})(?::(\d{2}))?)?\s*$")
AS_OF_MODES = ("last+1d", "now", "question", "question-eod")
# Outside variables that cross the environment scrub: this prefix only, minus the names the adapter owns.
PASSTHROUGH_PREFIX = "EXCELLENT_"
ADAPTER_OWNED = frozenset({
    "EXCELLENT_ENGINE", "EXCELLENT_WORK_DIR", "EXCELLENT_BUDGET", "EXCELLENT_AS_OF", "EXCELLENT_ASKED_AT",
    "EXCELLENT_TIMEOUT_SECONDS", "EXCELLENT_HOME_OVERRIDE", "EXCELLENT_STATE_DIR", "EXCELLENT_DATA_DIR",
})


def _name(value: str) -> str:
    """A file-name-safe, collision-free name for a user or session id."""
    text = str(value)
    safe = _SAFE.sub("_", text).strip("._")[:80] or "x"
    return f"{safe}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def _parse_time(value) -> datetime | None:
    if not value:
        return None
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _iso(when: datetime) -> str:
    return when.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def question_time(value) -> datetime | None:
    """The question's own date as a UTC time, or None when it is missing; ValueError when it cannot be read."""
    if not value:
        return None
    m = _LME_DATE.match(str(value))
    if m:
        y, mo, d, h, mi, sec = (int(g) if g else 0 for g in m.groups())
        return datetime(y, mo, d, h, mi, sec, tzinfo=timezone.utc)  # ValueError on an impossible date
    when = _parse_time(value)
    if when is None:
        raise ValueError(f"excellent: cannot read the question date {value!r}")
    return when.astimezone(timezone.utc)


def passthrough_env(source=None) -> dict:
    """The outside ``EXCELLENT_*`` variables that reach the engine (allow-list by prefix)."""
    source = os.environ if source is None else source
    return {k: v for k, v in sorted(source.items())
            if k.startswith(PASSTHROUGH_PREFIX) and k not in ADAPTER_OWNED}


class ExcellentClient:
    def __init__(self):
        self.engine = require_env("EXCELLENT_ENGINE")
        if not os.access(self.engine, os.X_OK):
            raise ValueError(f"EXCELLENT_ENGINE is not an executable file: {self.engine}")
        self.root = Path(require_env("EXCELLENT_WORK_DIR")).resolve()
        budget = env_str("EXCELLENT_BUDGET", "")
        if budget and (not budget.isdigit() or int(budget) <= 0):
            raise ValueError("EXCELLENT_BUDGET must be a positive whole number of tokens")
        self.budget = int(budget) if budget else None
        self.as_of = env_str("EXCELLENT_AS_OF", "last+1d")
        if self.as_of not in AS_OF_MODES:
            raise ValueError("EXCELLENT_AS_OF must be one of " + ", ".join(AS_OF_MODES))
        self.asked_at_mode = env_str("EXCELLENT_ASKED_AT", "off")
        if self.asked_at_mode not in ("off", "question"):
            raise ValueError("EXCELLENT_ASKED_AT must be off or question")
        self.passthrough = passthrough_env()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "engine-env.json").write_text(json.dumps(
            {"passed_to_engine": self.passthrough, "as_of": self.as_of, "asked_at": self.asked_at_mode,
             "budget": self.budget}, indent=1, sort_keys=True))
        self.timeout = env_float("EXCELLENT_TIMEOUT_SECONDS", 1800.0, min_value=1)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    # ── per-user folders ────────────────────────────────────────────────

    def place(self, user_id) -> Path:
        return self.root / _name(user_id)

    def environment(self, place: Path) -> dict:
        dirs = {k: place / k for k in ("home", "state", "data", "tmp", "cache", "config")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return {
            **self.passthrough,
            "PATH": "/usr/bin:/bin", "TZ": "UTC", "LANG": "C.UTF-8",
            "HOME": str(dirs["home"]), "EXCELLENT_HOME_OVERRIDE": str(dirs["home"]),
            "EXCELLENT_STATE_DIR": str(dirs["state"]), "EXCELLENT_DATA_DIR": str(dirs["data"]),
            "TMPDIR": str(dirs["tmp"]), "XDG_CACHE_HOME": str(dirs["cache"]),
            "XDG_CONFIG_HOME": str(dirs["config"]), "XDG_DATA_HOME": str(dirs["data"]),
            "XDG_STATE_HOME": str(dirs["state"]),
        }

    def _lock(self, user_id) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(str(user_id), threading.Lock())

    class _FileLock:
        """Serializes one user's writes and ingests across harness processes."""

        def __init__(self, path: Path):
            self.path = path

        def __enter__(self):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(self.path, "a")
            fcntl.flock(self.f, fcntl.LOCK_EX)
            return self

        def __exit__(self, *exc):
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()

    def run(self, place: Path, *args: str) -> dict:
        """One engine call; its JSON reply, or a RuntimeError naming what failed."""
        try:
            proc = subprocess.run(
                [self.engine, "recall", *args, "--json"], cwd=place, env=self.environment(place),
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"recall {args[0]} timed out after {self.timeout:.0f} s") from exc
        try:
            reply = json.loads(proc.stdout)
        except ValueError:
            reply = None
        if proc.returncode != 0 or not isinstance(reply, dict) or reply.get("ok") is not True:
            detail = (reply or {}).get("error") if isinstance(reply, dict) else proc.stderr[-300:]
            raise RuntimeError(f"recall {args[0]} failed (exit {proc.returncode}): {detail}")
        return reply

    # ── harness API ─────────────────────────────────────────────────────

    def add(self, messages, user_id, session_key=None, **_kw):
        place = self.place(user_id)
        logs = place / "home" / ".claude" / "projects" / "omnimemeval"
        with self._lock(user_id), self._FileLock(place / ".lock"):
            logs.mkdir(parents=True, exist_ok=True)
            meta_path = place / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": 0, "last": None}
            meta["sessions"] += 1
            sid = _name(session_key) if session_key is not None else f"session-{meta['sessions']:06d}"
            path = logs / f"{sid}.jsonl"
            if path.exists():
                raise RuntimeError(f"excellent: session {session_key!r} was already added for {user_id!r}")
            lines, previous, last = [], None, _parse_time(meta["last"])
            for m in messages:
                body = str(m.get("content") or "")
                if not body.strip():
                    continue
                when = _parse_time(m.get("chat_time")) or previous or _FALLBACK_TIME
                if previous is not None and when <= previous:
                    when = previous + timedelta(milliseconds=1)
                previous = when
                last = when if last is None or when > last else last
                role = "assistant" if m.get("role") == "assistant" else "user"
                lines.append(json.dumps({
                    "type": role, "message": {"role": role, "content": body}, "timestamp": _iso(when),
                    "sessionId": sid, "cwd": "/omnimemeval",
                }, ensure_ascii=False))
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            os.replace(tmp, path)
            meta["last"] = _iso(last) if last else None
            meta["dirty"] = True
            meta_path.write_text(json.dumps(meta))
            self._ingest(place)
        return {"messages": len(lines), "session": sid}

    def _ingest(self, place: Path) -> None:
        meta_path = place / "meta.json"
        meta = json.loads(meta_path.read_text())
        if not meta.get("dirty"):
            return
        for _ in range(10_000):
            if not self.run(place, "ingest").get("more"):
                break
        else:
            raise RuntimeError("excellent: recall ingest did not finish")
        meta["dirty"] = False
        meta_path.write_text(json.dumps(meta))

    def as_of_value(self, place: Path, question_date=None) -> str | None:
        if self.as_of == "now":
            return None
        if self.as_of in ("question", "question-eod"):
            asked = question_time(question_date)
            if asked is not None:
                if self.as_of == "question-eod":
                    asked = asked.replace(hour=23, minute=59, second=59, microsecond=0)
                return _iso(asked)
        last = _parse_time(json.loads((place / "meta.json").read_text()).get("last"))
        return _iso(last + timedelta(days=1)) if last else None

    @cached_property
    def has_asked_at(self) -> bool:
        """Whether this engine's ``recall context`` has ``--asked-at`` (checked once, from its help)."""
        try:
            proc = subprocess.run(
                [self.engine, "recall", "context", "--help"], cwd=self.root,
                env={**self.passthrough, "PATH": "/usr/bin:/bin", "TZ": "UTC", "LANG": "C.UTF-8"},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return "--asked-at" in (proc.stdout + proc.stderr)

    def context_args(self, query: str, as_of: str | None, asked_at: str | None = None) -> list[str]:
        args = ["context", "--query=" + query, "--scope", "all"]
        if as_of:
            args += ["--as-of", as_of]
        if asked_at:
            args += ["--asked-at", asked_at]
        if self.budget:
            args += ["--budget", str(self.budget)]
        return args

    def search(self, query, user_id, top_k=20, question_date=None, **_kw):
        place = self.place(user_id)
        if not (place / "meta.json").exists():
            return []
        with self._lock(user_id), self._FileLock(place / ".lock"):
            self._ingest(place)  # only if an earlier add stopped before its session was indexed
            asked_at = None
            if self.asked_at_mode == "question" and question_date:
                when = question_time(question_date)
                if when is not None and self.has_asked_at:
                    asked_at = _iso(when)  # an older engine has no --asked-at: date by --as-of, as before
            reply = self.run(place, *self.context_args(query, self.as_of_value(place, question_date), asked_at))
        text = reply.get("text") or ""
        return [text] if text.strip() else []

    def delete(self, user_id):
        place = self.place(user_id)
        if place.parent != self.root:
            raise RuntimeError("excellent: refusing to delete outside EXCELLENT_WORK_DIR")
        with self._lock(user_id):
            shutil.rmtree(place, ignore_errors=True)
        return {"deleted": str(user_id)}
