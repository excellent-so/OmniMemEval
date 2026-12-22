"""Excellent Recall, local: the Recall engine run as a command-line program on this machine.

Recall indexes coding-agent session logs on the machine where it runs and answers a question with
a reading packet: whole past sessions, dated and in time order, cut to a token budget. It calls no
generative model and no embedding model to store or to search (keyword ranking over the original
words), so the baseline's memory-service model does not apply.

How the harness maps onto it. Every ``user_id`` gets its own folder under ``RECALL_WORK_DIR`` that
serves as a private home and state folder for the engine, so one user's search never reads another
user's sessions.

- ``add`` writes one session as one session log in that home, in the JSON Lines shape Recall reads
  from Claude Code (one line per message: role, text, time), then runs ``excellent-engine recall
  ingest`` until it reports nothing left, so the session is searchable when ``add`` returns. Each
  message keeps its ``chat_time``; messages that share a time are spaced 1 ms apart so their order
  survives. Empty messages are skipped.
- ``search`` runs ``excellent-engine recall context`` with the question
  verbatim, ``--scope all`` and ``--as-of`` one day after the newest stored message (a question is
  asked just after the history it is about). The packet text is returned as one block. The
  harness's ``top_k`` is not passed: the token budget decides how much comes back.
- When the harness supplies the question's own date (LongMemEval ``question_date``), ``search`` also
  passes it as ``--asked-at`` if this engine has that option. It sets when the question is asked
  (the packet's question date and day counts) and does not change which history is visible: that
  stays ``--as-of``. An engine without ``--asked-at``, or ``RECALL_ASKED_AT=off``, behaves as before.
- ``delete`` removes the user's folder.

Configurable env vars:
    RECALL_ENGINE           - path to the ``excellent-engine`` program (required)
    RECALL_WORK_DIR         - folder for the per-user homes and indexes (required)
    RECALL_BUDGET           - ``--budget`` in tokens; unset, the engine's default (25,000)
    RECALL_AS_OF            - ``last+1d`` (default) or ``now``: the engine's own clock
    RECALL_ASKED_AT         - ``question`` (default) or ``off``: with ``question`` and an engine that has
                              ``--asked-at``, the question's own date (LongMemEval ``question_date``) is
                              passed as ``--asked-at``; ``--as-of`` still decides which history is visible
    RECALL_TIMEOUT_SECONDS  - per engine call (default 1800)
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


def question_time(value) -> str | None:
    """The question's own date as an ISO UTC time, or None when it is missing or unreadable."""
    if not value:
        return None
    m = _LME_DATE.match(str(value))
    if m:
        y, mo, d, h, mi, sec = (int(g) if g else 0 for g in m.groups())
        try:
            return _iso(datetime(y, mo, d, h, mi, sec, tzinfo=timezone.utc))
        except ValueError:
            return None
    when = _parse_time(value)
    return _iso(when) if when else None


class RecallClient:
    def __init__(self):
        self.engine = require_env("RECALL_ENGINE")
        if not os.access(self.engine, os.X_OK):
            raise ValueError(f"RECALL_ENGINE is not an executable file: {self.engine}")
        self.root = Path(require_env("RECALL_WORK_DIR")).resolve()
        budget = env_str("RECALL_BUDGET", "")
        if budget and (not budget.isdigit() or int(budget) <= 0):
            raise ValueError("RECALL_BUDGET must be a positive whole number of tokens")
        self.budget = int(budget) if budget else None
        self.as_of = env_str("RECALL_AS_OF", "last+1d")
        if self.as_of not in ("last+1d", "now"):
            raise ValueError("RECALL_AS_OF must be last+1d or now")
        self.asked_at_mode = env_str("RECALL_ASKED_AT", "question")
        if self.asked_at_mode not in ("question", "off"):
            raise ValueError("RECALL_ASKED_AT must be question or off")
        self.timeout = env_float("RECALL_TIMEOUT_SECONDS", 1800.0, min_value=1)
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
                raise RuntimeError(f"recall: session {session_key!r} was already added for {user_id!r}")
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
            raise RuntimeError("recall ingest did not finish")
        meta["dirty"] = False
        meta_path.write_text(json.dumps(meta))

    def as_of_value(self, place: Path) -> str | None:
        if self.as_of == "now":
            return None
        last = _parse_time(json.loads((place / "meta.json").read_text()).get("last"))
        return _iso(last + timedelta(days=1)) if last else None

    @cached_property
    def has_asked_at(self) -> bool:
        """Whether this engine's ``recall context`` has ``--asked-at`` (checked once, from its help)."""
        try:
            proc = subprocess.run(
                [self.engine, "recall", "context", "--help"], cwd=self.root if self.root.is_dir() else None,
                env={"PATH": "/usr/bin:/bin", "TZ": "UTC", "LANG": "C.UTF-8"},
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
            asked_at = question_time(question_date) if self.asked_at_mode == "question" else None
            if asked_at and not self.has_asked_at:
                asked_at = None  # older engine: date the question by --as-of, as before
            reply = self.run(place, *self.context_args(query, self.as_of_value(place), asked_at))
        text = reply.get("text") or ""
        return [text] if text.strip() else []

    def delete(self, user_id):
        place = self.place(user_id)
        if place.parent != self.root:
            raise RuntimeError("recall: refusing to delete outside RECALL_WORK_DIR")
        with self._lock(user_id):
            shutil.rmtree(place, ignore_errors=True)
        return {"deleted": str(user_id)}
