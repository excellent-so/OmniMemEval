"""Offline tests for the Recall client: configuration, registration, add/search/delete, user
isolation and failures. A small stand-in program plays the engine, so no Recall build is needed."""

import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from client_factory.recall_client import RecallClient
from client_factory.registry import SUPPORTED_LIBS, create_client
from utils.ingest_helpers import inject_time, session_id_kwargs
from utils.search_helpers import DEFAULT_SEARCH_DISPATCH
from utils.streaming import delete_user_data

# Stand-in engine: `ingest` copies every session log under $HOME into an "index" file and reports
# nothing more to do; `context` returns the indexed lines whose text shares a word with the query,
# and records its arguments. FAIL=<subcommand> in the stand-in's own folder makes that call fail.
FAKE = textwrap.dedent(r'''
    #!PYTHON
    import json, os, pathlib, sys
    args = sys.argv[1:]
    if args[-1] == "--help":
        print("recall context [--as-of <date>]" + ("" if pathlib.Path(sys.argv[0]).with_name("NO_ASKED_AT").exists() else " [--asked-at <date>]"))
        sys.exit(0)
    assert args[0] == "recall" and args[-1] == "--json", args
    sub, rest = args[1], args[2:-1]
    state = pathlib.Path(os.environ["EXCELLENT_STATE_DIR"])
    home = pathlib.Path(os.environ["HOME"])
    if "--help" in rest:
        print("recall context [--as-of <date>]" + (" [--asked-at <date>]" if not (state / "NO_ASKED_AT").exists() else ""))
        sys.exit(0)
    calls = state / "calls.jsonl"
    with calls.open("a") as f:
        f.write(json.dumps([sub] + rest) + "\n")
    fail = pathlib.Path(sys.argv[0]).with_name("FAIL")
    if fail.exists() and fail.read_text().strip() == sub:
        print(json.dumps({"ok": False, "error": "planted failure"})); sys.exit(1)
    index = state / "index.jsonl"
    if sub == "ingest":
        rows = []
        for p in sorted(home.rglob("*.jsonl")):
            rows += [json.loads(l) for l in p.read_text().splitlines()]
        index.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({"ok": True, "more": False, "sessions": len(rows)}))
    elif sub == "context":
        query = next(a.split("=", 1)[1] for a in rest if a.startswith("--query="))
        words = {w.strip("?.,").lower() for w in query.split()}
        rows = [json.loads(l) for l in index.read_text().splitlines()] if index.exists() else []
        hits = [r["message"]["content"] for r in rows
                if words & {w.strip("?.,").lower() for w in r["message"]["content"].split()}]
        print(json.dumps({"ok": True, "text": "\n".join(hits), "budget": 25000}))
    else:
        print(json.dumps({"ok": False, "error": "usage"})); sys.exit(2)
''').lstrip()


class TestRecallClient(unittest.TestCase):
    def setUp(self):
        self._old_env = os.environ.copy()
        for key in list(os.environ):
            if key.startswith("RECALL_"):
                os.environ.pop(key)
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.engine = base / "bin" / "excellent-engine"
        self.engine.parent.mkdir()
        self.engine.write_text(FAKE.replace("PYTHON", sys.executable, 1))
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        self.work = base / "work"
        os.environ["RECALL_ENGINE"] = str(self.engine)
        os.environ["RECALL_WORK_DIR"] = str(self.work)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._old_env)
        self.tmp.cleanup()

    def calls(self, client, user_id):
        path = client.place(user_id) / "state" / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    # ── configuration and registration ─────────────────────────────────

    def test_registered(self):
        self.assertIn("recall", SUPPORTED_LIBS)
        self.assertIsInstance(create_client("recall"), RecallClient)
        self.assertIn("recall", DEFAULT_SEARCH_DISPATCH)

    def test_required_settings(self):
        os.environ.pop("RECALL_ENGINE")
        with self.assertRaises(ValueError):
            RecallClient()
        os.environ["RECALL_ENGINE"] = str(self.engine.with_name("missing"))
        with self.assertRaises(ValueError):
            RecallClient()
        os.environ["RECALL_ENGINE"] = str(self.engine)
        os.environ.pop("RECALL_WORK_DIR")
        with self.assertRaises(ValueError):
            RecallClient()

    def test_budget_and_as_of_settings(self):
        self.assertIsNone(RecallClient().budget)
        os.environ["RECALL_BUDGET"] = "8000"
        self.assertEqual(RecallClient().budget, 8000)
        for bad in ("0", "-5", "8k"):
            os.environ["RECALL_BUDGET"] = bad
            with self.assertRaises(ValueError):
                RecallClient()
        os.environ.pop("RECALL_BUDGET")
        os.environ["RECALL_AS_OF"] = "yesterday"
        with self.assertRaises(ValueError):
            RecallClient()

    def test_harness_passes_chat_time_and_session_key(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(inject_time(msgs, datetime(2024, 3, 1, tzinfo=timezone.utc), "recall"), {})
        self.assertTrue(msgs[0]["chat_time"].startswith("2024-03-01T00:00"))
        self.assertEqual(session_id_kwargs("recall", "s-1"), {"session_key": "s-1"})

    # ── add ────────────────────────────────────────────────────────────

    def test_add_writes_one_session_log_in_order(self):
        client = RecallClient()
        msgs = [
            {"role": "user", "content": "I adopted a grey cat named Pumpernickel.", "chat_time": "2024-03-01T00:00:00+00:00"},
            {"role": "assistant", "content": "Lovely name!", "chat_time": "2024-03-01T00:00:00+00:00"},
            {"role": "user", "content": "   ", "chat_time": "2024-03-01T00:00:00+00:00"},
            {"role": "system", "content": "A note.", "chat_time": "2024-03-01T00:00:00+00:00"},
        ]
        res = client.add(msgs, "user-a", session_key="user-a_session_0")
        self.assertEqual(res["messages"], 3)
        logs = list((client.place("user-a") / "home" / ".claude" / "projects").rglob("*.jsonl"))
        self.assertEqual(len(logs), 1)
        rows = [json.loads(line) for line in logs[0].read_text().splitlines()]
        self.assertEqual([r["message"]["role"] for r in rows], ["user", "assistant", "user"])
        self.assertEqual([r["type"] for r in rows], ["user", "assistant", "user"])
        self.assertEqual([r["timestamp"] for r in rows],
                         ["2024-03-01T00:00:00.000Z", "2024-03-01T00:00:00.001Z", "2024-03-01T00:00:00.002Z"])
        self.assertEqual(rows[0]["message"]["content"], msgs[0]["content"])
        self.assertEqual(self.calls(client, "user-a"), [["ingest"]], "add indexes its session")

    def test_add_same_session_twice_raises(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "x"}], "u", session_key="k")
        with self.assertRaises(RuntimeError):
            client.add([{"role": "user", "content": "y"}], "u", session_key="k")

    def test_unsafe_ids_stay_inside_work_dir(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "x"}], "../../escape", session_key="../../k")
        files = [p for p in Path(self.tmp.name).rglob("*.jsonl")]
        self.assertTrue(files and all(self.work in p.parents for p in files), files)
        self.assertNotEqual(client.place("a/b"), client.place("a_b"))

    # ── search ─────────────────────────────────────────────────────────

    def test_search_asks_for_context_with_as_of(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "My cat is Pumpernickel", "chat_time": "2024-03-01T10:00:00+00:00"}], "u", session_key="s0")
        client.add([{"role": "user", "content": "I run in Kyoto", "chat_time": "2024-03-05T09:30:00+00:00"}], "u", session_key="s1")
        self.assertEqual(client.search("Where do I run?", "u", 20), ["I run in Kyoto"])
        self.assertEqual(client.search("What is my cat called? Pumpernickel?", "u", 20), ["My cat is Pumpernickel"])
        calls = self.calls(client, "u")
        self.assertEqual([c[0] for c in calls], ["ingest", "ingest", "context", "context"])
        self.assertEqual(calls[2], ["context", "--query=Where do I run?", "--scope", "all",
                                    "--as-of", "2024-03-06T09:30:00.000Z"])

    def test_question_date_is_passed_as_asked_at(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "alpha", "chat_time": "2024-03-01T00:00:00+00:00"}], "u", session_key="s0")
        client.search("alpha", "u", 20, question_date="2024/02/20 (Tue) 09:15")
        self.assertEqual(self.calls(client, "u")[-1], ["context", "--query=alpha", "--scope", "all",
                         "--as-of", "2024-03-02T00:00:00.000Z", "--asked-at", "2024-02-20T09:15:00.000Z"])
        self.assertEqual(DEFAULT_SEARCH_DISPATCH["recall"](client, "alpha", "u", 20, question_date="2024/02/20 (Tue) 09:15")[3], "alpha")

    def test_engine_without_asked_at_or_opt_out_keeps_old_behavior(self):
        old = ["context", "--query=alpha", "--scope", "all", "--as-of", "2024-03-02T00:00:00.000Z"]
        client = RecallClient()
        client.add([{"role": "user", "content": "alpha", "chat_time": "2024-03-01T00:00:00+00:00"}], "u", session_key="s0")
        (self.engine.with_name("NO_ASKED_AT")).write_text("")
        client.search("alpha", "u", 20, question_date="2024/02/20 (Tue) 09:15")
        self.assertEqual(self.calls(client, "u")[-1], old)
        self.engine.with_name("NO_ASKED_AT").unlink()
        os.environ["RECALL_ASKED_AT"] = "off"
        off = RecallClient()
        off.search("alpha", "u", 20, question_date="2024/02/20 (Tue) 09:15")
        self.assertEqual(self.calls(off, "u")[-1], old)
        client.search("alpha", "u", 20, question_date="not a date")  # unreadable date: no flag
        self.assertEqual(self.calls(client, "u")[-1], old)

    def test_new_session_after_search_is_indexed(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "alpha"}], "u", session_key="s0")
        self.assertEqual(client.search("beta?", "u"), [])
        client.add([{"role": "user", "content": "beta"}], "u", session_key="s1")
        self.assertEqual(client.search("beta?", "u"), ["beta"])
        self.assertEqual([c[0] for c in self.calls(client, "u")], ["ingest", "context", "ingest", "context"])

    def test_budget_and_now_are_passed(self):
        os.environ["RECALL_BUDGET"] = "8000"
        os.environ["RECALL_AS_OF"] = "now"
        client = RecallClient()
        client.add([{"role": "user", "content": "alpha", "chat_time": "2024-03-01T00:00:00+00:00"}], "u", session_key="s0")
        client.search("alpha", "u")
        self.assertEqual(self.calls(client, "u")[-1], ["context", "--query=alpha", "--scope", "all", "--budget", "8000"])

    def test_search_unknown_user_is_empty(self):
        self.assertEqual(RecallClient().search("anything", "nobody"), [])

    def test_users_are_isolated(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "grey cat Pumpernickel"}], "a", session_key="s")
        client.add([{"role": "user", "content": "marathon Kyoto"}], "b", session_key="s")
        self.assertEqual(client.search("cat Kyoto", "a"), ["grey cat Pumpernickel"])
        self.assertEqual(client.search("cat Kyoto", "b"), ["marathon Kyoto"])

    # ── delete and failures ────────────────────────────────────────────

    def test_delete_removes_one_user_only(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "grey cat"}], "a", session_key="s")
        client.add([{"role": "user", "content": "grey dog"}], "b", session_key="s")
        self.assertEqual(delete_user_data("recall", client, "a"), (True, None))
        self.assertFalse(client.place("a").exists())
        self.assertEqual(client.search("grey", "a"), [])
        self.assertEqual(client.search("grey", "b"), ["grey dog"])

    def test_engine_failure_raises(self):
        client = RecallClient()
        client.add([{"role": "user", "content": "alpha"}], "u", session_key="s0")
        self.engine.with_name("FAIL").write_text("context")
        with self.assertRaisesRegex(RuntimeError, "planted failure"):
            client.search("alpha", "u")
        self.engine.with_name("FAIL").write_text("ingest")
        with self.assertRaisesRegex(RuntimeError, "recall ingest failed"):
            client.add([{"role": "user", "content": "alpha beta"}], "u", session_key="s1")
        with self.assertRaisesRegex(RuntimeError, "recall ingest failed"):
            client.search("beta", "u")
        self.engine.with_name("FAIL").unlink()
        self.assertEqual(client.search("beta", "u"), ["alpha beta"], "an unindexed session is indexed at search")


if __name__ == "__main__":
    unittest.main()
