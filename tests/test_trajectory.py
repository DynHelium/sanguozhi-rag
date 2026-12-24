"""Offline journal integration tests. Never use network or real credentials."""
import json
import os
import sqlite3
import stat
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import chat
from eval import run_rag
from rag import agent, config, llm, skills, trajectory as tr
from tests.test_agent import LIB, Script, resp, tc


class Journal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "events.sqlite3"
        env = patch.dict(os.environ, RAG_TRAJECTORY=str(self.db))
        env.start()
        self.addCleanup(env.stop)

    def rows(self):
        db = sqlite3.connect(self.db)
        try:
            return [(t, k, json.loads(d)) for t, k, d in db.execute(
                "SELECT turn,kind,payload FROM events ORDER BY turn,seq")]
        finally:
            db.close()

    def test_web(self):
        script = Script(resp(calls=[tc("c1", "search", query="浚儀")]),
                        resp(calls=[tc("c2", "search", query="官渡")]),
                        resp("初稿，尚需核实年代。"), resp("改后，核实了具体年代。"))
        history = [{"role": "user", "content": "之前的问题"}, {"role": "assistant", "content": "上次回答"}]
        with patch.object(skills, "TRACE_DIR", self.db.parent), patch.object(agent, "REVIEW", True):
            answer = list(chat.make_respond(LIB, complete_factory=lambda: script)("浚仪在哪里", history, "browser-123"))
        rows = self.rows()
        self.assertEqual(len({t for t, _, _ in rows}), 1)
        def data(kind):
            return [d for _, k, d in rows if k == kind]
        self.assertEqual(data("start")[0]["source"], "chat")
        self.assertNotIn("browser-123", str(rows))
        self.assertEqual([r["messages"] for r in data("model.request")], [r["messages"] for r in script.seen])
        self.assertEqual(data("model.request")[0]["options"]["tools"], script.seen[0]["kw"]["tools"])
        self.assertEqual(len(data("model.response")), 4)
        self.assertEqual(data("tool")[0]["output"], script.seen[1]["messages"][-1]["content"])
        self.assertEqual(data("tool")[0]["call"]["id"], "c1")
        self.assertTrue(data("retrieval")[0]["ranked_ids"])
        final = data("answer")[0]
        self.assertEqual(final["draft"], "初稿，尚需核实年代。")
        self.assertEqual(final["review_raw"], "改后，核实了具体年代。")
        self.assertEqual(final["reply"], answer[-1][1]["content"])
        self.assertEqual(data("end")[0]["status"], "ok")
        info = self.db.lstat()
        self.assertTrue(stat.S_ISREG(info.st_mode))
        if os.name == "nt":
            self.assertFalse(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        else:
            self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)

    def test_reject_hard_link(self):
        target = self.db.with_name("other")
        target.write_bytes(b"original")
        target.chmod(0o600)
        self.db.hardlink_to(target)
        with self.assertRaises(PermissionError):
            tr._open(self.db)
        self.assertEqual(target.read_bytes(), b"original")

    def test_opt_in(self):
        os.environ.pop("RAG_TRAJECTORY", None)
        tr.local_default()
        self.assertIsNone(tr.path())
        os.environ["RAG_TRAJECTORY"] = "1"
        self.assertEqual(tr.path(), Path.home() / ".sanguozhi-rag" / "trajectory.sqlite3")

    def test_eval_cli(self):
        root = self.db.parent
        q = root / "q.jsonl"
        q.write_text(json.dumps(dict(id="q7", q="问题"))+"\n")
        out = root / "result.jsonl"
        args = ["eval.run_rag", "--group", "production", "--name", "offline",
                "--questions", str(q), "--models", config.FLASH_MODEL]
        fake = Script(resp("我只讲三国历史。"))
        fake.stats = {}
        with patch.object(sys, "argv", args), patch.object(run_rag, "OUT_DIR", root), \
                patch.object(run_rag, "out_paths", return_value=[out]), patch.object(run_rag, "setup", side_effect=str), \
                patch.object(run_rag, "load_library", return_value=LIB), \
                patch.object(llm, "client"), patch.object(run_rag, "make_complete", return_value=fake):
            run_rag.main()
        row = json.loads(out.read_text())
        self.assertFalse(row.get("error"), row.get("error"))
        events = self.rows()
        self.assertEqual(events[0][2]["qid"], "q7")
        self.assertEqual({r[0] for r in events}, {row["trajectory_id"]})
        self.assertEqual(events[-2][2]["reply"], row["reply"])

    def test_provider(self):
        value = resp("完成")
        value.usage.cost = 0.01
        api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: value)))
        with patch.object(llm, "client", return_value=api):
            llm.complete([{"role":"user","content":"问题"}], model=config.FLASH_MODEL,
                         extra_headers={"Authorization":"not-for-db"}, temperature=0)
        rows = self.rows()
        self.assertNotIn("not-for-db", str(rows))
        self.assertEqual(rows[1][2]["options"]["extra_body"]["provider"], llm.flash_route())
        self.assertEqual(rows[2][2]["response"]["usage"]["cost"], 0.01)

    def test_concurrent(self):
        def worker(i):
            with tr.turn("test", qid=i):
                tr.event("item", index=i)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(worker, range(32)))
        rows = self.rows()
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r[0] for r in rows}), 32)
        for i in range(0, len(rows), 3):
            self.assertEqual(rows[i][2]["qid"], rows[i+1][2]["index"])

    def test_failure(self):
        def fail(*a, **kw):
            raise RuntimeError("private token")
        with self.assertRaises(RuntimeError):
            agent.run_agent("问题", LIB, complete=fail)
        rows = self.rows()
        self.assertNotIn("private token", str(rows))
        self.assertEqual(rows[-1][2]["status"], "error")
        self.assertIn("model.error", [r[1] for r in rows])
        self.assertIsNone(tr._current.get())

    def test_disabled(self):
        os.environ["RAG_TRAJECTORY"] = "0"
        with tr.turn("off"):
            tr.event("nothing")
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
