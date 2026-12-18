"""Opt-in local query log: daemon search lines and MCP read lines.

Run with the fastembed venv python:
env -u PYTHONPATH -u VIRTUAL_ENV /root/.hermes/vaultvec/venv/bin/python -m unittest discover -s tests -p test_query_log.py
"""
import contextlib, datetime, importlib.util, io, json, os, pathlib, shutil, stat, tempfile, threading, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "neurovault" / "vaultvec.py"
MCP = ROOT / "mcp" / "neurovault_mcp.py"
LOG_KEYS = {"ts", "op", "coll", "q", "k", "rerank", "conf", "gap", "ms", "paths"}


def load(path, name, **env):
    """Import a module fresh with extra env; query-log vars not passed are cleared so tests are
    independent of the developer's environment (module-level config reads env at import)."""
    keys = set(env) | {"VV_QUERY_LOG", "VV_QUERY_LOG_MAX", "NEUROVAULT_QUERY_LOG"}
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        if k not in env:
            os.environ.pop(k, None)
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    return mod


def make_vault(tmp):
    vault = tmp / "vault"
    (vault / "Projects").mkdir(parents=True)
    (vault / "Projects" / "Network.md").write_text(
        "# Network\n\nThe router admin port is 8123 on the local lan.\n")
    (vault / "Projects" / "Cats.md").write_text(
        "# Cats\n\nThe cat sleeps on the warm laptop keyboard.\n")
    return vault


def parse_ts(test, ts):
    test.assertIsInstance(ts, str)
    dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    test.assertIsNotNone(dt.tzinfo)
    test.assertEqual(dt.utcoffset(), datetime.timedelta(0))
    return dt


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.db = self.tmp / "index.db"
        self.vault = make_vault(self.tmp)
        idx = self.engine("qlog_idx")
        idx.index()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def engine(self, name, vault=None, **env):
        e = {"VV_HOME": str(vault or self.vault), "VV_DB": str(self.db)}
        e.update(env)
        return load(ENGINE, name, **e)

    @staticmethod
    def lines(path):
        p = pathlib.Path(path)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


class EngineLog(Base):
    def test_off_by_default_writes_nothing_and_reply_is_unchanged(self):
        before = {str(p) for p in self.tmp.rglob("*")}
        eng = self.engine("qlog_off")
        self.assertEqual(eng.QUERY_LOG, "")
        reply = eng.request({"q": "router admin port", "k": 2})
        self.assertIn("Projects/Network.md", reply)
        after = {str(p) for p in self.tmp.rglob("*")}
        self.assertEqual(after, before, "unset VV_QUERY_LOG must not write anywhere")

        log = self.tmp / "q.log"
        eng_on = self.engine("qlog_on", VV_QUERY_LOG=str(log))
        reply_on = eng_on.request({"q": "router admin port", "k": 2})
        self.assertEqual(reply, reply_on)  # logging does not alter the search reply bytes
        self.assertEqual(len(self.lines(log)), 1)

    def test_one_line_per_search_with_listed_keys(self):
        log = self.tmp / "q.log"
        eng = self.engine("qlog_one", VV_QUERY_LOG=str(log))
        reply = eng.request({"q": "router admin port", "k": 3, "coll": "main"})
        self.assertTrue(reply.startswith("# confidence "))
        self.assertIn("Projects/Network.md", reply)
        real_search = eng.search

        def no_hits(q, k, **kw):
            kw["meta"].update(conf=0.0, gap=0.0)
            return []

        eng.search = no_hits
        self.assertEqual(eng.request({"q": "zzzznotfound", "k": 2}), "No results.\n")
        eng.search = real_search

        rows = self.lines(log)
        self.assertEqual(len(rows), 2)
        hit = rows[0]
        self.assertEqual(set(hit), LOG_KEYS)
        self.assertEqual(hit["op"], "search")
        self.assertEqual(hit["coll"], "main")
        self.assertEqual(hit["q"], "router admin port")
        self.assertEqual(hit["k"], 3)
        self.assertIsInstance(hit["rerank"], bool)
        self.assertFalse(hit["rerank"])
        self.assertIsInstance(hit["conf"], float)
        self.assertIsInstance(hit["gap"], float)
        self.assertIsInstance(hit["ms"], float)
        self.assertGreaterEqual(hit["ms"], 0.0)
        self.assertIsInstance(hit["paths"], list)
        self.assertTrue(hit["paths"])
        self.assertTrue(all("#" in p for p in hit["paths"]), hit["paths"])
        self.assertTrue(any(p.startswith("Projects/Network.md#") for p in hit["paths"]))
        parse_ts(self, hit["ts"])

        empty = rows[1]
        self.assertEqual(set(empty), LOG_KEYS)
        self.assertEqual(empty["q"], "zzzznotfound")
        self.assertEqual(empty["k"], 2)
        self.assertEqual(empty["paths"], [])
        self.assertEqual(empty["conf"], 0.0)
        self.assertEqual(empty["gap"], 0.0)

    def test_rerank_field_reports_effective_rerank(self):
        log = self.tmp / "q.log"
        eng = self.engine("qlog_rr", VV_QUERY_LOG=str(log))
        eng.RERANK_MODEL = "fake"
        eng.RERANK_N = 10
        eng._rerank = lambda q, hits, c: list(reversed(hits))
        eng.request({"q": "router admin port", "k": 2, "rerank": True})
        eng.request({"q": "router admin port", "k": 2, "rerank": False})
        rows = self.lines(log)
        self.assertIs(rows[0]["rerank"], True)
        self.assertIs(rows[1]["rerank"], False)

    def test_no_line_for_ping_health_or_errors(self):
        log = self.tmp / "q.log"
        eng = self.engine("qlog_none", VV_QUERY_LOG=str(log))
        self.assertEqual(eng.request({"op": "ping"}), "OK")
        health = json.loads(eng.request({"op": "health"}))
        self.assertGreater(health["chunks"], 0)
        with self.assertRaises(ValueError): eng.request({"op": "bogus"})
        with self.assertRaises(ValueError): eng.request({"q": "   "})
        with self.assertRaises(ValueError): eng.request({"q": "router", "coll": "nope"})
        self.assertFalse(log.exists())
        self.assertEqual(self.lines(log), [])
        eng.request({"q": "router admin port", "k": 1})  # a valid search still logs exactly once
        self.assertEqual(len(self.lines(log)), 1)

    def test_rotation_at_tiny_max_replaces_older_copy(self):
        log = self.tmp / "q.log"
        rot = pathlib.Path(str(log) + ".1")
        eng = self.engine("qlog_rot", VV_QUERY_LOG=str(log), VV_QUERY_LOG_MAX="10")
        eng.request({"q": "router admin port", "k": 1})
        first = log.read_text()
        self.assertFalse(rot.exists())
        eng.request({"q": "cat sleeps", "k": 1})
        second = log.read_text()
        self.assertEqual(rot.read_text(), first)
        self.assertNotEqual(second, first)
        eng.request({"q": "router admin port", "k": 1})
        third = log.read_text()
        self.assertEqual(rot.read_text(), second)  # older .1 replaced, not appended
        self.assertNotEqual(third, second)
        self.assertEqual([r["q"] for r in self.lines(log)], ["router admin port"])
        self.assertEqual([r["q"] for r in self.lines(rot)], ["cat sleeps"])

    def test_directory_path_is_never_rotated_and_search_still_answers(self):
        d = self.tmp / "logdir"
        d.mkdir()
        (d / "keep.txt").write_text("x" * 1000)
        eng = self.engine("qlog_dir", VV_QUERY_LOG=str(d), VV_QUERY_LOG_MAX="10")
        reply = eng.request({"q": "router admin port", "k": 1})
        self.assertTrue(d.is_dir(), "existing directory must stay at its original path")
        self.assertTrue((d / "keep.txt").exists())
        self.assertFalse(pathlib.Path(str(d) + ".1").exists(), "directory must not be renamed to .1")
        self.assertFalse(reply.startswith("ERR"), reply)
        self.assertIn("Projects/Network.md", reply)

    def test_log_file_is_created_mode_0600(self):
        log = self.tmp / "q.log"
        eng = self.engine("qlog_mode", VV_QUERY_LOG=str(log))
        eng.request({"q": "router admin port", "k": 1})
        self.assertTrue(log.exists())
        self.assertEqual(stat.S_IMODE(os.stat(log).st_mode), 0o600)

    def test_missing_parent_warns_once_and_still_answers(self):
        log = self.tmp / "missing" / "q.log"
        eng = self.engine("qlog_parent", VV_QUERY_LOG=str(log))
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            reply1 = eng.request({"q": "router admin port", "k": 1})
            reply2 = eng.request({"q": "router admin port", "k": 1})
        self.assertIn("Projects/Network.md", reply1)
        self.assertEqual(reply1, reply2)
        self.assertFalse(log.exists())
        self.assertFalse(log.parent.exists(), "parent directories must not be created implicitly")
        warnings = [l for l in buf.getvalue().splitlines() if "query log" in l.lower()]
        self.assertEqual(len(warnings), 1, buf.getvalue())
        self.assertIn("parent", warnings[0].lower())

    def test_unwritable_path_never_turns_search_into_error(self):
        bad = self.tmp / "not_a_file"
        bad.mkdir()  # opening a directory as a file fails even when running as root
        eng = self.engine("qlog_bad", VV_QUERY_LOG=str(bad))
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            reply = eng.request({"q": "router admin port", "k": 1})
        self.assertFalse(reply.startswith("ERR"), reply)
        self.assertTrue(reply.startswith("# confidence "))
        self.assertIn("Projects/Network.md", reply)

    def test_concurrent_appends_never_interleave(self):
        log = self.tmp / "q.log"
        eng = self.engine("qlog_threads", VV_QUERY_LOG=str(log))
        n_threads, per = 8, 25
        barrier = threading.Barrier(n_threads)

        def worker(tid):
            barrier.wait()
            for i in range(per):
                eng._append_query_log({"ts": eng._iso_utc(), "op": "search", "coll": "main",
                                       "q": f"q{tid}-{i} " + "x" * 200, "k": 1, "rerank": False,
                                       "conf": 0.5, "gap": 0.1, "ms": 1.0, "paths": []})

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for t in threads: t.start()
        for t in threads: t.join()
        rows = self.lines(log)
        self.assertEqual(len(rows), n_threads * per)
        self.assertEqual(len({r["q"].split()[0] for r in rows}), n_threads * per)


class McpLog(Base):
    def test_mcp_read_logs_only_successful_reads(self):
        log = self.tmp / "reads.jsonl"
        m = load(MCP, "mcp_qlog", NEUROVAULT_QUERY_LOG=str(log))
        m.ROOTS = [os.path.realpath(str(self.vault))]
        m.VAULTS = {}
        text, err = m.do_read({"path": "Projects/Network.md"})
        self.assertFalse(err)
        self.assertIn("router admin port", text)
        rows = self.lines(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {"ts", "op", "path"})
        self.assertEqual(rows[0]["op"], "read")
        self.assertEqual(rows[0]["path"], "Projects/Network.md")
        parse_ts(self, rows[0]["ts"])

        text, err = m.do_read({"path": "Projects/DoesNotExist.md"})
        self.assertTrue(err)
        self.assertTrue(text.startswith("error:"))
        self.assertEqual(len(self.lines(log)), 1, "failed reads must not append")

    def test_mcp_read_log_is_off_by_default(self):
        before = {str(p) for p in self.tmp.rglob("*")}
        m = load(MCP, "mcp_qlog_off")
        self.assertEqual(m.QUERY_LOG, "")
        m.ROOTS = [os.path.realpath(str(self.vault))]
        m.VAULTS = {}
        text, err = m.do_read({"path": "Projects/Network.md"})
        self.assertFalse(err)
        self.assertIn("router admin port", text)
        after = {str(p) for p in self.tmp.rglob("*")}
        new = [p for p in after - before if not pathlib.Path(p).name.startswith("index.db")]
        self.assertEqual(new, [], "unset NEUROVAULT_QUERY_LOG must not write anywhere")

    def test_mcp_config_exports_query_log_only_when_enabled(self):
        log = self.tmp / "q.log"
        off = self.engine("qlog_cfg_off")
        for h in ("hermes", "opencode", "claude", "pi", "codex"):
            out = off.mcp_config(h)
            text = out if isinstance(out, str) else json.dumps(out)
            self.assertNotIn("NEUROVAULT_QUERY_LOG", text)
        on = self.engine("qlog_cfg_on", VV_QUERY_LOG=str(log))
        for h in ("hermes", "opencode", "claude", "pi", "codex"):
            out = on.mcp_config(h)
            text = out if isinstance(out, str) else json.dumps(out)
            self.assertIn("NEUROVAULT_QUERY_LOG", text)
        env = on.mcp_config("opencode")["mcp"]["servers"]["neurovault"]["environment"]
        self.assertEqual(env["NEUROVAULT_QUERY_LOG"], os.path.abspath(str(log)))


if __name__ == "__main__":
    unittest.main()
