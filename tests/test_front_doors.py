"""Front-door tests: FTS fallback in the plugin and MCP adapter, MCP protocol, sync_facts guard."""
import importlib.util, json, os, sqlite3, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path, name):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def make_db(p):
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
    c.execute("CREATE VIRTUAL TABLE fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61')")
    for i, (p_, t) in enumerate([("a.md", "Home Assistant port is 8123"), ("b.md", "unrelated cats")], 1):
        c.execute("INSERT INTO chunks VALUES(?,?,?,?)", (i, p_, 0, t)); c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (i, t))
    c.commit(); c.close()


class Doors(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.db = os.path.join(self.d, "i.db"); make_db(self.db)

    def test_plugin_fallback(self):
        m = load("plugin/neurovault/__init__.py", "nvp")
        self.assertIn("a.md", m._fts_fallback(self.db, "Home Assistant port", 3))
        self.assertEqual(m._fts_fallback(self.db, "zzzz", 3), "No results.")
        m._fts_fallback(self.db, 'it\'s a "quote" (x) AND OR NEAR', 3)  # punctuation/operators must not raise
        self.assertIn("error", m.handle_search({"query": "x"}))  # not configured
        self.assertIn("required", m.handle_search({}))

    def test_mcp(self):
        m = load("mcp/neurovault_mcp.py", "nvm")
        m.DB = self.db
        self.assertIn("a.md", m.do_search({"query": "port 8123"}))
        self.assertEqual(m.handle({"method": "tools/list", "id": 1})["tools"][0]["name"], "neurovault_search")
        self.assertEqual(m.handle({"method": "initialize", "id": 1, "params": {}})["serverInfo"]["name"], "neurovault")
        self.assertIsNone(m.handle({"method": "nope", "id": 2}))

    def test_mcp_stdio(self):
        msgs = '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'
        out = subprocess.run([sys.executable, os.path.join(ROOT, "mcp/neurovault_mcp.py")], input=msgs, capture_output=True, text=True, timeout=20).stdout
        self.assertEqual(json.loads(out)["result"]["tools"][0]["name"], "neurovault_search")

    def test_sync_guard(self):
        """An empty bank reply must not wipe the mirrored facts."""
        db = self.db; c = sqlite3.connect(db)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        c.execute("INSERT INTO factmap VALUES('f1',1,'x')"); c.commit(); c.close()
        sf = load("tools/sync_facts.py", "nvs")
        sf.dump_facts = lambda: []
        sf.v.con = lambda p: sqlite3.connect(p)
        sf.DB = db
        with self.assertRaises(SystemExit): sf.main()
        self.assertEqual(sqlite3.connect(db).execute("SELECT count(*) FROM chunks").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
