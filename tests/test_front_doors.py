"""Front-door tests: honest errors, read containment, health, fast/deep, MCP protocol, sync guard,
model-switch guard."""
import importlib.util, hashlib, json, os, socket, sqlite3, subprocess, sys, tempfile, threading, unittest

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


class FakeDaemon:
    """A real unix socket: records each request, replies with `reply`, `err`, or an echo of the request."""

    def __init__(self, reply=b"### a.md #0  (1.0000)\nHome Assistant port is 8123\n\n", err=None, echo=False):
        self.path = os.path.join(tempfile.mkdtemp(), "s.sock")
        self.srv = socket.socket(socket.AF_UNIX); self.srv.bind(self.path); self.srv.listen(4)
        self.reply, self.err, self.echo, self.seen = reply, err, echo, []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                cn, _ = self.srv.accept()
            except OSError:
                return
            try:
                line = cn.makefile("r").readline()
                if not line:
                    continue
                req = json.loads(line); self.seen.append(req)
                if self.err is not None:
                    cn.sendall(f"ERR {self.err}\n".encode())
                elif self.echo:
                    cn.sendall((json.dumps(req) + "\n").encode())
                else:
                    cn.sendall(self.reply)
            finally:
                cn.close()

    def close(self):
        self.srv.close()


class Doors(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.db = os.path.join(self.d, "i.db"); make_db(self.db)

    def tearDown(self):
        for x in getattr(self, "_daemons", []):
            x.close()

    def daemon(self, **kw):
        d = FakeDaemon(**kw); self._daemons = getattr(self, "_daemons", []) + [d]; return d

    # ---------- hygiene ----------
    def test_plugin_yaml_has_no_dead_rerank_keys(self):
        import yaml
        path = os.path.join(ROOT, "plugin/neurovault/plugin.yaml")
        raw = open(path, "rb").read()
        self.assertTrue(raw.endswith(b"\n"))
        doc = yaml.safe_load(raw)
        schema = doc["config_schema"]
        self.assertNotIn("reranker", schema)
        self.assertNotIn("rerank_n", schema)
        for key in ("socket", "db", "collection", "top_k"):
            self.assertIn(key, schema)

    def test_eval_questions_uses_default_collection(self):
        src = open(os.path.join(ROOT, "bench/eval_questions.py")).read()
        self.assertNotIn('coll="main"', src)
        self.assertIn("v.search(q, K)", src)

    def test_facts_dropin_sets_weight(self):
        path = os.path.join(ROOT, "tools/systemd/vaultvec-vsearch.facts.conf")
        if not os.path.isfile(path):
            self.skipTest("systemd drop-in absent (public export omits tools/systemd)")
        lines = [x.strip() for x in open(path) if x.strip()]
        self.assertEqual(lines[0], "[Service]")
        self.assertIn("Environment=VV_WEIGHT_FACTS=0.4", lines)

    # ---------- plugin ----------
    def _with_env(self, **kv):
        """Set VV_* vars for the duration of a test (load() reads them at import time)."""
        saved = {k: os.environ.get(k) for k in ("VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM")}
        os.environ.update(kv)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                                 for k, v in saved.items()])

    def test_plugin_fallback(self):
        m = load("plugin/neurovault/__init__.py", "nvp")
        self.assertIn("a.md", m._fts_fallback(self.db, "Home Assistant port", 3))
        self.assertEqual(m._fts_fallback(self.db, "zzzz", 3), "No results.")
        m._fts_fallback(self.db, 'it\'s a "quote" (x) AND OR NEAR', 3)  # punctuation/operators must not raise
        self.assertIn("error", m.handle_search({"query": "x"}))  # not configured
        self.assertIn("required", m.handle_search({}))

    def test_plugin_reads_keyed_get_config(self):
        """ctx.get_config(key) API (Hermes >= current) must be readable, not only the no-arg dict form."""
        m = load("plugin/neurovault/__init__.py", "nvp_keyed")
        d = self.daemon(echo=True)
        values = {"socket": d.path, "db": self.db}
        m._state["get"] = lambda key, default=None: values.get(key, default)
        m.handle_search({"query": "port"})
        self.assertEqual(d.seen[0]["q"], "port")

    def test_plugin_degraded_only_when_unreachable(self):
        m = load("plugin/neurovault/__init__.py", "nvp2")
        m._state["get"] = lambda: {"socket": os.path.join(self.d, "nope.sock"), "db": self.db}
        out = m.handle_search({"query": "Home Assistant port"})
        self.assertTrue(out.startswith("degraded: word-only (daemon unreachable"), out)
        self.assertIn("a.md", out)

    def test_plugin_daemon_error_is_an_error(self):
        m = load("plugin/neurovault/__init__.py", "nvp3")
        d = self.daemon(err="unknown collection 'nope'; configured: main")
        m._state["get"] = lambda: {"socket": d.path, "db": self.db}
        out = json.loads(m.handle_search({"query": "port", "collection": "nope"}))
        self.assertIn("daemon error", out["error"])
        self.assertIn("unknown collection", out["error"])

    def test_plugin_empty_search_reply_is_no_results(self):
        m = load("plugin/neurovault/__init__.py", "nvp_empty")
        for reply in (b"", b"No results.", b"No results.\n"):
            d = self.daemon(reply=reply)
            m._state["get"] = lambda d=d: {"socket": d.path, "db": self.db}
            out = m.handle_search({"query": "zzzz"})
            self.assertEqual(out.strip(), "No results.", (reply, out))
            self.assertNotIn("daemon error", out)

    def test_plugin_empty_reply_to_non_search_op_errors(self):
        m = load("plugin/neurovault/__init__.py", "nvp_empty_health")
        d = self.daemon(reply=b"")
        with self.assertRaises(m.DaemonError) as cm:
            m._socket_request(d.path, {"op": "health"})
        self.assertIn("empty reply", str(cm.exception))

    def test_plugin_fast_by_default_and_deep_on_request(self):
        m = load("plugin/neurovault/__init__.py", "nvp4")
        d = self.daemon(echo=True)
        m._state["get"] = lambda: {"socket": d.path, "db": self.db}
        m.handle_search({"query": "port"})
        m.handle_search({"query": "port", "depth": "deep", "chars": 4000})
        self.assertIs(d.seen[0]["rerank"], False)
        self.assertEqual(d.seen[0]["chars"], 500)
        self.assertIs(d.seen[1]["rerank"], True)
        self.assertEqual(d.seen[1]["chars"], 4000)
        self.assertIn("error", json.loads(m.handle_search({"query": "x", "depth": "slow"})))

    def test_plugin_zero_config_unix_socket(self):
        """A zero-config install must discover the installer's unix socket (is_file() is False for sockets)."""
        m = load("plugin/neurovault/__init__.py", "nvp_zero")
        home = tempfile.mkdtemp()
        sock_dir = os.path.join(home, ".neurovault"); os.makedirs(sock_dir)
        sock_path = os.path.join(sock_dir, "index.db.sock")
        srv = socket.socket(socket.AF_UNIX); srv.bind(sock_path)
        self.addCleanup(srv.close)
        saved = {k: os.environ.get(k) for k in
                 ("HOME", "NEUROVAULT_SOCK", "VV_SOCK", "NEUROVAULT_DB", "VV_DB")}
        os.environ["HOME"] = home
        for k in ("NEUROVAULT_SOCK", "VV_SOCK", "NEUROVAULT_DB", "VV_DB"):
            os.environ.pop(k, None)
        try:
            m._state["get"] = lambda *a, **kw: None  # no explicit config; keyed calls return None
            self.assertEqual(m._cfg()["socket"], sock_path)
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def test_plugin_non_dict_json_args(self):
        """JSON that decodes to a non-dict (e.g. '[1]') is treated as the query, not AttributeError."""
        m = load("plugin/neurovault/__init__.py", "nvp_json")
        d = self.daemon(echo=True)
        m._state["get"] = lambda: {"socket": d.path, "db": self.db}
        out = m.handle_search("[1]")
        self.assertIsInstance(out, str)
        self.assertEqual(d.seen[0]["q"], "[1]")

    def test_plugin_degraded_respects_collection(self):
        """Fallback must not answer an unknown collection from the main DB."""
        m = load("plugin/neurovault/__init__.py", "nvp_coll")
        saved = {k: os.environ.get(k) for k in ("NEUROVAULT_COLLECTIONS", "VV_COLLECTIONS")}
        os.environ.pop("NEUROVAULT_COLLECTIONS", None); os.environ.pop("VV_COLLECTIONS", None)
        try:
            m._state["get"] = lambda: {"socket": os.path.join(self.d, "nope.sock"), "db": self.db}
            for args in ({"query": "Home Assistant port"},
                         {"query": "Home Assistant port", "collection": "main"}):
                out = m.handle_search(args)
                self.assertTrue(out.startswith("degraded: word-only (daemon unreachable"), out)
                self.assertIn("a.md", out)
            out = m.handle_search({"query": "Home Assistant port", "collection": "other"})
            err = json.loads(out)
            self.assertIn("other", err["error"])
            self.assertNotIn("a.md", out)
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def test_plugin_degraded_collection_mapping(self):
        other = os.path.join(self.d, "other.db")
        c = sqlite3.connect(other)
        c.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
        c.execute("CREATE VIRTUAL TABLE fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61')")
        c.execute("INSERT INTO chunks VALUES(1,'other.md',0,'other-only zebra')")
        c.execute("INSERT INTO fts(rowid,text) VALUES(1,'other-only zebra')")
        c.commit(); c.close()
        m = load("plugin/neurovault/__init__.py", "nvp_coll_map")
        saved = {k: os.environ.get(k) for k in ("NEUROVAULT_COLLECTIONS", "VV_COLLECTIONS")}
        os.environ["NEUROVAULT_COLLECTIONS"] = f"main={self.db},other={other}"
        os.environ.pop("VV_COLLECTIONS", None)
        try:
            m._state["get"] = lambda: {"socket": os.path.join(self.d, "nope.sock"), "db": self.db}
            out = m.handle_search({"query": "other-only", "collection": "other"})
            self.assertTrue(out.startswith("degraded: word-only (daemon unreachable"), out)
            self.assertIn("other-only", out)
            self.assertNotIn("a.md", out)
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def test_plugin_not_configured(self):
        """No socket and no db must reach the not-configured error, not an unknown-collection one."""
        home = tempfile.mkdtemp()
        keys = ("HOME", "NEUROVAULT_SOCK", "VV_SOCK", "NEUROVAULT_DB", "VV_DB",
                "NEUROVAULT_COLLECTIONS", "VV_COLLECTIONS")
        saved = {k: os.environ.get(k) for k in keys}
        os.environ["HOME"] = home
        for k in keys[1:]:
            os.environ.pop(k, None)
        try:
            m = load("plugin/neurovault/__init__.py", "nvp_notcfg")
            self.assertEqual(m._collection_db({}, ""), "")
            self.assertEqual(m._collection_db({}, "main"), "")
            self.assertEqual(m._collection_db({"collection": "main"}, "main"), "")
            with self.assertRaises(ValueError):
                m._collection_db({}, "other")
            err = json.loads(m.handle_search({"query": "x"}))
            self.assertIn("not configured", err["error"])
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    # ---------- MCP ----------

    def test_mcp(self):
        m = load("mcp/neurovault_mcp.py", "nvm")
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = ""  # never inherit the developer's live daemon
        self.assertIn("a.md", m.do_search({"query": "port 8123"})[0])
        self.assertEqual(m.handle({"method": "tools/list", "id": 1})["tools"][0]["name"], "neurovault_search")
        init = m.handle({"method": "initialize", "id": 1, "params": {}})
        self.assertEqual(init["serverInfo"]["name"], "neurovault")
        self.assertTrue(init["instructions"])  # tells the agent when to call which tool
        self.assertIsNone(m.handle({"method": "nope", "id": 2}))

    def test_mcp_stdio(self):
        msgs = '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' \
               '{"jsonrpc":"2.0","id":2,"method":"bogus"}\n'
        out = subprocess.run([sys.executable, os.path.join(ROOT, "mcp/neurovault_mcp.py")], input=msgs,
                             capture_output=True, text=True, timeout=20).stdout.splitlines()
        self.assertEqual(json.loads(out[0])["result"]["tools"][0]["name"], "neurovault_search")
        self.assertEqual(json.loads(out[1])["error"]["code"], -32601)  # unknown method gets a reply

    def test_mcp_degraded_only_when_unreachable(self):
        m = load("mcp/neurovault_mcp.py", "nvm2")
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = os.path.join(self.d, "nope.sock")
        text, err = m.do_search({"query": "Home Assistant port"})
        self.assertFalse(err)
        self.assertTrue(text.startswith("degraded: word-only (daemon unreachable"), text)
        self.assertIn("a.md", text)

    def test_mcp_daemon_error_is_not_degraded(self):
        m = load("mcp/neurovault_mcp.py", "nvm3")
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = self.daemon(err="daemon exploded").path
        text, err = m.do_search({"query": "port"})
        self.assertTrue(err)
        self.assertTrue(text.startswith("error: daemon error:"), text)
        self.assertIn("daemon exploded", text)

    def test_mcp_empty_search_reply_is_no_results(self):
        m = load("mcp/neurovault_mcp.py", "nvm_empty")
        for reply in (b"", b"No results.", b"No results.\n"):
            d = self.daemon(reply=reply)
            m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = d.path
            text, err = m.do_search({"query": "zzzz"})
            self.assertFalse(err, (reply, text))
            self.assertEqual(text.strip(), "No results.", (reply, text))
            self.assertNotIn("daemon error", text)

    def test_mcp_empty_reply_to_non_search_op_errors(self):
        m = load("mcp/neurovault_mcp.py", "nvm_empty_health")
        d = self.daemon(reply=b"")
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = d.path
        with self.assertRaises(m.DaemonError) as cm:
            m._request({"op": "health"})
        self.assertIn("empty reply", str(cm.exception))

    def test_mcp_fast_deep_and_chars(self):
        m = load("mcp/neurovault_mcp.py", "nvm4")
        d = self.daemon(echo=True)
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = d.path
        m.do_search({"query": "port"})
        m.do_search({"query": "port", "depth": "deep", "chars": 4000, "limit": 20})
        self.assertIs(d.seen[0]["rerank"], False)
        self.assertEqual((d.seen[0]["k"], d.seen[0]["chars"]), (5, 500))
        self.assertIs(d.seen[1]["rerank"], True)
        self.assertEqual((d.seen[1]["k"], d.seen[1]["chars"]), (20, 4000))
        self.assertTrue(m.do_search({"query": "port", "depth": "slow"})[1])

    def test_mcp_health(self):
        m = load("mcp/neurovault_mcp.py", "nvm5")
        d = self.daemon(reply=json.dumps({"chunks": 2, "files": 1, "daemon": True}).encode())
        m.DB = self.db; m.COLLECTIONS = {}; m.SOCK = d.path
        text, err = m.do_health({})
        self.assertFalse(err); self.assertEqual(json.loads(text)["chunks"], 2)
        m.SOCK = os.path.join(self.d, "nope.sock")
        text, err = m.do_health({})
        self.assertFalse(err)
        self.assertTrue(text.startswith("degraded: daemon unreachable"))
        self.assertFalse(json.loads(text.split("\n", 1)[1])["daemon"])
        m.SOCK = self.daemon(err="unknown op 'health'").path  # old daemon: local facts, reason kept
        text, err = m.do_health({})
        self.assertFalse(err)
        self.assertIn("daemon error: unknown op", json.loads(text)["daemon_error"])

    def test_mcp_read_resolves_prefixed_vault_paths(self):
        """Prefixed index paths (agent/...) must read from the mapped agent vault."""
        notes = os.path.join(self.d, "notes"); agent = os.path.join(self.d, "agent")
        os.makedirs(os.path.join(notes, "Folder")); os.makedirs(os.path.join(agent, "Memories"))
        with open(os.path.join(notes, "Folder", "Note.md"), "w") as f: f.write("root note")
        with open(os.path.join(agent, "Memories", "AgentNote.md"), "w") as f: f.write("agent note")
        outside = os.path.join(self.d, "secret.md")
        with open(outside, "w") as f: f.write("secret")
        os.symlink(outside, os.path.join(agent, "evil.md"))
        vv = f"={os.path.realpath(notes)},agent/={os.path.realpath(agent)}"
        saved = {k: os.environ.get(k) for k in ("NEUROVAULT_VAULTS", "NEUROVAULT_ROOTS", "VV_VAULTS", "VV_DB")}
        os.environ["NEUROVAULT_VAULTS"] = vv
        os.environ.pop("NEUROVAULT_ROOTS", None)
        try:
            m = load("mcp/neurovault_mcp.py", "nvm_prefixed")
            m.ROOTS = [os.path.realpath(notes), os.path.realpath(agent)]
            self.assertEqual(m.do_read({"path": "agent/Memories/AgentNote.md"}), ("agent note", False))
            self.assertEqual(m.do_read({"path": "Folder/Note.md"}), ("root note", False))
            self.assertTrue(m.do_read({"path": "agent/evil.md"})[0].startswith("error: no note"))
            self.assertTrue(m.do_read({"path": "agent/../secret.md"})[0].startswith("error: path may not contain"))
            self.assertTrue(m.do_read({"path": outside})[0].startswith("error: no note"))
            # mcp_env must export the same prefix=root mapping to MCP clients.
            os.environ["VV_VAULTS"] = vv
            os.environ["VV_DB"] = self.db
            v = load("neurovault/vaultvec.py", "vv_env_prefixed")
            exported = v.mcp_env()["NEUROVAULT_VAULTS"]
            self.assertEqual(exported, f"={os.path.abspath(notes)},agent/={os.path.abspath(agent)}")
        finally:
            for k, val in saved.items():
                if val is None: os.environ.pop(k, None)
                else: os.environ[k] = val

    def test_read_containment(self):
        m = load("mcp/neurovault_mcp.py", "nvm6")
        vault = os.path.join(self.d, "vault"); os.makedirs(os.path.join(vault, "Folder"))
        note = os.path.join(vault, "Folder", "Note.md")
        with open(note, "w") as f: f.write("hello port 8123")
        outside = os.path.join(self.d, "secret.md")
        with open(outside, "w") as f: f.write("secret")
        os.symlink(outside, os.path.join(vault, "evil.md"))
        m.ROOTS = [os.path.realpath(vault)]
        self.assertEqual(m.do_read({"path": "Folder/Note.md"}), ("hello port 8123", False))
        self.assertEqual(m.do_read({"path": note})[0], "hello port 8123")  # absolute path inside is fine
        self.assertTrue(m.do_read({"path": "../secret.md"})[0].startswith("error: path may not contain"))
        self.assertTrue(m.do_read({"path": outside})[0].startswith("error: no note"))
        self.assertTrue(m.do_read({"path": "evil.md"})[0].startswith("error: no note"))  # symlink escape
        self.assertEqual(m.do_read({"path": "Folder/Note.md", "max_chars": 5})[0].splitlines()[0], "hello")
        self.assertIn("truncated", m.do_read({"path": "Folder/Note.md", "max_chars": 5})[0])
        self.assertIn("required", m.do_read({})[0])
        m.ROOTS = []
        self.assertIn("no vault roots configured", m.do_read({"path": "x.md"})[0])

    def test_coll_db_rejects_unknown(self):
        v = load("neurovault/vaultvec.py", "vv_test")
        old = os.environ.pop("VV_COLLECTIONS", None)
        try:
            self.assertEqual(v.coll_db("main"), v.DB)
            with self.assertRaises(ValueError): v.coll_db("other")
            os.environ["VV_COLLECTIONS"] = "main=/tmp/a.db,other=/tmp/b.db"
            self.assertEqual(v.coll_db("other"), "/tmp/b.db")
            with self.assertRaises(ValueError): v.coll_db("nope")
        finally:
            os.environ.pop("VV_COLLECTIONS", None)
            if old is not None: os.environ["VV_COLLECTIONS"] = old

    def test_mcp_config_shape(self):
        v = load("neurovault/vaultvec.py", "vv_cfg")
        oc = v.mcp_config("opencode")
        srv = oc["mcp"]["servers"]["neurovault"]
        self.assertEqual(srv["type"], "local")
        self.assertIsInstance(srv["command"], list)  # v2: array, not a string
        self.assertIn("environment", srv)
        self.assertNotIn("mcpServers", oc)
        self.assertEqual(set(srv) - {"type", "command", "environment", "protocol"}, set())  # schema allows no extra
        self.assertIsInstance(v.mcp_config("claude")["mcpServers"]["neurovault"]["command"], str)
        self.assertIn("[mcp_servers.neurovault]", v.mcp_config("codex"))
        self.assertIn("mcp_servers", v.mcp_config("hermes"))
        with self.assertRaises(ValueError): v.mcp_config("cursor")

    def test_mcp_db_path_expansion(self):
        """'~' in NEUROVAULT_DB / COLLECTIONS must expand for collection_db and local_health."""
        home = tempfile.mkdtemp()
        make_db(os.path.join(home, "x.db"))
        expanded = os.path.join(home, "x.db")
        saved = {k: os.environ.get(k) for k in ("HOME", "NEUROVAULT_DB", "NEUROVAULT_COLLECTIONS")}
        os.environ["HOME"] = home
        os.environ["NEUROVAULT_DB"] = "~/x.db"
        os.environ.pop("NEUROVAULT_COLLECTIONS", None)
        try:
            m = load("mcp/neurovault_mcp.py", "nvm_expand_env")
            m.SOCK = ""; m.COLLECTIONS = {}
            self.assertEqual(m.collection_db("main"), expanded)
            h = m.local_health("main")
            self.assertNotIn("index file does not exist", h.get("error", ""))
            self.assertEqual(h["db"], expanded)

            m.DB = "~/x.db"
            self.assertEqual(m.collection_db("main"), expanded)
            h = m.local_health("main")
            self.assertNotIn("index file does not exist", h.get("error", ""))
            self.assertEqual(h["db"], expanded)

            m.COLLECTIONS = {"main": "~/x.db"}
            self.assertEqual(m.collection_db("main"), expanded)
            h = m.local_health("main")
            self.assertNotIn("index file does not exist", h.get("error", ""))
            self.assertEqual(h["db"], expanded)
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def test_mcp_bad_env_values_do_not_raise(self):
        saved = {k: os.environ.get(k) for k in ("NEUROVAULT_TIMEOUT", "NEUROVAULT_DIM")}
        os.environ["NEUROVAULT_TIMEOUT"] = "abc"
        os.environ["NEUROVAULT_DIM"] = "xyz"
        try:
            m = load("mcp/neurovault_mcp.py", "nvm_badenv")
            self.assertEqual(m.TIMEOUT, 10.0)
            self.assertEqual(m.DIM, 384)
            os.environ["NEUROVAULT_TIMEOUT"] = "-5"
            m = load("mcp/neurovault_mcp.py", "nvm_badenv2")
            self.assertEqual(m.TIMEOUT, 10.0)
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v

    def test_mcp_handle_non_dict_params(self):
        m = load("mcp/neurovault_mcp.py", "nvm_params")
        out = m.handle({"method": "initialize", "id": 1, "params": [1]})
        self.assertEqual(out["serverInfo"]["name"], "neurovault")
        out = m.handle({"method": "tools/call", "id": 2, "params": [1]})
        self.assertIsInstance(out, dict)
        self.assertTrue(out["isError"])

    def test_unknown_collection_is_an_error(self):
        m = load("mcp/neurovault_mcp.py", "nvm_coll")
        m.SOCK = ""; m.DB = self.db; m.COLLECTIONS = {}
        text, err = m.do_search({"query": "home port", "collection": "nope"})
        self.assertTrue(err, text)
        self.assertIn("unknown collection", text)
        h, err = m.do_health({"collection": "nope"})
        self.assertTrue(err, h)

    def test_engine_coll_db_rejects_unknown(self):
        os.environ["VV_COLLECTIONS"] = "main=/tmp/x.db,other=/tmp/y.db"
        try:
            v = load("neurovault/vaultvec.py", "vv_cons")
            self.assertEqual(v.coll_db("other"), "/tmp/y.db")
            with self.assertRaises(ValueError) as cm: v.coll_db("nope")
            self.assertIn("unknown collection", str(cm.exception))
            self.assertEqual(v.default_coll(), "main")
            os.environ["VV_COLL"] = "other"; self.assertEqual(v.default_coll(), "other")
        finally:
            os.environ.pop("VV_COLLECTIONS", None); os.environ.pop("VV_COLL", None)

    def test_sync_guard(self):
        """An empty bank reply must not wipe the mirrored facts."""
        db = self.db; c = sqlite3.connect(db)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        c.execute("INSERT INTO factmap VALUES('f1',1,'x')"); c.commit(); c.close()
        sf = load("tools/sync_facts.py", "nvs")
        sf.dump_facts = lambda: []
        real_con = sf.v.con  # sf.v is the cached vaultvec module: restore it or later tests inherit the stub
        sf.v.con = lambda p: sqlite3.connect(p)
        sf.DB = db
        try:
            with self.assertRaises(SystemExit): sf.main()
        finally:
            sf.v.con = real_con
        self.assertEqual(sqlite3.connect(db).execute("SELECT count(*) FROM chunks").fetchone()[0], 2)

    def test_sync_sweep_spares_files_the_indexer_owns(self):
        """The mirror sweep must not delete a real page under a fact-shaped folder. SQLite LIKE is
        case-insensitive, so 'hindsight/facts/x.md' used to match the 'HINDSIGHT/facts' prefix."""
        vault = os.path.join(self.d, "vault")
        for d in (os.path.join(vault, "hindsight", "facts"), os.path.join(vault, "HINDSIGHT", "facts")):
            os.makedirs(d)
        open(os.path.join(vault, "hindsight", "facts", "lower.md"), "w").write("# lower\n\nthe lowercase note\n")
        open(os.path.join(vault, "HINDSIGHT", "facts", "upper.md"), "w").write("# upper\n\nthe uppercase note\n")
        db = os.path.join(self.d, "sync.db")
        old = {k: os.environ.get(k) for k in ("VV_HOME", "VV_DB")}
        os.environ.update(VV_HOME=vault, VV_DB=db)
        try:
            eng = load("neurovault/vaultvec.py", "vv_sweep")
            eng.index()
        finally:
            for k, x in old.items():
                if x is None: os.environ.pop(k, None)
                else: os.environ[k] = x
        orphan = "HINDSIGHT/facts/observation/2026-01-01"  # a real mirror chunk with no factmap row
        c = eng.con(db)
        rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        (orphan, 999, "[observation] orphan")).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, "[observation] orphan"))
        c.commit(); c.close()

        sf = load("tools/sync_facts.py", "nvs_sweep")
        sf.v = eng  # not the sys.modules copy an earlier model-switch test may have frozen
        sf.dump_facts = lambda: []
        sf.DB = db
        sf.STATE = db + ".sync.json"
        sf.main()

        keep = {r[0] for r in sqlite3.connect(db).execute("SELECT path FROM chunks")}
        self.assertIn("hindsight/facts/lower.md", keep)   # case-sensitive prefix: never swept
        self.assertIn("HINDSIGHT/facts/upper.md", keep)   # same prefix, but the indexer owns the path
        self.assertNotIn(orphan, keep)                    # a true orphan is still swept

    def test_sync_dump_facts_pages_without_total(self):
        """A missing 'total' must not stop paging after the first full page."""
        sf = load("tools/sync_facts.py", "nvs_page")
        old_page = sf.PAGE
        sf.PAGE = 2

        def fact(i):
            return {"id": f"f{i}", "fact_type": "world", "text": f"fact {i}", "state": "valid"}

        class Resp:
            def __init__(self, payload): self.payload = payload
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps(self.payload).encode()

        def run(pages):
            calls = []
            old_open = sf.urllib.request.urlopen

            def fake(url, timeout=120, **kw):
                calls.append(url)
                i = len(calls) - 1
                if i >= len(pages):
                    raise AssertionError("paged past the end")
                return Resp(pages[i])

            sf.urllib.request.urlopen = fake
            try:
                return sf.dump_facts(), calls
            finally:
                sf.urllib.request.urlopen = old_open

        try:
            facts, calls = run([{"items": [fact(1), fact(2)]},
                                {"items": [fact(3)]}])
            self.assertEqual([f["id"] for f in facts], ["f1", "f2", "f3"])
            self.assertEqual(len(calls), 2)
            facts, calls = run([{"total": 3, "items": [fact(1), fact(2)]},
                                {"total": 3, "items": [fact(3)]}])
            self.assertEqual([f["id"] for f in facts], ["f1", "f2", "f3"])
            self.assertEqual(len(calls), 2)
            facts, calls = run([{"total": 2, "items": [fact(1), fact(2)]}])
            self.assertEqual([f["id"] for f in facts], ["f1", "f2"])
            self.assertEqual(len(calls), 1)
        finally:
            sf.PAGE = old_page

    def test_sync_skips_malformed_bank_items(self):
        """Malformed bank rows (missing id/type/text) are skipped and counted, not KeyError."""
        db = os.path.join(self.d, "malformed.db")
        self._with_env(VV_DB=db, VV_HOME=self.d, VV_DIM="384")
        v = load("neurovault/vaultvec.py", "nv_malformed")
        sf = load("tools/sync_facts.py", "nvs_malformed")
        sf.v = v; sf.DB = db; sf.STATE = db + ".sync.json"
        facts = [
            {"id": "good", "fact_type": "world", "text": "a valid fact"},
            {"fact_type": "world", "text": "missing id"},
            {"id": "bad-type", "text": "missing fact type"},
            {"id": "bad-text", "fact_type": "world"},
        ]
        sf.dump_facts = lambda: facts

        class Fake:
            def embed(self, texts, **kw):
                return ([0.0] * v.DIM for _ in texts)

        sf.v.embedder = lambda **kw: Fake()
        sf.main()

        with open(sf.STATE) as fh:
            stats = json.load(fh)
        self.assertEqual(stats["skipped_malformed"], 3)
        c = sqlite3.connect(db)
        rows = c.execute("SELECT path, text FROM chunks WHERE path LIKE ?", (sf.PATH + "/%",)).fetchall()
        c.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "[world] a valid fact")

        # The main loop (existing factmap, so seeding is bypassed) must skip them too.
        db2 = os.path.join(self.d, "malformed-main.db")
        sf2 = load("tools/sync_facts.py", "nvs_malformed_main")
        sf2.v = v; sf2.DB = db2; sf2.STATE = db2 + ".sync.json"
        c = v.con(db2)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        ("HINDSIGHT/facts/world/2026-01-01", 0, "[world] old fact")).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, "[world] old fact"))
        c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, v.vec_blob([0.0] * v.DIM)))
        c.execute("INSERT INTO factmap VALUES('old',?,?)", (rid, "x"))
        c.commit(); c.close()
        sf2.dump_facts = lambda: facts
        sf2.v.embedder = lambda **kw: Fake()
        sf2.main()
        with open(sf2.STATE) as fh:
            stats2 = json.load(fh)
        self.assertEqual(stats2["skipped_malformed"], 3)
        c = sqlite3.connect(db2)
        self.assertIn("[world] a valid fact",
                      [r[0] for r in c.execute("SELECT text FROM chunks").fetchall()])
        c.close()

    def test_sync_creates_fresh_db_parent(self):
        """A fresh nested VV_FACT_DB must have its parent created before the writer lock."""
        base = tempfile.mkdtemp()
        db = os.path.join(base, "new", "sub", "index.db")
        self._with_env(VV_DB=db, VV_HOME=self.d,
                       VV_MODEL="BAAI/bge-small-en-v1.5", VV_DIM="384")
        v = load("neurovault/vaultvec.py", "nv_fresh_sync")
        sf = load("tools/sync_facts.py", "nvs_fresh")
        sf.v = v
        sf.DB = db; sf.STATE = db + ".sync.json"
        sf.dump_facts = lambda: []
        sf.main()
        self.assertTrue(os.path.exists(db))
        self.assertTrue(os.path.exists(sf.STATE))

    def test_model_mismatch_refusal(self):
        """An index built with another model/dim must be refused, not silently mis-searched."""
        db = os.path.join(self.d, "other.db")
        c = sqlite3.connect(db)
        c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        c.execute("INSERT INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        c.execute("INSERT INTO meta VALUES('dim','384')")
        c.commit(); c.close()
        saved = {k: os.environ.get(k) for k in ("VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM")}
        os.environ.update(VV_DB=db, VV_HOME=self.d, VV_MODEL="BAAI/bge-small-en-v1.5", VV_DIM="768")
        try:
            m = load("neurovault/vaultvec.py", "nv_mismatch")
            with self.assertRaises(SystemExit) as cm: m.index()
            self.assertIn("384", str(cm.exception)); self.assertIn("768", str(cm.exception))
            with self.assertRaises(SystemExit): m.search("welcome")  # search must refuse too, before embedding
        finally:
            for k, v_ in saved.items():
                if v_ is None: os.environ.pop(k, None)
                else: os.environ[k] = v_

    def test_legacy_index_refuses_nondefault_model(self):
        """A pre-meta index with rows must not be searched with a non-default model (unverifiable)."""
        db = os.path.join(self.d, "legacy.db")
        c = sqlite3.connect(db)
        c.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
        c.execute("INSERT INTO chunks(path,n,text) VALUES('a.md',0,'x')"); c.commit(); c.close()
        saved = {k: os.environ.get(k) for k in ("VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM")}
        os.environ.update(VV_DB=db, VV_HOME=self.d,
                          VV_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", VV_DIM="384")
        try:
            m = load("neurovault/vaultvec.py", "nv_legacy")
            with self.assertRaises(SystemExit) as cm: m.search("x")
            self.assertIn("predates model tracking", str(cm.exception))
        finally:
            for k, v_ in saved.items():
                if v_ is None: os.environ.pop(k, None)
                else: os.environ[k] = v_

    def test_model_mismatch_same_dim(self):
        """Same dimension, different model must be refused (the model branch, not just the dim one)."""
        db = os.path.join(self.d, "same.db")
        c = sqlite3.connect(db)
        c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        c.execute("INSERT INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        c.execute("INSERT INTO meta VALUES('dim','384')")
        c.commit(); c.close()
        saved = {k: os.environ.get(k) for k in ("VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM")}
        os.environ.update(VV_DB=db, VV_HOME=self.d,
                          VV_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", VV_DIM="384")
        try:
            m = load("neurovault/vaultvec.py", "nv_samedim")
            with self.assertRaises(SystemExit) as cm: m.search("welcome")
            msg = str(cm.exception)
            self.assertIn("bge-small", msg); self.assertIn("multilingual", msg)
        finally:
            for k, v_ in saved.items():
                if v_ is None: os.environ.pop(k, None)
                else: os.environ[k] = v_

    def test_index_rebuilds_on_model_change(self):
        """A same-dim model switch rebuilds; a pre-upgrade index is only stamped under the default model."""
        def db_with(chunks, meta):
            p = os.path.join(tempfile.mkdtemp(), "x.db"); c = sqlite3.connect(p)
            if meta is not None:
                c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
                c.execute("INSERT INTO meta VALUES('model',?)", (meta,)); c.execute("INSERT INTO meta VALUES('dim','384')")
            c.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
            for _ in range(chunks): c.execute("INSERT INTO chunks(path,n,text) VALUES('a.md',0,'x')")
            c.commit(); c.close(); return p
        saved = {k: os.environ.get(k) for k in ("VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM")}
        try:
            os.environ.update(VV_HOME=self.d, VV_DIM="384",
                              VV_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            m = load("neurovault/vaultvec.py", "nv_rebuild")
            c = sqlite3.connect(db_with(1, "BAAI/bge-small-en-v1.5"))
            self.assertTrue(m._index_action(c)[0])   # known model, same dim -> rebuild
            c.close()
            c = sqlite3.connect(db_with(1, None))
            self.assertTrue(m._index_action(c)[0])   # pre-upgrade (no meta) + non-default -> rebuild
            c.close()
            os.environ["VV_MODEL"] = "BAAI/bge-small-en-v1.5"
            m = load("neurovault/vaultvec.py", "nv_stamp")
            c = sqlite3.connect(db_with(1, None))
            self.assertEqual(m._index_action(c), (False, ""))  # pre-upgrade + default -> just stamp
            c.close()
        finally:
            for k, v_ in saved.items():
                if v_ is None: os.environ.pop(k, None)
                else: os.environ[k] = v_


    def test_model_switch_resyncs_facts(self):
        """A model switch clears factmap, so the next sync re-inserts the Hindsight mirror."""
        db = os.path.join(self.d, "facts.db")
        model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self._with_env(VV_DB=db, VV_HOME=self.d, VV_MODEL=model, VV_DIM="384")
        v = load("neurovault/vaultvec.py", "nv_switch")
        text = "[world] cats are nice"
        c = v.con(db)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", ("HINDSIGHT/facts", 0, text)).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, text))
        c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, v.vec_blob([0.0] * v.DIM)))
        c.execute("INSERT INTO factmap VALUES('f1',?,?)", (rid, hashlib.sha1(text.encode()).hexdigest()[:16]))
        c.commit()
        v._clear(c)  # what index() does on a model change
        self.assertEqual(c.execute("SELECT count(*) FROM factmap").fetchone()[0], 0)
        c.execute("INSERT OR REPLACE INTO meta VALUES('model',?)", (model,))
        c.execute("INSERT OR REPLACE INTO meta VALUES('dim','384')")
        c.commit(); c.close()

        sf = load("tools/sync_facts.py", "nvs_switch")
        sf.v = v
        sf.DB = db; sf.STATE = db + ".sync.json"
        sf.dump_facts = lambda: [{"id": "f1", "fact_type": "world", "text": "cats are nice"}]

        class Fake:
            def embed(self, texts, **kw):
                return ([0.0] * v.DIM for _ in texts)
        sf.v.embedder = lambda **kw: Fake()
        sf.main()  # must not trust a dangling factmap row as "already synced"
        c = sqlite3.connect(db)
        # facts carry their type and date in the path: HINDSIGHT/facts/<type>/<YYYY-MM-DD>
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path LIKE ?", (sf.PATH + "/%",)).fetchone()[0], 1)
        self.assertEqual(c.execute("SELECT count(*) FROM factmap").fetchone()[0], 1)

    def test_sync_embeds_facts_in_batches(self):
        """The hourly mirror must not pay one embed call per fact; batch them and keep the same rows."""
        db = os.path.join(self.d, "batch.db")
        self._with_env(VV_DB=db, VV_HOME=self.d, VV_DIM="384")
        v = load("neurovault/vaultvec.py", "nv_batch")
        sf = load("tools/sync_facts.py", "nvs_batch")
        sf.v = v; sf.DB = db; sf.STATE = db + ".sync.json"
        sf.dump_facts = lambda: [{"id": f"f{i}", "fact_type": "world", "text": f"fact number {i}"}
                                 for i in range(70)]
        calls = []

        class Fake:
            def embed(self, texts, **kw):
                batch = list(texts); calls.append(len(batch))
                return ([0.0] * v.DIM for _ in batch)

        sf.v.embedder = lambda **kw: Fake()
        os.environ["VV_FACT_BATCH"] = "32"
        try: sf.main()
        finally: os.environ.pop("VV_FACT_BATCH", None)
        self.assertEqual(calls, [32, 32, 6])
        c = sqlite3.connect(db)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path LIKE ?", (sf.PATH + "/%",)).fetchone()[0], 70)
        self.assertEqual(c.execute("SELECT count(*) FROM factmap").fetchone()[0], 70)

    def test_rebuild_still_guards_against_wrong_vault(self):
        """A model-switch rebuild must refuse a wrong vault too (the mass-delete guard cannot be dodged)."""
        db = os.path.join(self.d, "mass.db")
        vault = tempfile.mkdtemp()
        for n in ("een.md", "twee.md"):
            with open(os.path.join(vault, n), "w", encoding="utf-8") as fh: fh.write("# note\n")
        self._with_env(VV_DB=db, VV_HOME=vault, VV_DIM="384",
                       VV_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        m = load("neurovault/vaultvec.py", "nv_mass")
        c = m.con(db)
        c.execute("INSERT OR REPLACE INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('dim','384')")
        for i in range(30):
            c.execute("INSERT INTO files VALUES(?,?)", (f"n{i}.md", "x"))
        c.execute("INSERT INTO chunks(path,n,text) VALUES('n0.md',0,'x')")
        c.commit(); c.close()
        with self.assertRaises(SystemExit) as cm: m.index()
        self.assertIn("refusing to drop", str(cm.exception))
        self.assertEqual(sqlite3.connect(db).execute("SELECT count(*) FROM files").fetchone()[0], 30)

    def test_identity_rechecked_after_another_process_commits(self):
        """A warm daemon must re-check when the CLI rebuilds the index underneath it."""
        db = os.path.join(self.d, "warm.db")
        self._with_env(VV_DB=db, VV_HOME=self.d, VV_MODEL="BAAI/bge-small-en-v1.5", VV_DIM="384")
        m = load("neurovault/vaultvec.py", "nv_warm")
        c = m.con(db)
        c.execute("INSERT OR REPLACE INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('dim','384')")
        c.commit()
        m.check_identity(c)  # cached for this data_version
        other = sqlite3.connect(db)  # what `neurovault index` does under a warm daemon
        other.execute("UPDATE meta SET value=? WHERE key='model'",
                      ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",))
        other.commit(); other.close()
        with self.assertRaises(SystemExit) as cm: m.check_identity(c)
        self.assertIn("multilingual", str(cm.exception))
        c.close()

    def test_replaced_index_file_is_detected(self):
        """`rm index.db && neurovault index` under a warm daemon must not serve the old inode."""
        db = os.path.join(self.d, "replaced.db")
        self._with_env(VV_DB=db, VV_HOME=self.d, VV_MODEL="BAAI/bge-small-en-v1.5", VV_DIM="384")
        m = load("neurovault/vaultvec.py", "nv_replaced")
        c = m.con(db)
        c.execute("INSERT OR REPLACE INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        c.execute("INSERT OR REPLACE INTO meta VALUES('dim','384')")
        c.commit()
        m.check_identity(c)  # records the inode this connection is reading
        for suffix in ("", "-wal", "-shm"):
            try: os.unlink(db + suffix)
            except FileNotFoundError: pass
        fresh = sqlite3.connect(db)
        fresh.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        fresh.execute("INSERT INTO meta VALUES('model','BAAI/bge-small-en-v1.5')")
        fresh.commit(); fresh.close()
        with self.assertRaises(SystemExit) as cm: m.check_identity(c)
        self.assertIn("replaced", str(cm.exception))
        c.close()


if __name__ == "__main__":
    unittest.main()
