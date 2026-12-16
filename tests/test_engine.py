"""Engine tests: chunking, supersede demotion, mass-delete guard, title boost, daemon protocol.

Run: python -m unittest discover tests
Needs sqlite-vec (same as the engine); the daemon test runs in VV_MODE=fts so no embedding
model is downloaded.
"""
import contextlib, importlib.util, json, os, socket, sqlite3, subprocess, sys, tempfile, time, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "neurovault", "vaultvec.py")


@contextlib.contextmanager
def vv_env(**kw):
    """Replace (not merge) the VV_* environment so each test config is the effective one."""
    old = {k: os.environ.get(k) for k in list(os.environ) if k.startswith("VV_")}
    for k in old:
        del os.environ[k]
    os.environ.update({k: str(v) for k, v in kw.items()})
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith("VV_")]:
            del os.environ[k]
        for k, val in old.items():
            if val is not None:
                os.environ[k] = val


def load_engine(name):
    spec = importlib.util.spec_from_file_location(name, ENGINE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def add_chunk(c, path, text, n=0):
    rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", (path, n, text)).lastrowid
    c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, text))
    return rid


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with vv_env(VV_HOME=os.path.join(self.tmp, "v"), VV_DB=os.path.join(self.tmp, "i.db"), VV_CHUNK=1000, VV_OVERLAP=200):
            self.v = load_engine("vv_chunk")

    def test_plain_windows_overlap(self):
        parts = self.v.chunk("a" * 2500)
        self.assertEqual([len(p) for p in parts], [1000, 1000, 900])
        self.assertEqual(parts[0][-200:], parts[1][:200])  # overlap keeps facts near a boundary findable

    def test_bullet_lines_are_never_cut(self):
        lines = [f"- fact {i}: the value is {1000 + i}" for i in range(80)]
        parts = self.v.chunk("\n".join(lines))
        self.assertGreater(len(parts), 1)
        joined = "".join(parts)
        for line in lines:
            self.assertIn(line, joined)
        for part in parts:
            self.assertTrue(part.endswith("\n"))  # whole lines only

    def test_crumbs_carry_the_heading_path(self):
        text = "# Gateway\nPort 8124.\n## Storage\nDS923 keeps the files."
        parts = self.v.chunk_md(text, "Home")
        self.assertEqual(parts, ["Home › Gateway\nPort 8124.", "Home › Gateway › Storage\nDS923 keeps the files."])

    def test_overlap_at_or_above_chunk_refuses_instead_of_hanging(self):
        with vv_env(VV_HOME=os.path.join(self.tmp, "v2"), VV_DB=os.path.join(self.tmp, "i2.db"),
                    VV_CHUNK=100, VV_OVERLAP=200):
            with self.assertRaises(SystemExit) as e:
                load_engine("vv_bad")
            self.assertIn("VV_OVERLAP", str(e.exception))

    def test_small_chunks_with_large_overlap_terminate(self):
        with vv_env(VV_HOME=os.path.join(self.tmp, "v3"), VV_DB=os.path.join(self.tmp, "i3.db"),
                    VV_CHUNK=120, VV_OVERLAP=100):
            v = load_engine("vv_small")
            parts = v.chunk("abc " * 800)
            self.assertGreater(len(parts), 1)
            self.assertTrue(all(len(p) <= 120 for p in parts))
            md = v.chunk_md("# " + "A" * 500 + "\n" + "b" * 3000, "T")
            self.assertLess(len(md), 200)  # a 1-char step would explode this


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = dict(VV_HOME=os.path.join(self.tmp, "v"), VV_DB=os.path.join(self.tmp, "i.db"),
                        VV_MODE="fts", VV_RERANKER="", VV_SUPERSEDE=0.5)

    def _db(self, chunks):
        with vv_env(**self.env):
            v = load_engine("vv_rank")
            c = v.con()
            for path, text in chunks:
                add_chunk(c, path, text)
            c.commit()
            return v, c

    def test_title_boost_beats_a_higher_bm25_rank(self):
        v, _ = self._db([("Misc/notes.md", "falcon deploy falcon deploy falcon deploy"),
                         ("Work/Falcon deploy.md", "falcon deploy")])
        hits = v.search("falcon deploy", 2)
        self.assertEqual(hits[0][1], "Work/Falcon deploy.md")  # title path words weigh 1.35x
        os.environ["VV_FIELD"] = "0"
        try:
            self.assertEqual(v.search("falcon deploy", 2)[0][1], "Misc/notes.md")
        finally:
            del os.environ["VV_FIELD"]

    def test_title_boost_does_not_match_inside_a_word(self):
        v, _ = self._db([("Misc/Reports.md", "the api port is 8124"),
                         ("Misc/Port.md", "the api port is 8124")])
        self.assertEqual(v.search("api port", 2)[0][1], "Misc/Port.md")  # 'port' must not boost Reports.md

    def test_supersede_demotes_a_log_quoting_the_old_value(self):
        page = "# Home Assistant\nIt listens on port 8124.\n\n## Changed\n- 2026-03-02: `port 8123` → `port 8124` after the move.\n"
        log = "Home Assistant is up on port 8123, port 8123, port 8123.\n"
        v, c = self._db([("Life/Home Assistant.md", page), ("Sessions/2026-03-02.md", log)])
        self.assertEqual(v.superseded(c), [("port 8123", "port 8124")])
        hits = v.search("home assistant port", 2)
        self.assertEqual(hits[0][1], "Life/Home Assistant.md")  # the log chunk ranks first without the demotion

    def test_alts_must_be_a_list_of_strings(self):
        with vv_env(**self.env):
            v = load_engine("vv_alts")
            with self.assertRaises(ValueError):
                v.request({"q": "x", "alts": "abc"})
            with self.assertRaises(ValueError):
                v.request({"q": "x", "alts": [1]})


class IndexSafetyTests(unittest.TestCase):
    def test_mass_delete_is_refused_without_force(self):
        tmp = tempfile.mkdtemp()
        empty, db = os.path.join(tmp, "empty"), os.path.join(tmp, "i.db")
        os.makedirs(empty)
        with vv_env(VV_HOME=empty, VV_DB=db):
            v = load_engine("vv_guard")
            c = v.con()
            for i in range(30):
                c.execute("INSERT INTO files VALUES(?,?)", (f"Notes/{i}.md", "sig"))
            c.commit()
            with self.assertRaises(SystemExit) as e:
                v.index()
            self.assertIn("refusing to drop 30/30", str(e.exception))
            self.assertEqual(c.execute("SELECT count(*) FROM files").fetchone()[0], 30)
            os.environ["VV_FORCE"] = "1"
            v.index()  # explicit override still lets an intentionally empty vault be indexed
            self.assertEqual(c.execute("SELECT count(*) FROM files").fetchone()[0], 0)

    def test_small_vault_emptied_is_refused_without_force(self):
        tmp = tempfile.mkdtemp()
        empty, db = os.path.join(tmp, "empty"), os.path.join(tmp, "i.db")
        os.makedirs(empty)
        with vv_env(VV_HOME=empty, VV_DB=db):
            v = load_engine("vv_small_guard")
            c = v.con()
            for i in range(3):
                c.execute("INSERT INTO files VALUES(?,?)", (f"Notes/{i}.md", "sig"))
            c.commit()
            with self.assertRaises(SystemExit) as e:
                v.index()
            self.assertIn("is empty", str(e.exception))
            self.assertEqual(c.execute("SELECT count(*) FROM files").fetchone()[0], 3)


class DaemonProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = os.path.join(self.tmp, "index.db")
        self.sock = self.db + ".sock"
        self.env = dict(VV_HOME=os.path.join(self.tmp, "v"), VV_DB=self.db, VV_MODE="fts", VV_SOCK=self.sock)

    def _seed(self):
        with vv_env(**self.env):
            v = load_engine("vv_daemon")
            c = v.con()
            add_chunk(c, "Main.md", "The gateway listens on port 8124.")
            c.commit()

    def test_serve_answers_json_and_reports_bad_requests(self):
        self._seed()
        env = {k: x for k, x in os.environ.items() if not k.startswith("VV_")}
        env.update({k: str(x) for k, x in self.env.items()})
        p = subprocess.Popen([sys.executable, ENGINE, "serve"], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            cl = None
            for _ in range(100):
                try:
                    cl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    cl.connect(self.sock)
                    break
                except OSError:
                    cl.close(); cl = None; time.sleep(0.05)
            else:
                self.fail("daemon did not start")
            cl.close()

            def ask(payload):  # the daemon answers one request per connection, then closes
                cl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                cl.settimeout(10)
                try:
                    cl.connect(self.sock)
                    cl.sendall((payload + "\n").encode())
                    buf = b""
                    while True:
                        chunk = cl.recv(65536)
                        if not chunk: break
                        buf += chunk
                    return buf.decode()
                finally:
                    cl.close()

            resp = ask(json.dumps({"q": "gateway port", "k": 1, "coll": "main"}))
            self.assertIn("### Main.md #0", resp)
            self.assertIn("8124", resp)
            self.assertTrue(ask("{not json").startswith("ERR "))
        finally:
            p.terminate()
            p.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
