"""Engine robustness: one daemon per socket, threaded requests, chunking in the signature, read-only
search connections, the supersede cache, socket mode and configurable private prefixes.

Run with the fastembed venv python: env -u PYTHONPATH -u VIRTUAL_ENV <venv>/bin/python -m unittest discover tests
"""
import importlib.util, json, os, pathlib, shutil, socket, sqlite3, stat, subprocess, sys, tempfile
import threading, time, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "neurovault" / "vaultvec.py"
PY = sys.executable


def load(name, **env):
    """Import vaultvec.py fresh with extra env (module-level config reads env at import)."""
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, ENGINE)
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
    body = "\n".join(f"line {i} the api listens on port {8000 + i}" for i in range(60))
    (vault / "Projects" / "ports.md").write_text(
        "# Ports\n\nThe service ports table.\n\n" + body + "\n\n## Changed\n- 2026-01-02: `8001` → `9001`\n")
    (vault / "Projects" / "notes.md").write_text("# Notes\n\nthe api listens on port 8001 in the old log\n")
    (vault / "Secret").mkdir()
    (vault / "Secret" / "diary.md").write_text("# Diary\n\nnothing about ports here\n")
    return vault


class Index(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.vault = make_vault(self.tmp)
        self.db = self.tmp / "index.db"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def engine(self, name, **env):
        e = {"VV_HOME": str(self.vault), "VV_DB": str(self.db)}
        e.update(env)
        return load(name, **e)

    def test_chunking_knobs_are_in_the_signature(self):
        self.engine("vv_a", VV_CHUNK="1000", VV_OVERLAP="200").index()
        c = sqlite3.connect(self.db)
        sig, n = c.execute("SELECT sig FROM files WHERE path='Projects/ports.md'").fetchone()[0], \
            c.execute("SELECT count(*) FROM chunks").fetchone()[0]
        self.assertIn("c1000o200", sig)
        self.assertEqual(sig.split("+")[0].split(":")[2], "r1")  # row/fact tags still there
        # same files, one chunking knob changed -> every file must be re-chunked
        self.engine("vv_b", VV_CHUNK="300", VV_OVERLAP="50").index()
        c2 = sqlite3.connect(self.db)
        sig2, n2 = c2.execute("SELECT sig FROM files WHERE path='Projects/ports.md'").fetchone()[0], \
            c2.execute("SELECT count(*) FROM chunks").fetchone()[0]
        self.assertIn("c300o50", sig2)
        self.assertGreater(n2, n, "smaller chunks must produce more chunks from unchanged files")

    def test_read_only_search_never_writes(self):
        v = self.engine("vv_ro")
        v.index()
        hits = v.search("api port", 3)
        self.assertTrue(hits and hits[0][1].startswith("Projects/"))
        ro = v.con(self.db, ro=True)
        with self.assertRaises(sqlite3.OperationalError):
            ro.execute("INSERT INTO files(path, sig) VALUES('x','y')")
        with self.assertRaises(sqlite3.OperationalError):
            ro.execute("CREATE TABLE nope(x)")
        self.assertEqual(ro.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_supersede_cache_and_fallback(self):
        v = self.engine("vv_sup")
        v.index()
        c = sqlite3.connect(self.db)
        self.assertEqual(c.execute("SELECT old,new FROM superseded").fetchall(), [("8001", "9001")])
        ro = v.con(self.db, ro=True)
        self.assertEqual(v.superseded(ro), [("8001", "9001")])  # read from the table, no LIKE scan
        c.execute("DROP TABLE superseded"); c.commit()           # an index built before the cache
        self.assertEqual(sorted(v.superseded(ro)), [("8001", "9001")])  # falls back to the scan

    def test_private_prefixes_are_configurable(self):
        v = self.engine("vv_skip", VV_SKIP="Secret/")
        v.index()
        paths = {p for (p,) in sqlite3.connect(self.db).execute("SELECT path FROM chunks")}
        self.assertFalse(any(p.startswith("Secret/") for p in paths), "VV_SKIP must skip extra folders")
        self.assertTrue(any(p.startswith("Projects/") for p in paths))
        # the built-in private folders keep working when VV_SKIP is unset
        self.assertIn("Credentials/", v.SKIP)
        self.assertIn(".obsidian/", v.SKIP)
        if "Agent/other/" in v.DEFAULT_SKIP:  # stripped in the exported tree
            self.assertIn("Agent/other/", v.SKIP)
        # log prefixes are overridable for deployments that lay the vault out differently
        w = self.engine("vv_pre", VV_HS_PREFIX="logs/hindsight/", VV_SESS_PREFIX="logs/sessions/")
        self.assertEqual((w.HS, w.SESS), ("logs/hindsight/", "logs/sessions/"))
        d = self.engine("vv_def")
        self.assertEqual((d.HS, d.SESS), ("Memories/hindsight/", "Sessions/"))

    def test_private_questions_are_not_shipped_in_the_package(self):
        self.assertFalse((ROOT / "neurovault" / "variants.json").exists(),
                         "private eval questions belong in bench/private/")
        BAD_PREFIXES = ("/root/", "/home/", "/mnt/", "/Users/")
        ev = ROOT / "neurovault" / "eval.py"
        if ev.exists():  # the scorer is repo-only, not part of the exported package
            body = ev.read_text()
            self.assertFalse([p for p in BAD_PREFIXES if p in body],
                             "eval.py must stay repo-relative, never point at a home or machine path")

    def test_writer_lock_is_exclusive_across_handles(self):
        v = self.engine("vv_lock")
        f = v.writer_lock(str(self.db), blocking=False)
        self.assertIsNotNone(f)
        self.assertIsNone(v.writer_lock(str(self.db), blocking=False))
        f.close()
        g = v.writer_lock(str(self.db), blocking=False)
        self.assertIsNotNone(g)
        g.close()

    def test_tilde_paths_are_expanded(self):
        v = self.engine("vv_expand_db", VV_DB="~/nv_expand_test.db")
        self.assertEqual(v.DB, os.path.expanduser("~/nv_expand_test.db"))
        old = os.environ.get("VV_COLLECTIONS")
        os.environ["VV_COLLECTIONS"] = "main=~/nv_expand_test.db"
        try:
            self.assertEqual(v.coll_db("main"), os.path.expanduser("~/nv_expand_test.db"))
        finally:
            if old is None: os.environ.pop("VV_COLLECTIONS", None)
            else: os.environ["VV_COLLECTIONS"] = old

    def test_health_closes_its_read_only_connection(self):
        v = self.engine("vv_health_close")
        v.index()
        real = v.con
        closed = []

        class Rec:
            def __init__(self, c):
                self.c = c
            def execute(self, *a, **kw):
                return self.c.execute(*a, **kw)
            def close(self):
                closed.append(True)
                self.c.close()

        v.con = lambda path=None, ro=False: Rec(real(path, ro=ro))
        h = v.health(daemon=False)
        self.assertGreater(h["chunks"], 0)
        self.assertEqual(closed, [True])

    def test_unknown_op_error_lists_supported_ops(self):
        v = self.engine("vv_unknown_op")
        with self.assertRaises(ValueError) as cm:
            v.request({"op": "nope"})
        msg = str(cm.exception)
        for op in ("search", "health", "ping"):
            self.assertIn(op, msg)

    def test_symlinks_outside_the_vault_are_not_indexed(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "secret.md").write_text("# Secret\n\nport 9999\n")
        (self.vault / "Linked.md").symlink_to(outside / "secret.md")
        (self.vault / "InsideLink.md").symlink_to(self.vault / "Projects" / "ports.md")
        self.engine("vv_sym").index()
        paths = {p for (p,) in sqlite3.connect(self.db).execute("SELECT path FROM chunks")}
        self.assertNotIn("Linked.md", paths, "a symlink out of the vault must not be indexed")
        self.assertIn("InsideLink.md", paths)

    def test_top_level_tools_folder_is_skipped(self):
        (self.vault / "_tools").mkdir()
        (self.vault / "_tools" / "top.md").write_text("# Top tools\n\nthe top skip marker\n")
        (self.vault / "Projects" / "_tools").mkdir()
        (self.vault / "Projects" / "_tools" / "nested.md").write_text("# Nested\n\nthe nested skip marker\n")
        (self.vault / "Projects" / "my_tools.md").write_text("# My tools\n\na regular tools note\n")
        self.engine("vv_tools").index()
        paths = {p for (p,) in sqlite3.connect(self.db).execute("SELECT path FROM chunks")}
        self.assertNotIn("_tools/top.md", paths, "a top-level _tools folder must be skipped")
        self.assertNotIn("Projects/_tools/nested.md", paths, "a nested _tools folder must stay skipped")
        self.assertIn("Projects/ports.md", paths)
        self.assertIn("Projects/my_tools.md", paths, "a note whose name contains _tools is not a _tools folder")

    def test_directory_named_md_does_not_abort_index(self):
        (self.vault / "Projects" / "NotAFile.md").mkdir()
        self.engine("vv_dirmd").index()
        paths = {p for (p,) in sqlite3.connect(self.db).execute("SELECT path FROM chunks")}
        self.assertIn("Projects/ports.md", paths)
        self.assertNotIn("Projects/NotAFile.md", paths)

    def test_unreadable_file_does_not_abort_index(self):
        bad = self.vault / "Projects" / "bad.md"
        bad.write_text("# Bad\n\nthis note cannot be read\n")
        real_read_text = pathlib.Path.read_text

        def fake_read_text(p, *a, **kw):
            if p == bad:
                raise OSError("simulated unreadable note")
            return real_read_text(p, *a, **kw)

        pathlib.Path.read_text = fake_read_text
        try:
            self.engine("vv_badread").index()
        finally:
            pathlib.Path.read_text = real_read_text
        paths = {p for (p,) in sqlite3.connect(self.db).execute("SELECT path FROM chunks")}
        self.assertIn("Projects/ports.md", paths)
        self.assertNotIn("Projects/bad.md", paths)


class EmptyIndexReplies(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.db = self.tmp / "index.db"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _request_empty(self, name, conf):
        v = load(name, VV_HOME=str(self.tmp / "vault"), VV_DB=str(self.db), VV_CONF=conf)
        c = v.con(); c.close()  # schema, zero chunks
        old_mode = os.environ.get("VV_MODE")
        os.environ["VV_MODE"] = "fts"
        try:
            return v.request({"op": "search", "q": "anything"})
        finally:
            if old_mode is None: os.environ.pop("VV_MODE", None)
            else: os.environ["VV_MODE"] = old_mode

    def test_empty_index_search_reply_is_no_results(self):
        reply = self._request_empty("vv_empty_on", "1")
        self.assertTrue(reply, "an empty index must not produce an empty wire reply")
        self.assertEqual(reply.strip(), "No results.")

    def test_empty_index_search_reply_with_confidence_off(self):
        reply = self._request_empty("vv_empty_off", "0")
        self.assertTrue(reply, "an empty index must not produce an empty wire reply")
        self.assertEqual(reply.strip(), "No results.")


class CliErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.db = self.tmp / "index.db"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_unknown_collection_exits_cleanly_without_traceback(self):
        e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        e.update(VV_HOME=str(self.tmp / "vault"), VV_DB=str(self.db),
                 VV_COLLECTIONS=f"main={self.db}", VV_SOCK=str(self.tmp / "unused.sock"))
        for args in (["stats", "-c", "nope"], ["health", "-c", "nope"], ["search", "q", "-c", "nope"]):
            r = subprocess.run([PY, str(ENGINE), *args], env=e, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0, (args, r.stdout, r.stderr))
            self.assertIn("unknown collection", r.stderr, (args, r.stdout, r.stderr))
            self.assertNotIn("Traceback", r.stderr + r.stdout, (args, r.stdout, r.stderr))

    def test_search_cli_prints_no_results_for_empty_or_empty_reply(self):
        v = load("vv_cli_seed", VV_HOME=str(self.tmp / "vault"), VV_DB=str(self.db), VV_MODE="fts")
        c = v.con(); c.close()
        for i, reply in enumerate((b"", b"No results.\n")):
            sock = self.tmp / f"cli{i}.sock"
            srv = socket.socket(socket.AF_UNIX); srv.bind(str(sock)); srv.listen(1)

            def serve_once(srv=srv, reply=reply):
                try:
                    cn, _ = srv.accept()
                    try:
                        cn.recv(65536)
                        cn.sendall(reply)
                    finally:
                        cn.close()
                finally:
                    srv.close()

            t = threading.Thread(target=serve_once, daemon=True); t.start()
            e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
            e.update(VV_HOME=str(self.tmp / "vault"), VV_DB=str(self.db), VV_MODE="fts",
                     VV_SOCK=str(sock))
            try:
                r = subprocess.run([PY, str(ENGINE), "search", "zzzz"], env=e,
                                   capture_output=True, text=True, timeout=60)
            finally:
                t.join(10)
            self.assertEqual(r.returncode, 0, (r.stdout, r.stderr))
            self.assertEqual(r.stdout.strip(), "No results.", (reply, r.stdout, r.stderr))


def wait_daemon(sock, proc, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            s = socket.socket(socket.AF_UNIX); s.settimeout(3); s.connect(str(sock))
            s.sendall(b'{"op":"ping"}\n'); ok = s.recv(64) == b"OK"; s.close()
            if ok: return True
        except OSError:
            pass
        time.sleep(0.2)
    return False


def ask(sock, payload, timeout=60):
    s = socket.socket(socket.AF_UNIX); s.settimeout(timeout); s.connect(str(sock))
    try:
        s.sendall(json.dumps(payload).encode() + b"\n")
        return s.recv(1 << 20).decode()
    finally:
        s.close()


class Daemon(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.vault = make_vault(self.tmp)
        self.db = self.tmp / "index.db"
        self.sock = self.tmp / "d.sock"
        self.procs = []
        load("vv_seed", VV_HOME=str(self.vault), VV_DB=str(self.db)).index()

    def tearDown(self):
        for p in self.procs:  # every daemon a test starts gets killed
            p.terminate()
        for p in self.procs:
            try: p.wait(15)
            except subprocess.TimeoutExpired: p.kill(); p.wait()

    def start(self, sock=None, **env):
        sock = sock or self.sock
        e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        e.update(VV_HOME=str(self.vault), VV_DB=str(self.db), VV_SOCK=str(sock))
        e.update(env)
        p = subprocess.Popen([PY, str(ENGINE), "serve"], env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        self.procs.append(p)
        self.assertTrue(wait_daemon(sock, p), f"daemon did not answer on {sock}")
        return p

    def run_serve(self, **env):
        e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        e.update(VV_HOME=str(self.vault), VV_DB=str(self.db), VV_SOCK=str(self.sock))
        e.update(env)
        return subprocess.run([PY, str(ENGINE), "serve"], env=e, capture_output=True, text=True, timeout=120)

    def test_single_instance_on_one_socket(self):
        p = self.start()
        self.assertEqual(stat.S_IMODE(os.stat(self.sock).st_mode), 0o600, "socket must be 0600 by default")
        self.assertEqual(ask(self.sock, {"op": "ping"}), "OK")
        second = self.run_serve()
        self.assertNotEqual(second.returncode, 0, "a second daemon must refuse, not steal the socket")
        self.assertIn(str(self.sock), second.stdout + second.stderr)
        self.assertIsNone(p.poll(), "the first daemon must still be running and serving")
        self.assertEqual(ask(self.sock, {"op": "ping"}), "OK")
        self.procs.remove(p)  # stop it here: a clean stop must not leave a socket behind
        p.terminate(); p.wait(20)
        self.assertFalse(self.sock.exists(), "SIGTERM removes the socket a client would connect to")

    def test_stale_socket_is_replaced(self):
        s = socket.socket(socket.AF_UNIX); s.bind(str(self.sock)); s.close()  # crash leftovers
        self.assertTrue(self.sock.exists())
        self.start()
        self.assertEqual(ask(self.sock, {"op": "ping"}), "OK")

    def test_socket_mode_is_configurable(self):
        sock = self.tmp / "g.sock"
        self.start(sock=sock, VV_SOCK_MODE="660")
        self.assertEqual(stat.S_IMODE(os.stat(sock).st_mode), 0o660)
        bad = self.run_serve(VV_SOCK_MODE="777")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("not allowed", bad.stdout + bad.stderr)

    def test_parallel_clients_do_not_queue_behind_each_other(self):
        self.start(VV_WORKERS="4")
        out, errs = [], []

        def one():
            try: out.append(ask(self.sock, {"q": "api port", "k": 3}))
            except Exception as e: errs.append(e)

        ts = [threading.Thread(target=one) for _ in range(8)]
        t0 = time.time()
        for t in ts: t.start()
        for t in ts: t.join(120)
        self.assertFalse(errs, errs)
        self.assertEqual(len(out), 8)
        for r in out:
            self.assertTrue(r.startswith("### ") or "### " in r, r[:200])
            self.assertFalse(r.startswith("ERR"), r[:200])
        self.assertLess(time.time() - t0, 120)

    def test_queue_wait_is_visible_in_the_reply(self):
        self.start(VV_QUEUE_NOTICE_MS="0", VV_WORKERS="1")
        reply = ask(self.sock, {"q": "api port", "k": 2})
        self.assertIn("queued", reply)
        self.assertIn("### ", reply)

    def test_sigterm_to_non_main_thread_stops_daemon(self):
        e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        e.update(VV_MODE="fts", VV_HOME=str(self.vault), VV_DB=str(self.db), VV_SOCK=str(self.sock))
        child = f"""
import os, signal, socket, sys, threading, time
sys.path.insert(0, {str(ROOT / "neurovault")!r})
import vaultvec
sock = os.environ["VV_SOCK"]
ready = threading.Event()
stop = threading.Event()
ident = []
def helper():
    ident.append(threading.get_ident())
    ready.set()
    stop.wait()
threading.Thread(target=helper, daemon=True).start()
ready.wait(5)
def killer():
    end = time.time() + 5
    while time.time() < end:
        try:
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(0.2)
            s.connect(sock)
            s.close()
            break
        except OSError:
            time.sleep(0.05)
    time.sleep(0.5)
    signal.pthread_kill(ident[0], signal.SIGTERM)
threading.Thread(target=killer, daemon=True).start()
vaultvec._serve()
"""
        t0 = time.time()
        try:
            r = subprocess.run([PY, "-c", child], env=e, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired as exc:
            self.fail(f"daemon hung after SIGTERM to helper thread: {exc.stdout!r} {exc.stderr!r}")
        elapsed = time.time() - t0
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertLess(elapsed, 5, f"daemon took {elapsed:.1f}s to stop after SIGTERM")
        self.assertFalse(self.sock.exists(), "clean SIGTERM stop must remove the socket")

    def test_health_over_the_socket(self):
        self.start()
        h = json.loads(ask(self.sock, {"op": "health"}))
        self.assertEqual(h["files"], 3)  # Projects/ports.md, Projects/notes.md, Secret/diary.md
        self.assertGreater(h["chunks"], 0)

    def test_missing_collection_does_not_kill_the_daemon(self):
        self.start(VV_COLLECTIONS=f"main={self.db},missing={self.tmp / 'nope.db'}")
        self.assertEqual(ask(self.sock, {"op": "ping"}), "OK")
        r = ask(self.sock, {"q": "api port", "k": 1, "coll": "missing"})
        self.assertTrue(r.startswith("ERR "), r)


if __name__ == "__main__":
    unittest.main()
