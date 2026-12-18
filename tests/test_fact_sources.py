"""Pluggable fact sources for tools/sync_facts.py: Hindsight + Honcho adapters, per-source
factmap bookkeeping, source-scoped sweeps/guards, and --drop."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENV_KEYS = ("NV_FACT_SOURCE", "HONCHO_URL", "HONCHO_WORKSPACE", "HONCHO_API_KEY",
            "HONCHO_MIN_CHARS", "HONCHO_INCLUDE_PEERS", "HONCHO_EXCLUDE_PEERS",
            "VV_FACT_DB", "VV_FACT_STATE", "VV_DB", "VV_HOME", "VV_MODEL", "VV_DIM",
            "VV_FORCE", "VV_FACT_BATCH", "HS_API_URL", "HS_BANK")


def load_with_env(path, name, **env):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return mod


class FakeEmbed:
    def __init__(self, dim):
        self.dim = dim

    def embed(self, texts):
        return ([0.0] * self.dim for _ in texts)


class FakeHoncho:
    """Tiny local Honcho API: two pages of conclusions and per-session peers."""

    def __init__(self, workspace="ws", pages=None, sessions=None):
        self.workspace = workspace
        self.pages = pages or []
        self.sessions = sessions or {}
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, obj):
                payload = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _dispatch(self, method):
                parsed = urllib.parse.urlparse(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode() if n else ""
                outer.requests.append({
                    "method": method,
                    "path": parsed.path,
                    "query": urllib.parse.parse_qs(parsed.query),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })
                m = urllib.parse.unquote
                parts = parsed.path.strip("/").split("/")
                # /v3/workspaces/<ws>/conclusions/list
                if (len(parts) == 5 and parts[:2] == ["v3", "workspaces"]
                        and m(parts[2]) == outer.workspace and parts[3:] == ["conclusions", "list"]):
                    q = urllib.parse.parse_qs(parsed.query)
                    page = int(q.get("page", ["1"])[0])
                    pages = outer.pages
                    items = pages[page - 1] if 1 <= page <= len(pages) else []
                    return self._reply(200, {
                        "items": items,
                        "total": sum(len(p) for p in pages),
                        "page": page,
                        "size": int(q.get("size", ["100"])[0]),
                        "pages": len(pages),
                    })
                # /v3/workspaces/<ws>/sessions/<sid>/peers
                if (len(parts) == 6 and parts[:2] == ["v3", "workspaces"]
                        and m(parts[2]) == outer.workspace and parts[3] == "sessions"
                        and parts[5] == "peers"):
                    sid = m(parts[4])
                    return self._reply(200, {
                        "items": [{"id": p} for p in outer.sessions.get(sid, [])],
                    })
                return self._reply(404, {"detail": "not found"})

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                self._dispatch("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01},
                                       daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def conclusion(level, content, session_id, source_ids, created_at, observer_id="kevin"):
    return {
        "id": f"c-{session_id}-{created_at}",
        "content": content,
        "observer_id": observer_id,
        "observed_id": "user",
        "session_id": session_id,
        "level": level,
        "source_ids": list(source_ids),
        "source_message_ids": [],
        "created_at": created_at,
    }


ALICE = "Alice prefers oat milk in her coffee every morning."
BOB = "Bob enjoys hiking in the mountains on sunny weekends."
ALICE_SAYS = "Alice avoids dairy products whenever possible at meals."


class FactSources(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.saved_env = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        self.servers = []
        self.counter = 0

    def tearDown(self):
        for s in self.servers:
            s.close()
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.d, ignore_errors=True)

    def server(self, pages=None, sessions=None):
        if pages is None:
            pages = [
                [
                    conclusion("explicit", ALICE, "s1", ["m1"], "2026-12-10T10:00:00Z", "kevin"),
                    conclusion("explicit", ALICE.replace("oat milk", "oat  milk"), "s1", ["m2"],
                               "2026-12-08T09:00:00Z", "hermes"),
                    conclusion("explicit", "Too short.", "s1", ["m5"], "2026-12-10T11:00:00Z"),
                ],
                [
                    conclusion("deductive", BOB, "s2", ["m3"], "2026-12-11T12:00:00Z"),
                    conclusion("inductive", ALICE_SAYS, "s1", ["m4"], "2026-12-12T13:00:00Z", "hermes"),
                ],
            ]
        if sessions is None:
            sessions = {"s1": ["kevin", "hermes"], "s2": ["kevin", "other"]}
        s = FakeHoncho(pages=pages, sessions=sessions)
        self.servers.append(s)
        return s

    def sync_mod(self, db):
        self.counter += 1
        home = os.path.join(self.d, "vault")
        os.makedirs(home, exist_ok=True)
        eng = load_with_env("neurovault/vaultvec.py", f"nvs_test_eng_{self.counter}",
                            VV_HOME=home, VV_DB=db, VV_MODEL="BAAI/bge-small-en-v1.5", VV_DIM="384")
        sf = load_with_env("tools/sync_facts.py", f"nvs_test_src_{self.counter}")
        sf.v = eng
        sf.DB = db
        sf.STATE = db + ".sync.json"
        sf.v.embedder = lambda **kw: FakeEmbed(eng.DIM)
        return sf, eng

    def env(self, **kv):
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

    def run_main(self, sf, argv=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sf.main([] if argv is None else argv)
        return out.getvalue()

    def state(self, sf):
        with open(sf.STATE) as fh:
            return json.load(fh)

    def test_hindsight_adapter_fields_and_legacy_layout(self):
        db = os.path.join(self.d, "hs.db")
        sf, eng = self.sync_mod(db)
        sf.dump_facts = lambda: [
            {"id": "h1", "fact_type": "world", "text": "Cats purr softly.",
             "date": "2026-12-09T08:00:00Z", "document_id": "doc-1",
             "metadata": {"session_id": "sess-ignored"}, "source_memory_ids": ["m1", "m2"]},
            {"id": "h2", "fact_type": "observation", "text": "Dogs bark loudly.",
             "mentioned_at": "2026-12-10", "metadata": {"session_id": "sess-2"},
             "source_memory_ids": ["m3"]},
        ]
        stats = {}
        facts = sf.adapter_hindsight(stats)
        self.assertEqual([f["fid"] for f in facts], ["h1", "h2"])
        self.assertEqual(facts[0]["ftype"], "world")
        self.assertEqual(facts[0]["text"], "Cats purr softly.")
        self.assertEqual(facts[0]["doc"], "doc-1")
        self.assertEqual(facts[0]["sources"], ["m1", "m2"])
        self.assertEqual(facts[1]["doc"], "sess-2")
        self.assertEqual(facts[1]["sources"], ["m3"])

        self.run_main(sf)
        c = sqlite3.connect(db)
        rows = c.execute("SELECT path, text FROM chunks WHERE path GLOB 'HINDSIGHT/facts*' ORDER BY id").fetchall()
        self.assertEqual(rows, [
            ("HINDSIGHT/facts/world/2026-12-09", "[world] Cats purr softly."),
            ("HINDSIGHT/facts/observation/2026-12-10", "[observation] Dogs bark loudly."),
        ])
        row = c.execute("SELECT src, doc, sources FROM factmap WHERE fid='h1'").fetchone()
        c.close()
        self.assertEqual(row[0], "hindsight")
        self.assertEqual(row[1], "doc-1")
        self.assertEqual(json.loads(row[2]), ["m1", "m2"])
        st = self.state(sf)
        self.assertEqual(st["source"], "hindsight")
        self.assertEqual(st["inserted"], 2)

    def test_honcho_dedup_path_text_fid_min_chars_and_env_source(self):
        srv = self.server()
        db = os.path.join(self.d, "honcho.db")
        sf, eng = self.sync_mod(db)
        self.env(NV_FACT_SOURCE="honcho", HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws",
                 HONCHO_MIN_CHARS="30")
        out = self.run_main(sf)
        self.assertIn('"inserted": 3', out)

        # Two pages were fetched with POST {}, size=100, and no Authorization without a key.
        posts = [r for r in srv.requests if r["path"].endswith("/conclusions/list")]
        self.assertEqual([r["query"]["page"][0] for r in posts], ["1", "2"])
        for r in posts:
            self.assertEqual(r["method"], "POST")
            self.assertEqual(r["query"]["size"], ["100"])
            self.assertEqual(json.loads(r["body"]), {})
            self.assertNotIn("authorization", r["headers"])
        self.assertFalse([r for r in srv.requests if r["path"].endswith("/peers")])

        st = self.state(sf)
        self.assertEqual(st["source"], "honcho")
        self.assertEqual(st["skipped_short"], 1)
        self.assertEqual(st["inserted"], 3)

        c = sqlite3.connect(db)
        chunks = c.execute("SELECT path, text FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchall()
        self.assertEqual(len(chunks), 3)
        by_text = {text: path for path, text in chunks}
        self.assertEqual(by_text[f"[explicit] {ALICE}"], "FACTS/honcho/explicit/2026-12-08")
        self.assertEqual(by_text[f"[deductive] {BOB}"], "FACTS/honcho/deductive/2026-12-11")
        self.assertEqual(by_text[f"[inductive] {ALICE_SAYS}"], "FACTS/honcho/inductive/2026-12-12")
        self.assertFalse([t for _, t in chunks if "Too short" in t])

        expected_fid = "honcho:" + hashlib.sha1(("s1\n" + ALICE).encode()).hexdigest()[:16]
        row = c.execute("SELECT chunk_id, src, doc, sources FROM factmap WHERE fid=?",
                        (expected_fid,)).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row[1], "honcho")
        self.assertEqual(row[2], "s1")
        self.assertEqual(json.loads(row[3]), ["m1", "m2"])
        bob_fid = "honcho:" + hashlib.sha1(("s2\n" + BOB).encode()).hexdigest()[:16]
        bob = c.execute("SELECT doc, sources FROM factmap WHERE fid=?", (bob_fid,)).fetchone()
        c.close()
        self.assertEqual(bob[0], "s2")
        self.assertEqual(json.loads(bob[1]), ["m3"])

    def test_honcho_peer_include_exclude_routing_and_auth_header(self):
        srv = self.server()
        db = os.path.join(self.d, "peers.db")
        sf, eng = self.sync_mod(db)
        self.env(HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws", HONCHO_API_KEY="sekret",
                 HONCHO_INCLUDE_PEERS="hermes", HONCHO_EXCLUDE_PEERS="other")
        self.run_main(sf, ["--source", "honcho"])

        peer_gets = [r for r in srv.requests if r["path"].endswith("/peers")]
        self.assertEqual(sorted(urllib.parse.unquote(r["path"]).split("/")[-2] for r in peer_gets),
                         ["s1", "s2"])  # one fetch per session, despite duplicates
        self.assertTrue(all(r["method"] == "GET" for r in peer_gets))
        self.assertTrue(all(r["headers"].get("authorization") == "Bearer sekret" for r in srv.requests))

        c = sqlite3.connect(db)
        texts = [r[0] for r in c.execute("SELECT text FROM chunks WHERE path GLOB 'FACTS/honcho/*'")]
        docs = [r[0] for r in c.execute("SELECT doc FROM factmap WHERE src='honcho'")]
        c.close()
        self.assertIn(f"[explicit] {ALICE}", texts)
        self.assertIn(f"[inductive] {ALICE_SAYS}", texts)
        self.assertFalse(any(BOB in t for t in texts))
        self.assertNotIn("s2", docs)
        self.assertEqual(set(docs), {"s1"})

    def test_honcho_idempotent_and_upstream_delete_removes_only_its_chunk(self):
        srv = self.server()
        db = os.path.join(self.d, "idem.db")
        sf, eng = self.sync_mod(db)
        self.env(NV_FACT_SOURCE="honcho", HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws")
        self.run_main(sf)
        c = sqlite3.connect(db)
        before = dict(c.execute("SELECT id, text FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchall())
        c.close()
        self.assertEqual(len(before), 3)

        self.run_main(sf)  # idempotent second run
        st = self.state(sf)
        self.assertEqual(st["inserted"], 0)
        self.assertEqual(st["updated"], 0)
        self.assertEqual(st["deleted"], 0)
        c = sqlite3.connect(db)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchone()[0], 3)
        c.close()

        # Remove Bob's conclusion upstream; only its chunk/factmap row should disappear.
        srv.pages = [[
            conclusion("explicit", ALICE, "s1", ["m1"], "2026-12-10T10:00:00Z"),
            conclusion("explicit", ALICE.replace("oat milk", "oat  milk"), "s1", ["m2"],
                       "2026-12-08T09:00:00Z", "hermes"),
            conclusion("explicit", "Too short.", "s1", ["m5"], "2026-12-10T11:00:00Z"),
        ], [
            conclusion("inductive", ALICE_SAYS, "s1", ["m4"], "2026-12-12T13:00:00Z", "hermes"),
        ]]
        self.run_main(sf)
        st = self.state(sf)
        self.assertEqual(st["deleted"], 1)
        c = sqlite3.connect(db)
        after = dict(c.execute("SELECT id, text FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchall())
        self.assertEqual(set(before) - set(after), {rid for rid, t in before.items() if BOB in t})
        self.assertEqual(len(after), 2)
        self.assertEqual(c.execute("SELECT count(*) FROM factmap WHERE src='honcho'").fetchone()[0], 2)
        self.assertEqual(c.execute("SELECT count(*) FROM fts").fetchone()[0],
                         c.execute("SELECT count(*) FROM chunks").fetchone()[0])
        c.close()
        c = eng.con(db)
        self.assertEqual(c.execute("SELECT count(*) FROM vec").fetchone()[0],
                         c.execute("SELECT count(*) FROM chunks").fetchone()[0])
        c.close()

    def test_honcho_sync_migrates_legacy_factmap_and_preserves_hindsight(self):
        srv = self.server()
        db = os.path.join(self.d, "migrate.db")
        sf, eng = self.sync_mod(db)
        c = eng.con(db)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        hs_text = "[world] legacy fact that predates src columns"
        rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        ("HINDSIGHT/facts/world/2026-01-01", 0, hs_text)).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, hs_text))
        c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, eng.vec_blob([0.0] * eng.DIM)))
        c.execute("INSERT INTO factmap VALUES('old', ?, ?)",
                  (rid, hashlib.sha1(hs_text.encode()).hexdigest()[:16]))
        orphan = "HINDSIGHT/facts/observation/2026-01-02"
        oid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        (orphan, 1, "[observation] untouched orphan")).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (oid, "[observation] untouched orphan"))
        c.commit()
        c.close()

        self.env(HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws")
        self.run_main(sf, ["--source", "honcho"])

        c = sqlite3.connect(db)
        cols = {r[1] for r in c.execute("PRAGMA table_info(factmap)")}
        self.assertTrue({"src", "doc", "sources"} <= cols)
        old = c.execute("SELECT chunk_id, src FROM factmap WHERE fid='old'").fetchone()
        self.assertEqual(old, (rid, "hindsight"))
        hs = c.execute("SELECT path, text FROM chunks WHERE id=?", (rid,)).fetchone()
        self.assertEqual(hs, ("HINDSIGHT/facts/world/2026-01-01", hs_text))
        self.assertIsNotNone(c.execute("SELECT 1 FROM chunks WHERE id=?", (oid,)).fetchone())
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE id=?", (rid,)).fetchone()[0], 1)
        self.assertEqual(c.execute("SELECT count(*) FROM factmap WHERE src='honcho'").fetchone()[0], 3)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path GLOB 'HINDSIGHT/facts*'").fetchone()[0], 2)
        c.close()

    def test_per_source_50_percent_guard(self):
        srv = self.server()
        db = os.path.join(self.d, "guard.db")
        sf, eng = self.sync_mod(db)
        self.env(NV_FACT_SOURCE="honcho", HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws")
        self.run_main(sf)
        self.assertEqual(self.state(sf)["inserted"], 3)
        c = sqlite3.connect(db)
        before_ids = {r[0] for r in c.execute("SELECT id FROM chunks WHERE path GLOB 'FACTS/honcho/*'")}
        c.close()

        # 1 fact is below 50% of 3 mirrored honcho facts -> refuse, leave DB untouched.
        srv.pages = [[
            conclusion("explicit", ALICE, "s1", ["m1"], "2026-12-10T10:00:00Z"),
        ]]
        with self.assertRaises(SystemExit) as cm:
            self.run_main(sf)
        self.assertIn("refusing to sync", str(cm.exception))
        c = sqlite3.connect(db)
        self.assertEqual({r[0] for r in c.execute("SELECT id FROM chunks WHERE path GLOB 'FACTS/honcho/*'")},
                         before_ids)
        c.close()

        # Hindsight rows do not count toward the honcho guard (and vice versa).
        db2 = os.path.join(self.d, "guard2.db")
        sf2, eng2 = self.sync_mod(db2)
        self.env(NV_FACT_SOURCE="hindsight")
        sf2.dump_facts = lambda: [
            {"id": f"hf{i}", "fact_type": "world", "text": f"Hindsight fact number {i}",
             "date": "2026-12-01"} for i in range(4)
        ]
        self.run_main(sf2)
        self.assertEqual(self.state(sf2)["inserted"], 4)
        self.env(NV_FACT_SOURCE="honcho")
        self.run_main(sf2)
        st = self.state(sf2)
        self.assertEqual(st["source"], "honcho")
        self.assertEqual(st["inserted"], 1)
        c = sqlite3.connect(db2)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path GLOB 'HINDSIGHT/facts*'").fetchone()[0], 4)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchone()[0], 1)
        c.close()

    def test_drop_honcho_leaves_hindsight_intact_and_skips_api(self):
        srv = self.server()
        db = os.path.join(self.d, "drop.db")
        sf, eng = self.sync_mod(db)
        c = eng.con(db)
        c.execute("CREATE TABLE factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
        hs_text = "[world] hindsight stays"
        rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        ("HINDSIGHT/facts/world/2026-01-01", 0, hs_text)).lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, hs_text))
        c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, eng.vec_blob([0.0] * eng.DIM)))
        c.execute("INSERT INTO factmap VALUES('old', ?, ?)",
                  (rid, hashlib.sha1(hs_text.encode()).hexdigest()[:16]))
        c.commit()
        c.close()
        self.env(HONCHO_URL=srv.url, HONCHO_WORKSPACE="ws")
        self.run_main(sf, ["--source", "honcho"])
        seen = len(srv.requests)

        out = self.run_main(sf, ["--drop", "honcho"])
        self.assertEqual(out.strip().splitlines()[-1], "3")
        self.assertEqual(len(srv.requests), seen)  # drop never contacts an API
        c = sqlite3.connect(db)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE path GLOB 'FACTS/honcho/*'").fetchone()[0], 0)
        self.assertEqual(c.execute("SELECT count(*) FROM factmap WHERE src='honcho'").fetchone()[0], 0)
        self.assertEqual(c.execute("SELECT count(*) FROM chunks WHERE id=?", (rid,)).fetchone()[0], 1)
        self.assertEqual(c.execute("SELECT src FROM factmap WHERE fid='old'").fetchone()[0], "hindsight")
        c.close()

    def test_missing_honcho_workspace_exits_nonzero_without_opening_db(self):
        db = os.path.join(self.d, "never", "index.db")
        env = dict(os.environ)
        env.pop("HONCHO_WORKSPACE", None)
        env.pop("NV_FACT_SOURCE", None)
        env["VV_FACT_DB"] = db
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "sync_facts.py"), "--source", "honcho"],
            env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("HONCHO_WORKSPACE", res.stderr + res.stdout)
        self.assertFalse(os.path.exists(db))

    def test_honcho_request_failure_exits_nonzero_without_opening_db(self):
        db = os.path.join(self.d, "never2", "index.db")
        sf, eng = self.sync_mod(db)
        self.env(HONCHO_URL="http://127.0.0.1:1", HONCHO_WORKSPACE="ws")
        with self.assertRaises(SystemExit) as cm:
            self.run_main(sf, ["--source", "honcho"])
        self.assertIn("Honcho", str(cm.exception))
        self.assertFalse(os.path.exists(db))


if __name__ == "__main__":
    unittest.main()
