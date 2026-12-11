#!/usr/bin/env python3
"""Hybrid vault search: FTS5 (BM25) + sqlite-vec (bge-small), fused with RRF. Local, no LLM, no server.
Usage: vaultvec.py index | search "query" [-k 8] | stats
Run with a python that has fastembed + sqlite-vec: python vaultvec.py ...
"""
import sys, os, re, time, sqlite3, struct, argparse, pathlib, hashlib, datetime

HOME = pathlib.Path(os.environ.get("VV_HOME", "~/Neurovault")).expanduser()  # default vault, created on first index
# VV_VAULTS="=/path/notes,agent/=/path/agent": path-prefix=root pairs (several vaults, one index). VV_VAULT = one vault.
_MULTI = os.environ.get("VV_VAULTS")
_ONE = os.environ.get("VV_VAULT")
if _MULTI: VAULTS = {k: pathlib.Path(v).expanduser() for k, v in (x.split("=", 1) for x in _MULTI.split(",") if "=" in x)}
elif _ONE: VAULTS = {"": pathlib.Path(_ONE).expanduser()}
else: VAULTS = {"": HOME}
DB = os.environ.get("VV_DB", str(HOME / ".neurovault" / "index.db"))  # local disk, never a synced/network folder
MODEL = os.environ.get("VV_MODEL", "BAAI/bge-small-en-v1.5")  # A/B: VV_MODEL=hindsight-ai/hs-embed-1 + VV_DB=<scratch db>


def embedder(**kw):
    from fastembed import TextEmbedding
    if MODEL == "hindsight-ai/hs-embed-1" and MODEL not in [m["model"] for m in TextEmbedding.list_supported_models()]:
        from fastembed.common.model_description import PoolingType, ModelSource
        TextEmbedding.add_custom_model(model=MODEL, pooling=PoolingType.MEAN, normalization=True,
                                       sources=ModelSource(hf=MODEL), dim=384, model_file="onnx/model.onnx")
    return TextEmbedding(MODEL, **kw)
DIM = int(os.environ.get("VV_DIM", "384"))
CHUNK, OVERLAP = int(os.environ.get("VV_CHUNK", "1000")), int(os.environ.get("VV_OVERLAP", "200"))
_EMB = None
WEIGHT_HS = float(os.environ.get("VV_WEIGHT_HS", "0.6"))  # 0 = leave the Hindsight export out
WEIGHT_SESS = float(os.environ.get("VV_WEIGHT_SESS", "0.85"))
WEIGHT_FACTS = float(os.environ.get("VV_WEIGHT_FACTS", "1.0"))  # Hindsight mirror chunks (path HINDSIGHT/facts)
RRF_K = float(os.environ.get("VV_RRF_K", "8"))
HALF_LIFE = float(os.environ.get("VV_HALF_LIFE", "0"))
RERANK_MODEL = os.environ.get("VV_RERANKER", "")  # e.g. jinaai/jina-reranker-v1-turbo-en
RERANK_N = int(os.environ.get("VV_RERANK_N", "10"))
_RERANKER = None
FLOOR = float(os.environ.get("VV_FLOOR", "0.5"))
SKIP = ("Credentials/", ".obsidian/", ".neurovault/", ".git/", ".trash/", "/_tools/")
HS, SESS = ("agent/Memories/hindsight/", "agent/Sessions/") if "agent/" in VAULTS else ("Memories/hindsight/", "Sessions/")


def abspath(rel):
    for pre, root in sorted(VAULTS.items(), key=lambda kv: -len(kv[0])):
        if rel.startswith(pre): return root / rel[len(pre):]


_CONS = {}


def coll_db(name):
    """collection name -> db path (VV_COLLECTIONS='main=...,other=...'; fallback: main DB)"""
    m = dict(x.split("=", 1) for x in os.environ.get("VV_COLLECTIONS", "").split(",") if "=" in x)
    return m.get(name, DB)


def con(path=None):
    import sqlite_vec
    pathlib.Path(path or DB).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path or DB, timeout=30)  # many agents may search at once: wait for a lock, don't fail
    c.enable_load_extension(True); sqlite_vec.load(c); c.enable_load_extension(False)
    if c.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        c.execute("PRAGMA journal_mode=WAL")  # readers never block the writer, writer never blocks readers
    c.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, sig TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
    c.execute("CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path)")
    c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61')")
    c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec USING vec0(embedding float[{DIM}])")
    return c


def drop_observations(text):
    """Hindsight 'observation' facts are LLM re-summaries of other facts: skip them."""
    out, skip = [], False
    for l in text.split("\n"):
        if l.startswith("## "): skip = (l.strip() == "## observation")
        if not skip: out.append(l)
    return "\n".join(out)


def chunk(text):
    # bullet-per-line files (Hindsight export): pack whole lines so facts are never cut
    lines = text.split("\n"); out = []; cur = ""
    if sum(1 for l in lines if l.startswith("- ")) > 20:
        for l in lines:
            if len(cur) + len(l) > CHUNK and cur:
                out.append(cur); cur = ""
            cur += l + "\n"
        if cur.strip(): out.append(cur)
        return out
    i = 0
    while i < len(text):
        out.append(text[i:i + CHUNK])
        if i + CHUNK >= len(text): break
        i += CHUNK - OVERLAP
    return out


CRUMB = os.environ.get("VV_CRUMB", "0") == "1"


def chunk_md(text, title):
    """Split on markdown headings, pack sections up to CHUNK chars, and prefix every piece with
    'Title › H1 › H2' so a fact deep in a page still carries what it is about."""
    body = text
    if body.startswith("---"):
        end = body.find("\n---", 3)
        if end > 0: body = body[end + 4:]
    path, secs, cur = [], [], []
    def flush():
        if "".join(cur).strip(): secs.append((" › ".join([title] + path), "\n".join(cur)))
        cur.clear()
    for l in body.split("\n"):
        m = re.match(r"(#{1,4})\s+(.*)", l)
        if m:
            flush(); lvl = len(m.group(1)); path[:] = path[:lvl - 1] + [m.group(2).strip()]
        else: cur.append(l)
    flush()
    out = []
    for crumb, sec in secs:
        sec = sec.strip()
        room = max(CHUNK - len(crumb) - 2, 200); i = 0
        while i < len(sec):
            out.append(f"{crumb}\n{sec[i:i + room]}")
            if i + room >= len(sec): break
            i += room - OVERLAP
    return out


ROWS = os.environ.get("VV_ROWS", "1") == "1"  # +1/64 (57->58), kept


def table_rows(text, title):
    """One extra chunk per markdown table row on curated pages, labelled with page, heading and
    column names, so 'Home Assistant port' hits its own row instead of a port soup."""
    out, head, cols = [], "", None
    for l in text.split("\n"):
        if l.startswith("#"): head = l.lstrip("# ").strip(); cols = None; continue
        if not l.lstrip().startswith("|"): cols = None; continue
        cells = [x.strip() for x in l.strip().strip("|").split("|")]
        if all(set(x) <= set("-: ") for x in cells): continue
        if cols is None: cols = cells; continue
        pairs = "; ".join(f"{k}: {v}" if k else v for k, v in zip(cols, cells) if v)
        out.append(f"{title} › {head}\n{pairs}")
    return out


def vec_blob(v):
    return struct.pack(f"{DIM}f", *v)


def index():
    import fcntl
    pathlib.Path(DB).parent.mkdir(parents=True, exist_ok=True)
    lock = open(DB + ".lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one writer at a time; a second run just skips
    except BlockingIOError: print("index already running, skipped", flush=True); return
    from fastembed import TextEmbedding
    c = con(); emb = None
    disk = {}
    for pre, root in VAULTS.items():
        for p in root.rglob("*.md"):
            rel = pre + str(p.relative_to(root))
            if any(s in rel for s in SKIP): continue
            st = p.stat(); disk[rel] = f"{st.st_mtime_ns}:{st.st_size}" + (":v2" if rel.startswith(HS) else ":r1" if ROWS and not rel.startswith(SESS) else "")
    known = dict(c.execute("SELECT path,sig FROM files"))
    gone = set(known) - set(disk)
    # Safety: a wrong VV_VAULTS/VV_HOME would silently wipe the whole index. Refuse a mass delete.
    if len(gone) > 20 and len(gone) > 0.2 * max(1, len(known)) and os.environ.get("VV_FORCE") != "1":
        raise SystemExit(f"refusing to drop {len(gone)}/{len(known)} indexed files: vault looks empty or wrong "
                         f"({dict(list({k: str(v) for k, v in VAULTS.items()}.items())[:3])}). "
                         f"Indexed paths still on disk? Set VV_FORCE=1 to override.")
    for rel in gone:
        drop(c, rel); c.execute("DELETE FROM files WHERE path=?", (rel,))
    todo = [r for r in disk if known.get(r) != disk[r]]
    print(f"{len(todo)} files to (re)index, {len(disk)-len(todo)} unchanged", flush=True)
    t0 = time.time(); done = 0
    for rel in sorted(todo):
        text = abspath(rel).read_text(encoding="utf-8", errors="replace")
        if rel.startswith(HS): text = drop_observations(text)
        if CRUMB and not rel.startswith(HS) and sum(1 for l in text.split("\n") if l.startswith("- ")) <= 20:
            parts = [p for p in chunk_md(text, pathlib.Path(rel).stem) if p.strip()]
        else:
            parts = [p for p in chunk(text) if p.strip()]
        if ROWS and not rel.startswith((HS, SESS)):
            parts += table_rows(text, pathlib.Path(rel).stem)
        if emb is None: emb = embedder(threads=int(os.environ.get("VV_THREADS", "4")))
        drop(c, rel)
        vecs = list(emb.embed(parts, batch_size=32))
        for n, (t, v) in enumerate(zip(parts, vecs)):
            cur = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", (rel, n, t))
            rid = cur.lastrowid
            c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, t))
            c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, vec_blob(v)))
        c.execute("INSERT OR REPLACE INTO files VALUES(?,?)", (rel, disk[rel]))
        c.commit(); done += 1
        if done % 5 == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} files, {time.time()-t0:.0f}s", flush=True)
    c.execute("INSERT INTO fts(fts) VALUES('optimize')") if todo else None
    c.commit(); print("done", flush=True)


def drop(c, rel):
    for (rid, t) in c.execute("SELECT id,text FROM chunks WHERE path=?", (rel,)).fetchall():
        c.execute("INSERT INTO fts(fts,rowid,text) VALUES('delete',?,?)", (rid, t))
        c.execute("DELETE FROM vec WHERE rowid=?", (rid,))
    c.execute("DELETE FROM chunks WHERE path=?", (rel,))


STOPWORDS = set("""a an the and or but of to in on at for with by from as is are was were be been being it its this that these those
what which who whom whose when where why how did does do done has have had can could should would will may might not no
about after before into over under than then there their they them you your our out up down off all any some such only
also just more most much many very per via one two""".split())


def _rank(c, q, pool):
    """one query -> RRF of BM25 + vector rankings, with curated-over-machine path weights"""
    words = re.findall(r"[\w\-.]+", q)
    if os.environ.get("VV_STOP") == "1":
        words = [w for w in words if w.lower() not in STOPWORDS]
    fq = " OR ".join('"%s"' % w.replace('"', "") for w in words if len(w) > 2)
    lists = []
    mode = os.environ.get("VV_MODE", "hybrid")  # hybrid | fts | vec  (ablation / debugging)
    if fq and mode != "vec":
        lists.append([r[0] for r in c.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (fq, pool))])
    global _EMB
    if mode != "fts":
      if _EMB is None:
        _EMB = embedder()
      v = next(iter(_EMB.embed([q])))
      lists.append([r[0] for r in c.execute("SELECT rowid FROM vec WHERE embedding MATCH ? AND k=? ORDER BY distance", (vec_blob(v), pool))])
    score = {}
    for l in lists:
        for rank, rid in enumerate(l):
            score[rid] = score.get(rid, 0) + 1 / (RRF_K + rank)
    for rid in list(score):  # curated notes outrank machine-written ones
        row = c.execute("SELECT path FROM chunks WHERE id=?", (rid,)).fetchone()
        if row is None: del score[rid]; continue  # orphan vector/FTS row: chunk already deleted
        path = row[0]
        score[rid] *= WEIGHT_FACTS if path == "HINDSIGHT/facts" else WEIGHT_HS if path.startswith(HS) else WEIGHT_SESS if path.startswith(SESS) else 1.0
        if os.environ.get("VV_FIELD") == "1":  # title/path words count more than body words
            pl = path.lower()
            title_hit = sum(1 for w in words if len(w) > 3 and w.lower() in pl)
            if title_hit:
                score[rid] *= 1 + 0.35 * title_hit / max(1, len([w for w in words if len(w) > 3]))
        if HALF_LIFE and path.startswith((HS, SESS)):  # logs: newer beats older
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", path)
            if m:
                age = max(0, (datetime.date.today() - datetime.date(*map(int, m.groups()))).days)
                score[rid] *= max(FLOOR, 0.5 ** (age / HALF_LIFE))
    return sorted((r for r in score if score[r] > 0), key=score.get, reverse=True)


def _rerank(q, hits, c):
    """Cross-encoder rerank top-N hits. Returns reordered hit list."""
    if not RERANK_MODEL or not hits:
        return hits
    global _RERANKER
    if _RERANKER is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _RERANKER = TextCrossEncoder(model_name=RERANK_MODEL)
    # hits can be (score, path, n, text) or (score, rid, path, n, text)
    texts = [h[-1] for h in hits]
    scores = list(_RERANKER.rerank(q, texts))
    return [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]


SUPERSEDE = float(os.environ.get("VV_SUPERSEDE", "0.5"))  # log chunks quoting only a replaced value
CHANGE = re.compile(r"`([^`]+)`\s*→\s*`([^`]+)`")
_SUP = None


def superseded(c):
    """(old, new) pairs from '## Changed' lines on pages: '- YYYY-MM-DD: `old` → `new` ...'.
    Pages own the truth; this only demotes log chunks that still quote the old value."""
    global _SUP
    ver = (id(c), c.execute("PRAGMA data_version").fetchone()[0])  # per collection; refreshed after the index changes
    if _SUP is None or _SUP[0] != ver:
        _SUP = [ver]
        for (text,) in c.execute("SELECT text FROM chunks WHERE text LIKE '%→%' AND path NOT LIKE ? AND path NOT LIKE ?", (HS + "%", SESS + "%")):
            for line in text.splitlines():
                if re.match(r"\s*- \d{4}-\d{2}(-\d{2})?:", line):
                    for old, new in CHANGE.findall(line):
                        old, new = old.strip(":").lower(), new.strip(":").lower()
                        if len(old) >= 4 and old not in new:
                            _SUP.append((old, new))
        _SUP = [ver] + sorted(set(_SUP[1:]))
    return _SUP[1:]


def search(q, k=8, pool=40, alts=(), coll="main"):
    """q plus optional keyword rewrites (alts); each ranked separately, then fused by RRF.
    Benchmarked: +3/64 on the vault eval vs q alone, ~0.1 s/query."""
    if coll not in _CONS: _CONS[coll] = con(coll_db(coll))  # setdefault(.., con()) opened a new connection per search
    c = _CONS[coll]
    qs = [q] + [a for a in alts if a.strip()]
    if len(qs) == 1:
        ranked = _rank(c, q, pool); score = {rid: 1 / (60 + r) for r, rid in enumerate(ranked)}
    else:
        score = {}
        for qq in qs:
            for r, rid in enumerate(_rank(c, qq, pool)[:40]):
                score[rid] = score.get(rid, 0) + 1 / (60 + r)
    sup = superseded(c) if SUPERSEDE < 1 else []
    if sup:
        for rid in sorted(score, key=score.get, reverse=True)[:pool]:
            path, text = c.execute("SELECT path,text FROM chunks WHERE id=?", (rid,)).fetchone()
            if path.startswith((HS, SESS)):
                t = text.lower()
                if any(o in t and n not in t for o, n in sup):
                    score[rid] *= SUPERSEDE
    if os.environ.get("VV_BOOST") == "1":  # chunks containing the question's id-like tokens (digits, _ . -) move up
        toks = [w.lower() for w in re.findall(r"[\w\-.#:]+", q) if len(w) > 2 and re.search(r"[\d_.\-#:]", w)]
        if toks:
            for rid in sorted(score, key=score.get, reverse=True)[:pool]:
                t = c.execute("SELECT text FROM chunks WHERE id=?", (rid,)).fetchone()[0].lower()
                score[rid] *= 1 + 0.5 * sum(tk in t for tk in toks) / len(toks)
    ranked = sorted(score, key=score.get, reverse=True)
    if RERANK_MODEL:
        top_hits = []
        for rid in ranked[:RERANK_N]:
            row = c.execute("SELECT path,n,text FROM chunks WHERE id=?", (rid,)).fetchone()
            if row: top_hits.append((score[rid], rid) + row)
        ranked = [h[1] for h in _rerank(q, top_hits, c)] + ranked[RERANK_N:]  # keep the tail: k > N must not shrink
    if os.environ.get("VV_DEDUP") == "1":  # drop chunks that mostly repeat a higher-ranked one
        keep, sigs = [], []
        for rid in ranked[:max(k * 4, 20)]:
            t = c.execute("SELECT text FROM chunks WHERE id=?", (rid,)).fetchone()[0]
            sig = set(re.findall(r"\w+", t.lower()))
            if any(len(sig & s) / max(1, len(sig | s)) > 0.7 for s in sigs):
                continue
            sigs.append(sig); keep.append(rid)
            if len(keep) >= k: break
        ranked = keep
    out = []
    for rid in ranked[:k]:
        path, n, text = c.execute("SELECT path,n,text FROM chunks WHERE id=?", (rid,)).fetchone()
        out.append((score[rid], path, n, text))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("q", nargs="*"); ap.add_argument("-k", type=int, default=8)
    ap.add_argument("-a", "--alt", action="append", default=[], help="keyword rewrite of the question; repeat 2-3x")
    ap.add_argument("-c", "--coll", default=os.environ.get("VV_COLL", "main"))
    a = ap.parse_args()
    if a.cmd not in ("index", "stats", "serve", "search"):
        # bare query: `neurovault "how do I deploy"` == `neurovault search "how do I deploy"`
        a.q = [a.cmd] + a.q; a.cmd = "search"
    if a.cmd == "index": index()
    elif a.cmd == "stats":
        c = con(); print(c.execute("SELECT count(*) FROM files").fetchone(), c.execute("SELECT count(*) FROM chunks").fetchone())
    elif a.cmd == "serve":  # warm server: model stays loaded, searches answer in ~20 ms (socket = VV_SOCK or DB + ".sock")
        import socket, json
        sock = os.environ.get("VV_SOCK", DB + ".sock")
        if os.path.exists(sock): os.unlink(sock)
        srv = socket.socket(socket.AF_UNIX); srv.bind(sock); os.chmod(sock, 0o600); srv.listen(8)
        colls = [x.split("=", 1)[0] for x in os.environ.get("VV_COLLECTIONS", "").split(",") if "=" in x] or ["main"]
        for cc in colls: search("warmup", 1, coll=cc)
        # preload cross-encoder if enabled
        if RERANK_MODEL:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _RERANKER = TextCrossEncoder(model_name=RERANK_MODEL)
            print(f"preloaded reranker: {RERANK_MODEL}", flush=True)
        while True:
            cn, _ = srv.accept()
            try:
                req = json.loads(cn.makefile("r").readline())
                out = "".join(f"### {p} #{n}  ({s:.4f})\n{t[:500].strip()}\n\n" for s, p, n, t in search(req["q"], req["k"], alts=req.get("alts", []), coll=req.get("coll", "main")))
                cn.sendall(out.encode())
            except Exception as e:
                cn.sendall(f"ERR {e}".encode())
            finally:
                cn.close()
    elif a.cmd == "search":
        q = " ".join(a.q)
        try:  # fast path: warm server; any failure -> load the model here instead
            import socket, json
            cl = socket.socket(socket.AF_UNIX); cl.settimeout(30); cl.connect(os.environ.get("VV_SOCK", DB + ".sock"))
            cl.sendall((json.dumps({"q": q, "k": a.k, "alts": a.alt, "coll": a.coll}) + "\n").encode())
            buf = b""
            while (d := cl.recv(65536)): buf += d
            if buf and not buf.startswith(b"ERR "): sys.stdout.write(buf.decode()); sys.exit(0)
        except (OSError, ValueError): pass
        for s, p, n, t in search(q, a.k, alts=a.alt, coll=a.coll):
            print(f"### {p} #{n}  ({s:.4f})\n{t[:500].strip()}\n")
