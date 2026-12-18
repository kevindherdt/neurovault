#!/usr/bin/env python3
"""Hybrid vault search: FTS5 (BM25) + sqlite-vec (bge-small), fused with RRF. Local, no LLM, no server.
Usage: vaultvec.py index | search "query" [-k 8] | stats
Run with a python that has fastembed + sqlite-vec: python vaultvec.py ...
"""
import sys, os, re, time, json, math, sqlite3, struct, argparse, pathlib, hashlib, datetime, threading, signal

HOME = pathlib.Path(os.environ.get("VV_HOME", "~/Neurovault")).expanduser()  # default vault, created on first index
# VV_VAULTS="=/path/notes,agent/=/path/agent": path-prefix=root pairs (several vaults, one index). VV_VAULT = one vault.
_MULTI = os.environ.get("VV_VAULTS")
_ONE = os.environ.get("VV_VAULT")
if _MULTI: VAULTS = {k: pathlib.Path(v).expanduser() for k, v in (x.split("=", 1) for x in _MULTI.split(",") if "=" in x)}
elif _ONE: VAULTS = {"": pathlib.Path(_ONE).expanduser()}
else: VAULTS = {"": HOME}
DB = os.path.expanduser(os.environ.get("VV_DB", str(HOME / ".neurovault" / "index.db")))  # local disk, never a synced/network folder
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"  # shipped default; also what pre-meta-tracking indexes were built with
MODEL = os.environ.get("VV_MODEL", DEFAULT_MODEL)  # A/B: VV_MODEL=hindsight-ai/hs-embed-1 + VV_DB=<scratch db>


def embedder(**kw):
    from fastembed import TextEmbedding
    if MODEL == "hindsight-ai/hs-embed-1" and MODEL not in [m["model"] for m in TextEmbedding.list_supported_models()]:
        from fastembed.common.model_description import PoolingType, ModelSource
        TextEmbedding.add_custom_model(model=MODEL, pooling=PoolingType.MEAN, normalization=True,
                                       sources=ModelSource(hf=MODEL), dim=384, model_file="onnx/model.onnx")
    return TextEmbedding(MODEL, **kw)
DIM = int(os.environ.get("VV_DIM", "384"))
CHUNK, OVERLAP = int(os.environ.get("VV_CHUNK", "1000")), int(os.environ.get("VV_OVERLAP", "200"))
if not (0 < OVERLAP < CHUNK):
    # a non-positive step makes chunk() loop forever and chunk_md emit one chunk per character
    raise SystemExit(f"VV_CHUNK={CHUNK} must be > VV_OVERLAP={OVERLAP} > 0")
_EMB = None
_EMB_LOCK = threading.Lock()
WEIGHT_HS = float(os.environ.get("VV_WEIGHT_HS", "0.6"))  # 0 = leave the Hindsight export out
WEIGHT_SESS = float(os.environ.get("VV_WEIGHT_SESS", "0.85"))
WEIGHT_FACTS = float(os.environ.get("VV_WEIGHT_FACTS", "1.0"))  # mirrored fact chunks (HINDSIGHT/facts or FACTS/<source>/...)


def _rank_weight(name, default):
    """Read a non-negative finite ranking weight; bad values fail at import, naming the variable."""
    raw = os.environ.get(name)
    if raw is None:
        v = default
    else:
        try:
            v = float(raw)
        except ValueError:
            raise SystemExit(f"{name}={raw!r} must be a non-negative finite number")
    if not math.isfinite(v) or v < 0:
        raise SystemExit(f"{name}={raw!r} must be a non-negative finite number" if raw is not None
                         else f"{name} defaults to {v!r}, not a non-negative finite number")
    return v


# Per-list RRF multipliers (keyword/BM25 vs vector) and per-list fact weights (defaulting to
# VV_WEIGHT_FACTS). All four are read at import and must be finite and non-negative.
W_FTS = _rank_weight("VV_W_FTS", 1.0)
W_VEC = _rank_weight("VV_W_VEC", 1.0)
WEIGHT_FACTS_FTS = _rank_weight("VV_WEIGHT_FACTS_FTS", WEIGHT_FACTS)
WEIGHT_FACTS_VEC = _rank_weight("VV_WEIGHT_FACTS_VEC", WEIGHT_FACTS)
RRF_K = float(os.environ.get("VV_RRF_K", "8"))
HALF_LIFE = float(os.environ.get("VV_HALF_LIFE", "0"))
RERANK_MODEL = os.environ.get("VV_RERANKER", "")  # e.g. jinaai/jina-reranker-v1-turbo-en
RERANK_N = int(os.environ.get("VV_RERANK_N", "10"))
RERANK_CHARS = int(os.environ.get("VV_RERANK_CHARS", "0"))  # 0 = send full chunk text to the reranker
_RERANKER = None
_RERANK_LOCK = threading.Lock()
FLOOR = float(os.environ.get("VV_FLOOR", "0.5"))
WORKERS = max(1, int(os.environ.get("VV_WORKERS", "4")))  # daemon search threads (per-thread DB connections)
QUEUE_NOTICE_MS = float(os.environ.get("VV_QUEUE_NOTICE_MS", "25"))  # report a request that sat in the queue this long
FACT_PATH = "HINDSIGHT/facts"  # legacy Hindsight mirror prefix; keep for backward compatibility
# Fact-chunk path prefixes: legacy Hindsight mirrors plus provider-neutral FACTS/<source>/...
FACT_PREFIXES = ("HINDSIGHT/facts", "FACTS/")
# Query-side instruction for the embedder (bge-small recommends one). QPREFIX_WORDS > 0 applies it only to
# short questions; the keyword half and the reranker always see the raw question.
QPREFIX = os.environ.get("VV_QPREFIX", "")
QPREFIX_WORDS = int(os.environ.get("VV_QPREFIX_MAXWORDS", "0"))  # 0 = every query
# Per-fact-type multipliers on top of VV_WEIGHT_FACTS, e.g. "observation=0.25,experience=0.5".
FACT_TYPE_W = {}
for _p in os.environ.get("VV_FACT_WEIGHTS", "").split(","):
    if "=" in _p:
        _k, _v = _p.split("=", 1)
        try:
            _w = float(_v)
        except ValueError:
            continue
        if math.isfinite(_w):  # a NaN/inf multiplier would silently erase or explode the fact score
            FACT_TYPE_W[_k.strip().lower()] = _w
PATHCAP = max(0, int(os.environ.get("VV_PATHCAP", "0")))  # max chunks of one note in the top-k (0 = no cap)
CONF = os.environ.get("VV_CONF", "1") != "0"  # confidence line in daemon search replies
QUERY_LOG = os.environ.get("VV_QUERY_LOG", "")  # opt-in local JSONL log; never network
try: QUERY_LOG_MAX = int(os.environ.get("VV_QUERY_LOG_MAX", "5000000"))
except ValueError: QUERY_LOG_MAX = 5000000
_QLOG_LOCK = threading.Lock()  # serialise appends across daemon workers
_QLOG_WARNED = set()  # paths already warned about (e.g. missing parent directory)


def _iso_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _append_query_log(entry):
    """Append one JSON line to VV_QUERY_LOG (0600, rotated to <path>.1 past VV_QUERY_LOG_MAX).
    Never raises: logging failures must not turn a search into an ERR reply, and parent
    directories are never created implicitly (warn once and skip instead)."""
    if not QUERY_LOG:
        return
    try:
        line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        with _QLOG_LOCK:
            parent = os.path.dirname(QUERY_LOG)
            if parent and not os.path.isdir(parent):
                if QUERY_LOG not in _QLOG_WARNED:
                    _QLOG_WARNED.add(QUERY_LOG)
                    print(f"warning: query log disabled: parent directory does not exist: {parent}",
                          file=sys.stderr, flush=True)
                return
            try:
                if os.path.isfile(QUERY_LOG) and os.path.getsize(QUERY_LOG) > QUERY_LOG_MAX:
                    os.replace(QUERY_LOG, QUERY_LOG + ".1")  # atomically replaces an older .1
            except OSError:
                pass
            fd = os.open(QUERY_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                try: os.fchmod(fd, 0o600)  # ignore a restrictive umask
                except OSError: pass
                view = memoryview(line)
                while view:
                    view = view[os.write(fd, view):]
            finally:
                os.close(fd)
    except Exception as e:
        if QUERY_LOG not in _QLOG_WARNED:
            _QLOG_WARNED.add(QUERY_LOG)
            try:
                print(f"warning: query log disabled: {e}", file=sys.stderr, flush=True)
            except Exception:
                pass


def qprefix(q):
    """The embedder's query text: VV_QPREFIX is prepended, or only to short questions when
    VV_QPREFIX_MAXWORDS is set (bge-small's own recommendation is for question-style input)."""
    if not QPREFIX: return q
    return QPREFIX + q if QPREFIX_WORDS <= 0 or len(q.split()) <= QPREFIX_WORDS else q


def is_fact(path):
    """True for a mirrored fact chunk: legacy HINDSIGHT/facts[/...] or provider-neutral FACTS/..."""
    for pre in FACT_PREFIXES:
        if path == pre or path.startswith(pre if pre.endswith("/") else pre + "/"):
            return True
    return False


def fact_type(path, text):
    """Fact kind of a mirrored fact chunk: from the citation path (HINDSIGHT/facts/<type>/<date>
    or FACTS/<source>/<type>/<date>), else from the "[type]" text header."""
    if path.startswith(FACT_PATH + "/"):
        seg = path[len(FACT_PATH) + 1:].split("/")[0].lower()
        if seg: return seg
    elif path.startswith("FACTS/"):
        parts = path[len("FACTS/"):].split("/")
        if len(parts) >= 2 and parts[1]:
            return parts[1].lower()
    m = re.match(r"\[([a-z_]+)\]", text)
    return m.group(1).lower() if m else ""
DEFAULT_SKIP = ("Credentials/", ".obsidian/", ".neurovault/", ".git/", ".trash/", "_tools/")
SKIP = tuple(x for x in os.environ.get("VV_SKIP", "").split(",") if x) + DEFAULT_SKIP  # VV_SKIP adds your own private folders
_AGENT_LAYOUT = "agent/" in VAULTS
HS = os.environ.get("VV_HS_PREFIX") or ("agent/Memories/hindsight/" if _AGENT_LAYOUT else "Memories/hindsight/")
SESS = os.environ.get("VV_SESS_PREFIX") or ("agent/Sessions/" if _AGENT_LAYOUT else "Sessions/")


def abspath(rel):
    for pre, root in sorted(VAULTS.items(), key=lambda kv: -len(kv[0])):
        if rel.startswith(pre): return root / rel[len(pre):]


_TLS = threading.local()  # one sqlite connection per collection per thread: sqlite3 objects are not shareable
_CHECKED = {}  # id(connection) -> (data_version, db) at which that index's model/dim was verified
_UNAVAILABLE = {}  # collection -> why the daemon cannot search it (identity mismatch found at warmup)


def thread_cons():
    cons = getattr(_TLS, "cons", None)
    if cons is None: cons = _TLS.cons = {}
    return cons


def _uri(path):
    """Absolute file URI (percent-encoded) so mode=ro works from any cwd and path."""
    return pathlib.Path(path).expanduser().absolute().as_uri()


def coll_db(name):
    """collection name -> db path (VV_COLLECTIONS='main=...,other=...'; fallback: main DB).
    An unknown name is an error: silently answering from `main` is how an agent ends up
    reading the wrong vault."""
    m = dict(x.split("=", 1) for x in os.environ.get("VV_COLLECTIONS", "").split(",") if "=" in x)
    if m:
        if name not in m:
            raise ValueError(f"unknown collection {name!r}; configured: {', '.join(sorted(m))}")
        return os.path.expanduser(m[name])
    if name not in ("main", ""):
        raise ValueError(f"unknown collection {name!r}; no VV_COLLECTIONS configured (only 'main')")
    return os.path.expanduser(DB)


def collection_names():
    return [x.split("=", 1)[0] for x in os.environ.get("VV_COLLECTIONS", "").split(",") if "=" in x] or ["main"]


def default_coll():
    """VV_COLL wins, else the first configured collection (there is no 'main' unless configured)."""
    return os.environ.get("VV_COLL") or collection_names()[0]


def health(coll=None, daemon=True):
    """Diagnostics for one collection: counts, model, weights, index age, rerank state.
    daemon=True when this runs inside `serve` (a caller reached it over the socket)."""
    coll = coll or default_coll()
    db = coll_db(coll)
    c = con(db, ro=True)  # diagnostics never write to the index
    try:
        files = c.execute("SELECT count(*) FROM files").fetchone()[0]
        chunks = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
        newest_note = None
        for (sig,) in c.execute("SELECT sig FROM files"):
            try: t = int(str(sig).split(":", 1)[0]) / 1e9  # files.sig starts with st_mtime_ns
            except (TypeError, ValueError): continue
            newest_note = t if newest_note is None or t > newest_note else newest_note
        wrote = [os.path.getmtime(p) for p in (db, db + "-wal") if os.path.exists(p)]
        return {
            "collection": coll,
            "collections": collection_names(),
            "files": files,
            "chunks": chunks,
            "last_index_age_s": round(max(0.0, time.time() - max(wrote)), 1) if wrote else None,
            "last_note_change_age_s": round(max(0.0, time.time() - newest_note), 1) if newest_note else None,
            "model": MODEL,
            "dim": DIM,
            "chunk_chars": CHUNK,
            "weights": {"facts": WEIGHT_FACTS, "hindsight": WEIGHT_HS, "sessions": WEIGHT_SESS,
                        "fts": W_FTS, "vec": W_VEC, "w_fts": W_FTS, "w_vec": W_VEC,
                        "facts_fts": WEIGHT_FACTS_FTS, "facts_vec": WEIGHT_FACTS_VEC},
            "rrf_k": RRF_K,
            "rerank": {"on": bool(RERANK_MODEL), "model": RERANK_MODEL or None, "n": RERANK_N,
                       "chars": RERANK_CHARS},
            "daemon": bool(daemon),
        }
    finally:
        c.close()


def con(path=None, ro=False):
    """Open a collection DB. Search/health use ro=True: `mode=ro` URI, no DDL and no journal_mode
    write, so a reader can never block, create or migrate the index it is reading. Only the
    indexer (and tools/sync_facts.py) opens the write connection."""
    import sqlite_vec
    p = path or DB
    if ro:
        c = sqlite3.connect(f"{_uri(p)}?mode=ro", uri=True, timeout=30)  # many agents may search at once
    else:
        pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(p, timeout=30)  # many agents may search at once: wait for a lock, don't fail
    c.enable_load_extension(True); sqlite_vec.load(c); c.enable_load_extension(False)
    if ro:
        return c
    if c.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        c.execute("PRAGMA journal_mode=WAL")  # readers never block the writer, writer never blocks readers
    c.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, sig TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, n INTEGER, text TEXT)")
    c.execute("CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path)")
    c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61')")
    c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec USING vec0(embedding float[{DIM}])")
    return c


def _schema_dim(c):
    """Declared vector dimension of an existing index, read from the vec table schema."""
    row = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='vec'").fetchone()
    m = re.search(r"float\[(\d+)\]", row[0] or "") if row else None
    return int(m.group(1)) if m else None


def index_identity(c):
    """(model, dim, model_known) recorded for this index. dim falls back to the vec schema for
    indexes built before the meta table existed, so a legacy DB is never misread."""
    try: meta = dict(c.execute("SELECT key,value FROM meta").fetchall())
    except sqlite3.OperationalError: meta = {}
    dim = int(meta["dim"]) if meta.get("dim") else _schema_dim(c)
    return meta.get("model"), dim, "model" in meta


def _file_sig(path):
    """(dev, inode, mtime_ns) of the index file, or None when it cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns)


def check_identity(c):
    """Refuse to read or write an index built with a different model/dimension: vectors from two
    models (or two dimensions) are not comparable, and sqlite-vec would return nonsense.
    The daemon caches the verdict per connection, but re-checks whenever another process commits
    (data_version changes) or the index file is replaced on disk (inode changes): a CLI rebuild
    underneath a warm daemon must fail loudly, not serve query vectors from the old model/file."""
    ver = c.execute("PRAGMA data_version").fetchone()[0]
    db = c.execute("PRAGMA database_list").fetchone()[2] or DB
    sig = _file_sig(db)
    prev = _CHECKED.get(id(c))
    if prev == (ver, db, sig): return  # same connection, same index file, no commit since
    if prev and prev[1] == db and prev[2] and sig and prev[2][:2] != sig[:2]:
        # `rm index.db && neurovault index` leaves this connection on the old unlinked inode.
        raise SystemExit(f"refusing: {db} was replaced on disk while this connection held it; "
                         f"restart the daemon to read the new index")
    model, dim, known = index_identity(c)
    if dim is not None and dim != DIM:
        raise SystemExit(f"refusing: {db} was built with dim {dim}, but VV_DIM={DIM}. "
                         f"Embeddings from different dimensions are not comparable — delete the index and rebuild, "
                         f"or set VV_DIM={dim}.")
    if known and model and model != MODEL:
        raise SystemExit(f"refusing: {db} was built with model {model}, but VV_MODEL={MODEL}. "
                         f"Run `neurovault index` to rebuild it for this model, or set VV_MODEL={model} to match the index.")
    if not known and MODEL != DEFAULT_MODEL and c.execute("SELECT count(*) FROM chunks").fetchone()[0]:
        # Pre-meta index holding vectors we cannot attribute: only the default model is safe to assume.
        raise SystemExit(f"refusing: {db} predates model tracking, so its vectors may not come from VV_MODEL={MODEL}. "
                         f"Run `neurovault index` (it rebuilds for this model) before searching.")
    if len(_CHECKED) > 256: _CHECKED.clear()  # threads come and go; ids get reused after a GC
    _CHECKED[id(c)] = (ver, db, sig)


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
        i += max(1, CHUNK - OVERLAP)  # the import guard keeps this positive; clamp defensively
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
        ov = min(OVERLAP, max(0, room // 2))  # never let the overlap approach the whole window
        while i < len(sec):
            out.append(f"{crumb}\n{sec[i:i + room]}")
            if i + room >= len(sec): break
            i += max(1, room - ov)  # a 1-char step would explode the index
    return out


ROWS = os.environ.get("VV_ROWS", "1") == "1"  # +1/64 (57->58), kept
# chunking knobs live in files.sig: changing VV_CHUNK/VV_OVERLAP/VV_CRUMB must re-chunk unchanged files
CHUNK_META = f"c{CHUNK}o{OVERLAP}{'k' if CRUMB else '-'}"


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


def _index_action(c):
    """What index() must do with the DB it opened: (rebuild, reason). A model change on the same
    dimension (e.g. the multilingual preset) is rebuilt from the notes; a dimension change cannot
    reuse the vector table, so it is refused rather than risking a destructive rebuild into a typo."""
    model, idim, known = index_identity(c)
    n_rows = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if idim is not None and idim != DIM:
        raise SystemExit(f"refusing to index into {DB}: it was built with dim {idim}, but VV_DIM={DIM}. "
                         f"A vector table cannot change dimension — delete the index and re-index, or set VV_DIM={idim}.")
    if n_rows and known and model and model != MODEL:
        return True, f"model {model} -> {MODEL}"
    if n_rows and not known and MODEL != DEFAULT_MODEL:
        # Pre-upgrade index (built before model tracking): almost certainly DEFAULT_MODEL. With the
        # default config it can be safely stamped; any other model needs a real rebuild.
        return True, f"pre-upgrade index (no model recorded) -> {MODEL}"
    return False, ""


def _clear(c):
    """Drop every chunk/vector/file for a model switch. The Markdown notes stay on disk and are
    re-indexed, so only the disposable index is discarded."""
    c.execute("DELETE FROM vec")
    c.execute("DELETE FROM chunks")
    c.execute("INSERT INTO fts(fts) VALUES('rebuild')")  # external-content fts: rebuild from now-empty chunks
    c.execute("DELETE FROM files")
    # Fact chunks are not vault files, so index() never recreates them. Clearing their map makes the
    # next sync re-insert every fact under the new model; leaving it would skip them as unchanged.
    if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='factmap'").fetchone():
        c.execute("DELETE FROM factmap")
    c.commit()


def writer_lock(db, blocking=True):
    """Take the one index writer lock. Returns the open lock file (keep it alive until done), or
    None when non-blocking and another writer holds it. index() and tools/sync_facts.py share this
    lock so a fact sync can never interleave with a rebuild."""
    import fcntl
    f = open(db + ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return f
    except BlockingIOError:
        f.close(); return None


def index():
    pathlib.Path(DB).parent.mkdir(parents=True, exist_ok=True)
    lock = writer_lock(DB, blocking=False)  # one writer at a time; a second run just skips
    if lock is None: print("index already running, skipped", flush=True); return
    from fastembed import TextEmbedding
    c = con()
    disk = {}
    roots_real = [r.resolve() for r in VAULTS.values()]
    for pre, root in VAULTS.items():
        for p in root.rglob("*.md"):
            rel = pre + str(p.relative_to(root))
            if any(s in rel for s in SKIP): continue
            if not p.is_file(): continue  # rglob('*.md') also yields directories named *.md
            if p.is_symlink():
                real = p.resolve()
                if not any(real == rr or str(real).startswith(str(rr) + os.sep) for rr in roots_real):
                    continue  # a vault symlink must not pull text from outside the configured roots
            try:
                st = p.stat()
            except OSError:
                continue
            tag = "v2" if rel.startswith(HS) else "r1" if ROWS and not rel.startswith(SESS) else ""
            disk[rel] = f"{st.st_mtime_ns}:{st.st_size}:{tag}+{CHUNK_META}"
    known = dict(c.execute("SELECT path,sig FROM files"))
    rebuild, reason = _index_action(c)
    if rebuild:
        # Never wipe a good index just because VV_HOME/VV_VAULTS points at an empty or wrong folder.
        if not disk and (known or c.execute("SELECT count(*) FROM chunks").fetchone()[0]):
            raise SystemExit(f"refusing to rebuild for {reason}: vault {list(VAULTS)[:3]} is empty. Wrong VV_HOME/VV_VAULT?")
    gone = set(known) - set(disk)  # vs the index as it is now: a rebuild must not dodge this check
    # Safety: a wrong VV_VAULTS/VV_HOME would silently wipe the whole index. Refuse a mass delete.
    if len(gone) > 20 and len(gone) > 0.2 * max(1, len(known)) and os.environ.get("VV_FORCE") != "1":
        raise SystemExit(f"refusing to drop {len(gone)}/{len(known)} indexed files: vault looks empty or wrong "
                         f"({dict(list({k: str(v) for k, v in VAULTS.items()}.items())[:3])}). "
                         f"Indexed paths still on disk? Set VV_FORCE=1 to override.")
    if known and not disk and os.environ.get("VV_FORCE") != "1":
        # The percentage guard above never fires on a small vault (e.g. 3 files), so an empty/wrong
        # VV_HOME would still wipe it. Refuse any "all indexed files vanished" without an explicit force.
        raise SystemExit(f"refusing to empty the index: vault {list(VAULTS)[:3]} is empty but {len(known)} files "
                         f"are indexed. Wrong VV_HOME/VV_VAULTS? Set VV_FORCE=1 to override.")
    if rebuild:
        print(f"rebuilding index: {reason}", flush=True)
        _clear(c); known = {}; gone = set()
    # Stamp the model only after the safety checks, once the vectors in the DB are known to match it.
    c.execute("INSERT OR REPLACE INTO meta VALUES('model',?)", (MODEL,))
    c.execute("INSERT OR REPLACE INTO meta VALUES('dim',?)", (str(DIM),))
    for rel in gone:
        drop(c, rel); c.execute("DELETE FROM files WHERE path=?", (rel,))
    todo = [r for r in disk if known.get(r) != disk[r]]
    print(f"{len(todo)} files to (re)index, {len(disk)-len(todo)} unchanged", flush=True)
    c.commit()  # keep stamp/gone deletions out of any single file's rollback
    t0 = time.time(); done = 0; emb = None; failed = []
    for rel in sorted(todo):
        try:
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
        except Exception as e:  # one bad note must not abort the whole vault
            try: c.rollback()
            except sqlite3.Error: pass
            failed.append((rel, f"{type(e).__name__}: {e}"))
            print(f"warning: skipping {rel}: {e}", flush=True)
            continue
        if done % 5 == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} files, {time.time()-t0:.0f}s", flush=True)
    if failed:
        print(f"warning: {len(failed)} file(s) failed to index: "
              + ", ".join(f"{r} ({msg})" for r, msg in failed), flush=True)
    if todo: c.execute("INSERT INTO fts(fts) VALUES('optimize')")
    n_sup = rebuild_superseded(c)  # cache '## Changed' pairs so searching no longer LIKE-scans every chunk
    c.commit(); print(f"done ({n_sup} supersede pairs cached)", flush=True)
    lock.close()  # release the writer lock now, not when the interpreter happens to collect it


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
    title_pats = []
    if os.environ.get("VV_FIELD", "1") != "0":  # title/path words count more than body words
        # Word-boundary match with light plural/verb suffixes: "osprey" still boosts Ospreys.md,
        # but "port" no longer boosts Reports.md (the old substring test did both).
        title_pats = [re.compile(rf"(?<![\w]){re.escape(w.lower())}(?:s|es|ed|ing|ment)?(?![\w])")
                      for w in words if len(w) > 3]
    fq = " OR ".join('"%s"' % w.replace('"', "") for w in words if len(w) > 2)
    lists = []  # (kind, ranked ids, list weight, fact weight)
    vrank = {}
    mode = os.environ.get("VV_MODE", "hybrid")  # hybrid | fts | vec  (ablation / debugging)
    if fq and mode != "vec":
        fl = [r[0] for r in c.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (fq, pool))]
        if fl: lists.append(("fts", fl, W_FTS, WEIGHT_FACTS_FTS))
    global _EMB
    if mode != "fts":
      if _EMB is None:
        with _EMB_LOCK:
          if _EMB is None: _EMB = embedder()
      qe = qprefix(q)
      v = next(iter(_EMB.embed([qe])))
      vl = [r[0] for r in c.execute("SELECT rowid FROM vec WHERE embedding MATCH ? AND k=? ORDER BY distance", (vec_blob(v), pool))]
      if vl: lists.append(("vec", vl, W_VEC, WEIGHT_FACTS_VEC))
      vrank = {rid: i for i, rid in enumerate(vl)}
    ids = [rid for _, l, _, _ in lists for rid in l]
    rows = chunk_rows(c, ids)  # one query, not one per hit
    score = {}
    fact_mult = {}  # per-chunk VV_FACT_WEIGHTS multiplier (facts only)
    for kind, l, wl, wf in lists:
        for rank, rid in enumerate(l):
            row = rows.get(rid)
            if row is None: continue  # orphan vector/FTS row: chunk already deleted
            path, _, text = row
            w = wl
            if is_fact(path):
                w *= wf
                if FACT_TYPE_W:
                    if rid not in fact_mult:
                        fact_mult[rid] = FACT_TYPE_W.get(fact_type(path, text), 1.0)
                    w *= fact_mult[rid]
            score[rid] = score.get(rid, 0) + w / (RRF_K + rank)
    for rid, (path, _, text) in rows.items():  # curated notes outrank machine-written ones
        if rid not in score: continue
        if is_fact(path):
            pass  # per-list fact weights were applied during fusion above
        elif path.startswith(HS):
            score[rid] *= WEIGHT_HS
        elif path.startswith(SESS):
            score[rid] *= WEIGHT_SESS
        if title_pats:
            pl = path.lower()
            title_hit = sum(1 for pat in title_pats if pat.search(pl))
            if title_hit:
                score[rid] *= 1 + 0.35 * title_hit / max(1, len(title_pats))
        if HALF_LIFE and path.startswith((HS, SESS)):  # logs: newer beats older
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", path)
            if m:
                try:
                    age = max(0, (datetime.date.today() - datetime.date(*map(int, m.groups()))).days)
                except ValueError:
                    age = None  # malformed date in a log path: skip the age weight
                if age is not None:
                    score[rid] *= max(FLOOR, 0.5 ** (age / HALF_LIFE))
    srt = sorted((r for r in score if score[r] > 0), key=lambda r: (score[r], -vrank.get(r, 1e9)), reverse=True)
    # score dict in rank order: equal scores keep this tie-break. third value = sum of list weights
    # that voted, so search() can normalise confidence when a query has only one half (or list weights
    # differ from 1.0); equals len(lists) at the default list weights.
    return srt, {r: score[r] for r in srt}, sum(wl for _, _, wl, _ in lists)


def rerank_window(text, query, chars):
    """Short window of text around the query words for the cross-encoder, or text unchanged when
    chars<=0 or text already fits. Picks the earliest chars-long slice with the most
    case-insensitive query words (>2 chars), prefixed with the chunk's first line (title/breadcrumb)
    when the slice does not start at 0."""
    if chars <= 0 or len(text) <= chars:
        return text
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
    if not words:
        return text[:chars]
    low = text.lower()
    span = len(text) - chars
    diff = [0] * (span + 2)  # range-add per word occurrence; prefix sum scores every slice start
    for w in words:
        at = low.find(w)
        while at >= 0:
            lo = max(0, at + len(w) - chars)
            hi = min(at, span)
            if lo <= hi:
                diff[lo] += 1
                diff[hi + 1] -= 1
            at = low.find(w, at + 1)  # overlapping occurrences still count
    best_pos, best_hits, cur = 0, -1, 0
    for pos in range(span + 1):
        cur += diff[pos]
        if cur > best_hits:  # strictly greater keeps the earliest slice on ties
            best_pos, best_hits = pos, cur
    if best_pos == 0:
        return text[:chars]
    nl = text.find("\n")
    head = text[:nl + 1] if nl >= 0 else ""
    return head + text[best_pos:best_pos + chars]


def _rerank(q, hits, c):
    """Cross-encoder rerank top-N hits. Returns reordered hit list."""
    if not RERANK_MODEL or not hits:
        return hits
    global _RERANKER
    if _RERANKER is None:
        with _RERANK_LOCK:
            if _RERANKER is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                _RERANKER = TextCrossEncoder(model_name=RERANK_MODEL)
    # hits can be (score, path, n, text) or (score, rid, path, n, text)
    texts = [rerank_window(h[-1], q, RERANK_CHARS) for h in hits]
    scores = list(_RERANKER.rerank(q, texts))
    return [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]


SUPERSEDE = float(os.environ.get("VV_SUPERSEDE", "0.5"))  # log chunks quoting only a replaced value
CHANGE = re.compile(r"`([^`]+)`\s*→\s*`([^`]+)`")


def _scan_superseded(c):
    """(old, new) pairs from '## Changed' lines on pages: '- YYYY-MM-DD: `old` → `new` ...'."""
    out = []
    for (text,) in c.execute("SELECT text FROM chunks WHERE text LIKE '%→%' AND path NOT GLOB ? AND path NOT GLOB ?", (HS + "*", SESS + "*")):
        for line in text.splitlines():
            if re.match(r"\s*- \d{4}-\d{2}(-\d{2})?:", line):
                for old, new in CHANGE.findall(line):
                    old, new = old.strip(":").lower(), new.strip(":").lower()
                    if len(old) >= 4 and old not in new:
                        out.append((old, new))
    return out


def rebuild_superseded(c):
    """Build the supersede cache at index time. Pages own the truth; searching only demotes log
    chunks that still quote a replaced value. Scanning this once per index beats LIKE-scanning
    every chunk after each data_version change."""
    c.execute("CREATE TABLE IF NOT EXISTS superseded(old TEXT, new TEXT)")
    pairs = sorted(set(_scan_superseded(c)))
    c.execute("DELETE FROM superseded")
    c.executemany("INSERT INTO superseded VALUES(?,?)", pairs)
    return len(pairs)


def superseded(c):
    """Cached pairs; a DB indexed before the cache table existed falls back to the scan (memoised
    per thread + data_version, so a read-only searcher still works on an old index)."""
    try:
        return c.execute("SELECT old,new FROM superseded").fetchall()
    except sqlite3.OperationalError:  # no such table
        ver = (id(c), c.execute("PRAGMA data_version").fetchone()[0])
        sup = getattr(_TLS, "sup", None)
        if sup is None or sup[0] != ver:
            sup = _TLS.sup = [ver] + sorted(set(_scan_superseded(c)))
        return sup[1:]


def chunk_rows(c, ids):
    """One query for many chunk rows (id -> (path, n, text)); ranking used to do N+1 lookups."""
    ids = list(dict.fromkeys(ids))
    out = {}
    for i in range(0, len(ids), 400):
        part = ids[i:i + 400]
        for rid, path, n, text in c.execute(
                "SELECT id,path,n,text FROM chunks WHERE id IN (%s)" % ",".join("?" * len(part)), part):
            out[rid] = (path, n, text)
    return out


def search(q, k=8, pool=40, alts=(), coll=None, rerank=None, meta=None):
    """q plus optional keyword rewrites (alts); each ranked separately, then fused by RRF.
    Benchmarked: +3/64 on the vault eval vs q alone, ~0.1 s/query.
    rerank=None uses the configured default; False forces the fast path (no cross-encoder);
    True asks for the reranker (a no-op when VV_RERANKER is empty).
    meta, when a dict is passed, receives the best fused score among the returned hits, its
    normalised value and the top1-top2 gap, so a caller can decide whether to escalate (deep
    rerank) or rewrite. The reranker reorders the hits, but never changes these values."""
    coll = coll or default_coll()
    pool = max(pool, k)
    cons = thread_cons()
    c = cons.get(coll)
    if c is None: c = cons[coll] = con(coll_db(coll), ro=True)  # search never writes the index
    check_identity(c)
    qs = [q] + [a for a in alts if a.strip()]
    nlists = 0
    if len(qs) == 1:
        ranked, score, nlists = _rank(c, q, pool)
    else:
        score = {}
        for qq in qs:
            for r, rid in enumerate(_rank(c, qq, pool)[0][:40]):
                score[rid] = score.get(rid, 0) + 1 / (60 + r)
    sup = superseded(c) if SUPERSEDE < 1 else []
    rows = chunk_rows(c, list(score))  # every candidate chunk in one query
    for rid in list(score):  # orphan row: chunk deleted since it was ranked
        if rid not in rows: del score[rid]
    if sup:
        for rid in sorted(score, key=score.get, reverse=True)[:pool]:
            path, _, text = rows[rid]
            if path.startswith((HS, SESS)):
                t = text.lower()
                if any(o in t and n not in t for o, n in sup):
                    score[rid] *= SUPERSEDE
    if os.environ.get("VV_BOOST") == "1":  # chunks containing the question's id-like tokens (digits, _ . -) move up
        toks = [w.lower() for w in re.findall(r"[\w\-#.:]+", q) if len(w) > 2 and re.search(r"[\d_.\-#:]", w)]
        if toks:
            for rid in sorted(score, key=score.get, reverse=True)[:pool]:
                t = rows[rid][2].lower()
                score[rid] *= 1 + 0.5 * sum(tk in t for tk in toks) / len(toks)
    ranked = sorted(score, key=score.get, reverse=True)
    if RERANK_MODEL and rerank is not False:
        top_hits = [(score[rid], rid) + rows[rid] for rid in ranked[:RERANK_N] if rid in rows]
        ranked = [h[1] for h in _rerank(q, top_hits, c)] + ranked[RERANK_N:]  # keep the tail: k > N must not shrink
    dedup = os.environ.get("VV_DEDUP") == "1"
    if dedup or PATHCAP:  # one pass over the candidates: a filtered-out chunk must not shrink k
        keep, sigs, per = [], [], {}
        for rid in (ranked[:max(k * 4, 20)] if dedup else ranked):
            p, _, t = rows[rid]
            capped = bool(PATHCAP) and not is_fact(p)  # mirror chunks are one record each
            if capped and per.get(p, 0) >= PATHCAP:
                continue
            if dedup:  # drop chunks that mostly repeat a higher-ranked one
                sig = set(re.findall(r"\w+", t.lower()))
                if any(len(sig & s) / max(1, len(sig | s)) > 0.7 for s in sigs):
                    continue
                sigs.append(sig)
            if capped: per[p] = per.get(p, 0) + 1
            keep.append(rid)
            if len(keep) >= k: break
        ranked = keep
    if meta is not None:  # confidence for "is this good enough, or should the caller escalate?"
        # Fused scores of the returned hits, not their reranked positions: the cross-encoder above
        # reorders them, but "confidence" is defined on the fusion score in both modes.
        vals = sorted((score[r] for r in ranked), reverse=True)
        top = vals[0] if vals else 0.0
        nxt = vals[1] if len(vals) > 1 else 0.0
        # best reachable fused score: one weighted vote per list that returned hits, all at rank #1
        best = ((nlists if nlists > 0 else 1.0) / RRF_K) if len(qs) == 1 else len(qs) / 60.0
        meta.update(top=top, conf=min(1.0, top / best) if best > 0 else 0.0,
                    gap=max(0.0, (top - nxt) / top) if top > 0 else 0.0)
    out = []
    for rid in ranked[:k]:
        path, n, text = rows[rid]
        out.append((score[rid], path, n, text))
    return out


def request(req):
    """One daemon request dict -> reply text. op: 'search' (default), 'health' or 'ping'.
    Raises on bad input; the serve loop turns that into an 'ERR <msg>' reply."""
    op = req.get("op") or "search"
    coll = str(req.get("coll") or default_coll())
    if op == "ping":
        return "OK"
    if op == "health":
        return json.dumps(health(coll))
    if op != "search":
        raise ValueError(f"unknown op {op!r}; use 'search', 'health' or 'ping'")
    if coll in _UNAVAILABLE:  # built with another model: say why, do not answer from the wrong index
        raise ValueError(f"collection {coll!r} is unavailable: {_UNAVAILABLE[coll]}")
    q = str(req.get("q") or "")
    if not q.strip():
        raise ValueError("q is required")
    k = max(1, min(int(req.get("k") or 8), 50))
    chars = max(80, min(int(req.get("chars") or 500), 4000))  # excerpt chars, not the ranking pool
    alts = req.get("alts") or []
    if not isinstance(alts, list) or not all(isinstance(a, str) for a in alts):
        raise ValueError("alts must be a list of strings")
    meta = {}
    t0 = time.monotonic()
    hits = search(q, k, alts=alts, coll=coll, rerank=req.get("rerank"), meta=meta)
    if not hits:
        reply = "No results.\n"
    else:
        head = f"# confidence {meta['conf']:.2f}  gap {meta['gap']:.2f}\n" if CONF else ""
        reply = head + "".join(f"### {p} #{n}  ({s:.4f})\n{t[:chars].strip()}\n\n" for s, p, n, t in hits)
    _append_query_log({
        "ts": _iso_utc(),
        "op": "search",
        "coll": coll,
        "q": q,
        "k": k,
        "rerank": bool(RERANK_MODEL and req.get("rerank") is not False),
        "conf": float(meta.get("conf", 0.0)),
        "gap": float(meta.get("gap", 0.0)),
        "ms": round((time.monotonic() - t0) * 1000.0, 3),
        "paths": [f"{p}#{n}" for _, p, n, _ in hits],
    })
    return reply


HARNESSES = ("hermes", "opencode", "codex", "claude", "pi")
MCP_PATH = pathlib.Path(__file__).resolve().parent.parent / "mcp" / "neurovault_mcp.py"


def _abs(p):
    return os.path.abspath(os.path.expanduser(str(p)))


def mcp_env():
    """Environment an MCP client needs to launch this checkout's server with the same layout."""
    env = {
        "NEUROVAULT_SOCK": _abs(os.environ.get("VV_SOCK", DB + ".sock")),
        "NEUROVAULT_DB": _abs(DB),
        "NEUROVAULT_COLLECTION": os.environ.get("VV_COLL") or collection_names()[0],
        "NEUROVAULT_ROOTS": ",".join(_abs(r) for r in VAULTS.values()),
        "NEUROVAULT_VAULTS": ",".join(f"{pre}={_abs(r)}" for pre, r in VAULTS.items()),
        "NEUROVAULT_MODEL": MODEL,
        "NEUROVAULT_DIM": str(DIM),
    }
    if os.environ.get("VV_COLLECTIONS"):
        env["NEUROVAULT_COLLECTIONS"] = os.environ["VV_COLLECTIONS"]
    if RERANK_MODEL:
        env["NEUROVAULT_RERANKER"] = RERANK_MODEL
    qlog = os.environ.get("VV_QUERY_LOG") or QUERY_LOG
    if qlog:
        env["NEUROVAULT_QUERY_LOG"] = _abs(qlog)
    return env


def mcp_config(harness):
    """Config snippet for one harness, with absolute paths for this machine.
    Returns a dict except for codex, whose config file is TOML."""
    h = str(harness or "").strip().lower()
    if h not in HARNESSES:
        raise ValueError(f"unknown harness {h!r}; choose from: {', '.join(HARNESSES)}")
    cmd = [sys.executable, str(MCP_PATH)]
    env = mcp_env()
    if h == "hermes":  # ~/.hermes/config.yaml "mcp_servers:" (JSON is valid YAML)
        return {"mcp_servers": {"neurovault": {"command": cmd[0], "args": cmd[1:], "env": env}}}
    if h == "opencode":  # opencode.json v2 schema: mcp.servers.<name>, command is an array, env is "environment"
        return {"mcp": {"servers": {"neurovault": {"type": "local", "command": cmd,
                                                  "environment": env, "protocol": "legacy"}}}}
    if h in ("claude", "pi"):  # .mcp.json / ~/.pi/agent/mcp.json
        return {"mcpServers": {"neurovault": {"command": cmd[0], "args": cmd[1:], "env": env}}}
    # codex: ~/.codex/config.toml
    envs = ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in env.items())
    args = ", ".join(json.dumps(a) for a in cmd[1:])
    return "\n".join(["[mcp_servers.neurovault]", f"command = {json.dumps(cmd[0])}",
                      f"args = [{args}]", f"env = {{ {envs} }}", ""])


def sock_mode():
    """Socket permissions: 0600 by default (same user only); VV_SOCK_MODE=660 for a shared group."""
    raw = os.environ.get("VV_SOCK_MODE", "600")
    try:
        m = int(raw, 8)
    except ValueError:
        raise SystemExit(f"VV_SOCK_MODE={raw!r} is not octal: use 600 (default) or 660")
    if m not in (0o600, 0o660):
        raise SystemExit(f"VV_SOCK_MODE={raw!r} not allowed: use 600 (default) or 660 (shared group)")
    return m


def daemon_alive(sock):
    """True when a listener answers on the socket. connect() alone proves it: a socket file left by a
    crash gives ECONNREFUSED. Anything ambiguous counts as alive, so we never steal a busy daemon."""
    import socket as _socket
    cl = _socket.socket(_socket.AF_UNIX); cl.settimeout(5.0)
    try:
        cl.connect(sock)
        return True
    except (ConnectionRefusedError, FileNotFoundError):
        return False
    except OSError:
        return True
    finally:
        cl.close()


def _worker_loop(jobs):
    """One worker thread: own DB connection (thread_cons), so a 1 s rerank in one request does not
    block the others; requests that sat in the queue say so in the reply."""
    while True:
        t0, cn = jobs.get()
        try:
            cn.settimeout(30)  # a client that connects and never asks must not pin a worker
            req = json.loads(cn.makefile("r").readline())
            out = request(req)
            waited_ms = (time.monotonic() - t0) * 1000
            if (req.get("op") or "search") == "search" and waited_ms >= QUEUE_NOTICE_MS:
                out = out.rstrip("\n") + f"\n\n(queued {waited_ms:.0f} ms before this search)\n"
            cn.sendall(out.encode())
        except (Exception, SystemExit) as e:  # SystemExit = identity guard: answer ERR, keep serving
            try: cn.sendall(f"ERR {e}".encode())
            except OSError: pass
        finally:
            cn.close()


def _serve():
    import socket, queue, fcntl
    sock = os.environ.get("VV_SOCK", DB + ".sock")
    mode = sock_mode()
    # One daemon per socket: an flock held for the process lifetime. Probe before unlinking, so a
    # second `serve` (or a test) can never steal the live daemon's socket.
    lockf = open(sock + ".lock", "a+")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"serve: another daemon holds {sock} (lock file {sock}.lock); not starting")
    if os.path.exists(sock):
        if daemon_alive(sock):
            raise SystemExit(f"serve: a daemon already answers on {sock}; not starting a second one "
                             f"(stop it first, or point VV_SOCK elsewhere)")
        os.unlink(sock)  # stale socket left by a crash: nobody answers, safe to replace
    srv = socket.socket(socket.AF_UNIX); srv.bind(sock); os.chmod(sock, mode); srv.listen(64)
    srv.settimeout(0.5)  # finite accept: idle ticks let the main thread run pending signal handlers
    ino = os.stat(sock).st_ino

    def bye(*_):
        """Clean stop: close the listener and remove our socket, so clients see it gone rather than
        a stale file. A replacement daemon's socket is left alone (different inode)."""
        try: srv.close()
        except OSError: pass
        try:
            if os.stat(sock).st_ino == ino: os.unlink(sock)
        except OSError: pass
        raise SystemExit(0)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, bye)
    colls = collection_names()
    for cc in colls:  # one bad collection must not take the whole daemon down
        try: search("warmup", 1, coll=cc)
        except SystemExit as e:
            _UNAVAILABLE[cc] = str(e)
            print(f"skipping collection {cc!r}: {e}", flush=True)
        except (sqlite3.Error, OSError) as e:
            _UNAVAILABLE[cc] = f"cannot open collection index: {e}"
            print(f"skipping collection {cc!r}: {e}", flush=True)
    # preload cross-encoder if enabled
    if RERANK_MODEL:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        global _RERANKER
        _RERANKER = TextCrossEncoder(model_name=RERANK_MODEL)
        print(f"preloaded reranker: {RERANK_MODEL}", flush=True)
    jobs = queue.Queue(maxsize=WORKERS * 8)  # bounded: a full queue slows accept instead of hoarding sockets
    for _ in range(WORKERS):
        threading.Thread(target=_worker_loop, args=(jobs,), daemon=True).start()
    print(f"serving {', '.join(colls)} on {sock} (mode {oct(mode)[2:]}, {WORKERS} workers)", flush=True)
    while True:
        try:
            cn, _ = srv.accept()
        except socket.timeout:  # idle tick: return to bytecode so pending signals run
            continue
        except OSError:  # EINTR
            continue
        jobs.put((time.monotonic(), cn))  # the wait from here to a worker is reported in the reply


def main(argv=None):
    """CLI: index / stats / search / serve / health / mcp-config (also `python -m neurovault`)."""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("q", nargs="*"); ap.add_argument("-k", type=int, default=8)
    ap.add_argument("-a", "--alt", action="append", default=[], help="keyword rewrite of the question; repeat 2-3x")
    ap.add_argument("-c", "--coll", default=None, help="collection name (default: VV_COLL, else the first configured)")
    a = ap.parse_args(argv)
    if a.cmd not in ("index", "stats", "serve", "search", "health", "mcp-config"):
        # bare query: `neurovault "how do I deploy"` == `neurovault search "how do I deploy"`
        a.q = [a.cmd] + a.q; a.cmd = "search"
    if a.cmd == "index": index()
    elif a.cmd == "stats":
        try: path = coll_db(a.coll or default_coll())
        except ValueError as e: raise SystemExit(str(e))
        try: c = con(path, ro=True)  # read-only: stats must never create or migrate an index
        except sqlite3.OperationalError as e: raise SystemExit(f"stats: cannot read {path}: {e}")
        try:
            print(c.execute("SELECT count(*) FROM files").fetchone(), c.execute("SELECT count(*) FROM chunks").fetchone())
        finally:
            c.close()
    elif a.cmd == "health":
        try: print(json.dumps(health(a.coll, daemon=False), indent=2))
        except ValueError as e:
            raise SystemExit(str(e))
        except sqlite3.OperationalError as e:
            raise SystemExit(f"health: cannot read {coll_db(a.coll or default_coll())}: {e}")
    elif a.cmd == "mcp-config":
        if not a.q:
            raise SystemExit("usage: neurovault mcp-config <hermes|opencode|codex|claude|pi>")
        try: out = mcp_config(a.q[0])
        except ValueError as e: raise SystemExit(str(e))
        print(out if isinstance(out, str) else json.dumps(out, indent=2))
    elif a.cmd == "serve":  # warm server: model stays loaded, searches answer in ~20 ms (socket = VV_SOCK or DB + ".sock")
        _serve()
    elif a.cmd == "search":
        q = " ".join(a.q)
        coll = a.coll or default_coll()
        try:  # fast path: warm server; any failure -> load the model here instead
            import socket
            cl = socket.socket(socket.AF_UNIX); cl.settimeout(30); cl.connect(os.environ.get("VV_SOCK", DB + ".sock"))
            cl.sendall((json.dumps({"q": q, "k": a.k, "alts": a.alt, "coll": coll}) + "\n").encode())
            buf = b""
            while (d := cl.recv(65536)): buf += d
            if buf.startswith(b"ERR "):
                sys.stderr.write(buf.decode()); sys.exit(1)  # a daemon refusal is not "no socket": do not mask it
            text = buf.decode()
            if not text.strip():
                text = "No results.\n"  # old daemon / empty answer: zero hits, not "load the model here"
            elif not text.endswith("\n"):
                text += "\n"
            sys.stdout.write(text); sys.exit(0)
        except (OSError, ValueError): pass
        try:
            for s, p, n, t in search(q, a.k, alts=a.alt, coll=coll):
                print(f"### {p} #{n}  ({s:.4f})\n{t[:500].strip()}\n")
        except ValueError as e:
            raise SystemExit(str(e))


if __name__ == "__main__":
    main()
