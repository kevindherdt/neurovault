"""Sync short-term memory facts into the vaultvec index.

Sources (--source hindsight|honcho, or NV_FACT_SOURCE, default hindsight):
  hindsight  Hindsight bank facts -> HINDSIGHT/facts/<type>/<YYYY-MM-DD> (legacy layout)
  honcho     Honcho conclusions  -> FACTS/honcho/<level>/<YYYY-MM-DD>

Incremental: tracks fact-id -> chunk-rowid per source in a side table `factmap`
(columns fid, chunk_id, th, src, doc, sources). Only new/changed facts are embedded.
Deletions upstream are removed here, scoped to the syncing source. Writes a state
JSON next to the DB (health signal: timestamp + counts + source).

Env: VV_FACT_DB (target index; default VV_DB, then ~/.neurovault/index.db),
VV_FACT_BATCH (facts per embed call, default 32), VV_FACT_STATE,
HS_API_URL, HS_BANK, NV_FACT_SOURCE,
HONCHO_URL (default http://127.0.0.1:8000), HONCHO_WORKSPACE, HONCHO_API_KEY,
HONCHO_MIN_CHARS (default 30), HONCHO_INCLUDE_PEERS, HONCHO_EXCLUDE_PEERS.
Run: python tools/sync_facts.py [--source hindsight|honcho]
     python tools/sync_facts.py --drop hindsight|honcho
"""
import argparse, datetime, hashlib, json, os, pathlib, re, sqlite3, sys, time, urllib.parse, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "neurovault"))
import vaultvec as v

HS_URL = os.environ.get("HS_API_URL", "http://127.0.0.1:8890")
BANK = os.environ.get("HS_BANK", "hermes")
DB = os.environ.get("VV_FACT_DB") or os.environ.get("VV_DB") or os.path.expanduser("~/.neurovault/index.db")
STATE = os.environ.get("VV_FACT_STATE", DB + ".sync.json")
PATH = "HINDSIGHT/facts"  # legacy Hindsight prefix; each fact's chunk path is PATH/<type>/<YYYY-MM-DD>
PGLOB = PATH + "*"  # matches both the bare PATH (pre-type-layout rows) and PATH/<type>/<date>;
# GLOB, not LIKE: LIKE is case-insensitive, so it would also match a vault folder named hindsight/facts
PAGE = 1000
MALFORMED_WARN_LIMIT = 10

FACT_SOURCE = os.environ.get("NV_FACT_SOURCE", "hindsight")
HONCHO_URL = os.environ.get("HONCHO_URL", "http://127.0.0.1:8000")
HONCHO_WORKSPACE = os.environ.get("HONCHO_WORKSPACE", "")
HONCHO_API_KEY = os.environ.get("HONCHO_API_KEY", "")
try:
    HONCHO_MIN_CHARS = int(os.environ.get("HONCHO_MIN_CHARS", "30"))
except ValueError:
    HONCHO_MIN_CHARS = 30
HONCHO_INCLUDE_PEERS = os.environ.get("HONCHO_INCLUDE_PEERS", "")
HONCHO_EXCLUDE_PEERS = os.environ.get("HONCHO_EXCLUDE_PEERS", "")

_IMPORT_CFG = {
    "FACT_SOURCE": FACT_SOURCE,
    "HONCHO_URL": HONCHO_URL,
    "HONCHO_WORKSPACE": HONCHO_WORKSPACE,
    "HONCHO_API_KEY": HONCHO_API_KEY,
    "HONCHO_MIN_CHARS": HONCHO_MIN_CHARS,
    "HONCHO_INCLUDE_PEERS": HONCHO_INCLUDE_PEERS,
    "HONCHO_EXCLUDE_PEERS": HONCHO_EXCLUDE_PEERS,
}

SOURCES = ("hindsight", "honcho")
SOURCE_GLOB = {"hindsight": PGLOB, "honcho": "FACTS/honcho/*"}


def cfg(name, default=None, env_name=None):
    """Read a setting. A module attribute changed after import wins (handy for tests); otherwise
    the current environment is preferred over the import-time value, so env changes are seen."""
    g = globals().get(name)
    if g != _IMPORT_CFG.get(name):
        return g
    env = os.environ.get(env_name or name)
    if env is not None:
        return env
    return g if g is not None else default


def malformed_reason(f):
    """Why a bank item cannot be mirrored, or None when it is usable."""
    if not isinstance(f, dict):
        return "item is not an object"
    fid = f.get("id")
    if not isinstance(fid, str) or not fid.strip():
        return "missing/invalid id"
    ft = f.get("fact_type")
    if not isinstance(ft, str) or not ft.strip():
        return "missing/invalid fact_type"
    text = f.get("text")
    if not isinstance(text, str) or not text.strip():
        return "missing/invalid text"
    return None


def fact_path(f):
    """Citation-useful path: type and date are visible in every hit. Path is not embedded, so an
    existing chunk only needs its path rewritten (no re-embedding) when this scheme changes."""
    ft = re.sub(r"[^a-z_]+", "", str(f.get("fact_type") or "unknown").lower()) or "unknown"
    d = str(f.get("date") or f.get("mentioned_at") or "")[:10]
    return f"{PATH}/{ft}/{d or 'unknown'}"


def _slug(value, default="unknown"):
    return re.sub(r"[^a-z_]+", "", str(value or default).lower()) or default


def fact_path_norm(source, f):
    """Chunk path for a normalised fact."""
    d = str(f.get("date") or "")[:10] or "unknown"
    if source == "hindsight":
        return f"{PATH}/{_slug(f.get('ftype'))}/{d}"
    return f"FACTS/honcho/{_slug(f.get('ftype'))}/{d}"


def fact_text(f):
    return f"[{f['ftype']}] {f['text']}"


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _doc_value(f):
    doc = f.get("doc")
    return None if doc is None else str(doc)


def _sources_value(f):
    return json.dumps(_as_list(f.get("sources")), ensure_ascii=False)


def dump_facts():
    facts, offset = [], 0
    while True:
        url = f"{HS_URL}/v1/default/banks/{BANK}/memories/list?limit={PAGE}&offset={offset}"
        with urllib.request.urlopen(url, timeout=120) as r:
            page = json.load(r)
        raw = page.get("items", [])
        items = [it for it in raw
                 if not it.get("invalidated_at") and it.get("state", "valid") == "valid"]
        facts.extend(items)
        offset += len(raw)
        if not raw or len(raw) < PAGE:
            return facts
        total = page.get("total")
        if isinstance(total, (int, float)) and total > 0 and offset >= total:
            return facts


def adapter_hindsight(stats=None):
    """Hindsight bank adapter -> normalised facts."""
    raw = dump_facts()
    if stats is not None:
        stats["bank_facts"] = len(raw)
    facts, skipped = [], 0
    for i, f in enumerate(raw):
        reason = malformed_reason(f)
        if reason:
            skipped += 1
            if skipped <= MALFORMED_WARN_LIMIT:
                print(f"sync_facts: skipping malformed bank item #{i}: {reason}", flush=True)
            continue
        meta = f.get("metadata") if isinstance(f.get("metadata"), dict) else {}
        doc = f.get("document_id") or meta.get("session_id")
        facts.append({
            "fid": f["id"],
            "ftype": f["fact_type"],
            "text": f["text"],
            "date": f.get("date") or f.get("mentioned_at") or "",
            "doc": doc,
            "sources": _as_list(f.get("source_memory_ids")),
        })
    if skipped > MALFORMED_WARN_LIMIT:
        print(f"sync_facts: skipped {skipped} malformed bank items "
              f"(showing first {MALFORMED_WARN_LIMIT} warnings)", flush=True)
    if stats is not None:
        stats["skipped_malformed"] = stats.get("skipped_malformed", 0) + skipped
    return facts


def _created_key(value):
    s = str(value or "")
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return (0, dt.timestamp(), s)
    except (ValueError, OverflowError):
        return (1, 0.0, s)


def _peer_set(raw):
    if not raw:
        return set()
    if isinstance(raw, (list, tuple, set)):
        parts = raw
    else:
        parts = str(raw).split(",")
    return {str(x).strip() for x in parts if str(x).strip()}


def adapter_honcho(stats=None):
    """Honcho conclusions adapter -> normalised facts."""
    base = str(cfg("HONCHO_URL") or "http://127.0.0.1:8000").rstrip("/")
    workspace = str(cfg("HONCHO_WORKSPACE") or "").strip()
    if not workspace:
        raise SystemExit("sync_facts: HONCHO_WORKSPACE is not set; cannot sync the honcho source")
    api_key = str(cfg("HONCHO_API_KEY") or "")
    try:
        min_chars = int(cfg("HONCHO_MIN_CHARS", 30))
    except (TypeError, ValueError):
        min_chars = 30
    include_peers = _peer_set(cfg("HONCHO_INCLUDE_PEERS"))
    exclude_peers = _peer_set(cfg("HONCHO_EXCLUDE_PEERS"))
    ws = urllib.parse.quote(workspace, safe="")

    def request(method, path, body=None):
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        url = base + path
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = json.load(r)
        except Exception as e:
            raise SystemExit(f"sync_facts: Honcho request failed ({method} {url}): {e}")
        if not isinstance(payload, dict):
            raise SystemExit(f"sync_facts: Honcho request failed ({method} {url}): reply is not a JSON object")
        return payload

    raw_items, page = [], 1
    while True:
        reply = request("POST", f"/v3/workspaces/{ws}/conclusions/list?page={page}&size=100", body={})
        items = reply.get("items") or []
        if not items:
            break
        raw_items.extend(items)
        try:
            pages = int(reply.get("pages"))
        except (TypeError, ValueError):
            pages = None
        if pages is not None and page >= pages:
            break
        page += 1

    if stats is not None:
        stats["bank_facts"] = len(raw_items)

    peers_cache = {}

    def peers_for(session_id):
        key = str(session_id)
        if key not in peers_cache:
            sid = urllib.parse.quote(key, safe="")
            reply = request("GET", f"/v3/workspaces/{ws}/sessions/{sid}/peers")
            items = reply.get("items") or []
            peers_cache[key] = {
                str(it.get("id")) for it in items
                if isinstance(it, dict) and it.get("id") is not None
            }
        return peers_cache[key]

    grouped, order = {}, []
    skipped_short = skipped_malformed = skipped_filtered = 0
    for item in raw_items:
        if not isinstance(item, dict):
            skipped_malformed += 1
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            skipped_malformed += 1
            continue
        norm = " ".join(content.split())
        if len(norm) < min_chars:
            skipped_short += 1
            continue

        sid = item.get("session_id")
        has_sid = sid is not None and str(sid).strip() != ""
        sid_s = str(sid) if has_sid else ""
        if include_peers and not has_sid:
            skipped_filtered += 1
            continue
        if (include_peers or exclude_peers) and has_sid:
            peers = peers_for(sid_s)
            if exclude_peers and (peers & exclude_peers):  # exclude wins
                skipped_filtered += 1
                continue
            if include_peers and not (peers & include_peers):
                skipped_filtered += 1
                continue

        level = str(item.get("level") or "unknown").strip() or "unknown"
        created = item.get("created_at")
        created_s = "" if created is None else str(created)
        source_ids = _as_list(item.get("source_ids"))

        key = (sid_s, norm)
        if key in grouped:
            g = grouped[key]
            for s in source_ids:
                if s not in g["_seen"]:
                    g["_seen"].add(s)
                    g["sources"].append(s)
            if _created_key(created_s) < _created_key(g["date"]):
                g["date"] = created_s
        else:
            fid = "honcho:" + hashlib.sha1((sid_s + "\n" + norm).encode()).hexdigest()[:16]
            g = {
                "fid": fid,
                "ftype": level,
                "text": norm,
                "date": created_s,
                "doc": sid if has_sid else None,
                "sources": [],
                "_seen": set(),
            }
            for s in source_ids:
                if s not in g["_seen"]:
                    g["_seen"].add(s)
                    g["sources"].append(s)
            grouped[key] = g
            order.append(key)

    if stats is not None:
        stats["skipped_short"] = skipped_short
        stats["skipped_malformed"] = stats.get("skipped_malformed", 0) + skipped_malformed
        stats["skipped_peer"] = skipped_filtered
    return [{
        "fid": grouped[k]["fid"],
        "ftype": grouped[k]["ftype"],
        "text": grouped[k]["text"],
        "date": grouped[k]["date"],
        "doc": grouped[k]["doc"],
        "sources": grouped[k]["sources"],
    } for k in order]


def th(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def delete_chunk(c, rid):
    row = c.execute("SELECT text FROM chunks WHERE id=?", (rid,)).fetchone()
    if row:  # fts is external-content: it must be told the old text to remove it
        c.execute("INSERT INTO fts(fts,rowid,text) VALUES('delete',?,?)", (rid, row[0]))
    for tbl in ("chunks", "vec"):
        c.execute(f"DELETE FROM {tbl} WHERE rowid=?", (rid,))


def ensure_factmap(c):
    """Create/upgrade factmap in place: add src/doc/sources and stamp legacy rows as hindsight."""
    c.execute("CREATE TABLE IF NOT EXISTS factmap"
              "(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT, src TEXT, doc TEXT, sources TEXT)")
    cols = {r[1] for r in c.execute("PRAGMA table_info(factmap)")}
    for col in ("src", "doc", "sources"):
        if col not in cols:
            c.execute(f"ALTER TABLE factmap ADD COLUMN {col} TEXT")
    c.execute("UPDATE factmap SET src='hindsight' WHERE src IS NULL OR src=''")
    c.commit()


def drop_source(source):
    """Delete every chunk and factmap row belonging to one source. Never contacts an API."""
    db_path = os.path.expanduser(DB)
    pathlib.Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    lock = v.writer_lock(db_path, blocking=True)
    try:
        c = v.con(db_path)
        try:
            ensure_factmap(c)
            glob = SOURCE_GLOB[source]
            ids = set()
            for (cid,) in c.execute("SELECT chunk_id FROM factmap WHERE src=? AND chunk_id IS NOT NULL",
                                    (source,)):
                ids.add(cid)
            for (rid,) in c.execute("SELECT id FROM chunks WHERE path GLOB ?"
                                    " AND path NOT IN (SELECT path FROM files)", (glob,)):
                ids.add(rid)
            existing = [rid for rid in sorted(ids)
                        if c.execute("SELECT 1 FROM chunks WHERE id=?", (rid,)).fetchone()]
            for rid in existing:
                delete_chunk(c, rid)
            c.execute("DELETE FROM factmap WHERE src=?", (source,))
            c.commit()
            count = len(existing)
        finally:
            c.close()
    finally:
        lock.close()
    print(count, flush=True)
    return count


def sync(source, stats):
    t0 = time.time()
    facts = adapters()[source](stats)
    db_path = os.path.expanduser(DB)
    pathlib.Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    glob = SOURCE_GLOB[source]
    lock = v.writer_lock(db_path, blocking=True)  # wait for an in-flight index run; never write concurrently
    try:
        c = v.con(db_path)
        try:
            v.check_identity(c)  # never write default-model vectors into an index built with another model
            ensure_factmap(c)
            stats["bank_facts"] = len(facts)
            have = {fid: (cid, h, doc, srcs) for fid, cid, h, doc, srcs
                    in c.execute("SELECT fid, chunk_id, th, doc, sources FROM factmap WHERE src=?", (source,))}

            if not have:  # legacy mirror built without factmap: seed by exact text match, no embedding
                by_text = {}
                for rid, text in c.execute("SELECT id, text FROM chunks WHERE path GLOB ?"
                                           " AND path NOT IN (SELECT path FROM files)", (glob,)):
                    by_text.setdefault(text, rid)
                rows = []
                for f in facts:
                    text = fact_text(f)
                    rid = by_text.get(text)
                    if rid is not None:
                        rows.append((f["fid"], rid, th(text), source,
                                     _doc_value(f), _sources_value(f)))
                c.executemany("INSERT OR IGNORE INTO factmap"
                              "(fid, chunk_id, th, src, doc, sources) VALUES(?,?,?,?,?,?)", rows)
                c.commit()
                have = {fid: (cid, h, doc, srcs) for fid, cid, h, doc, srcs
                        in c.execute("SELECT fid, chunk_id, th, doc, sources FROM factmap WHERE src=?",
                                     (source,))}
                stats["seeded"] = len(rows)
                print(f"seeded factmap from existing chunks: {len(rows)}", flush=True)

            # Safety: an empty or truncated API reply must not look like "every fact was deleted".
            if have and len(facts) < 0.5 * len(have) and os.environ.get("VV_FORCE") != "1":
                raise SystemExit(f"refusing to sync {source}: bank returned {len(facts)} facts but "
                                 f"{len(have)} are mirrored (API error or truncated page?). "
                                 f"VV_FORCE=1 to override.")

            emb = None
            mx = c.execute("SELECT COALESCE(max(n),-1) FROM chunks WHERE path GLOB ?", (glob,)).fetchone()[0] + 1
            cur_paths = {cid: p for cid, p in c.execute("SELECT id, path FROM chunks WHERE path GLOB ?", (glob,))}
            batch_size = max(1, int(os.environ.get("VV_FACT_BATCH", "32")))

            def embedder():
                nonlocal emb
                if emb is None:
                    emb = v.embedder()
                return emb

            def upsert_batch(items):
                """items: (fact, path, text, kind, old_rowid-or-None). One embed call per batch, then write."""
                nonlocal mx
                vecs = list(embedder().embed([text for _, _, text, _, _ in items]))
                if len(vecs) != len(items):
                    raise SystemExit(f"embedder returned {len(vecs)} vectors for {len(items)} facts")
                for (f, path, text, kind, old), vec in zip(items, vecs):
                    if old is not None:
                        delete_chunk(c, old)
                    rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", (path, mx, text)).lastrowid
                    mx += 1
                    c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, text))
                    c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, v.vec_blob(vec)))
                    c.execute("DELETE FROM factmap WHERE fid=? AND src=?", (f["fid"], source))
                    c.execute("INSERT INTO factmap(fid, chunk_id, th, src, doc, sources) VALUES(?,?,?,?,?,?)",
                              (f["fid"], rid, th(text), source, _doc_value(f), _sources_value(f)))
                    stats[kind] += 1
                c.commit()

            seen = set()
            pending = []
            for f in facts:
                fid = f["fid"]
                seen.add(fid)
                path, text = fact_path_norm(source, f), fact_text(f)
                cur = have.get(fid)
                if cur is None:
                    pending.append((f, path, text, "inserted", None))
                elif cur[1] != th(text):
                    pending.append((f, path, text, "updated", cur[0]))
                else:
                    if cur_paths.get(cur[0]) != path:  # same text, richer citation path: no re-embedding
                        c.execute("UPDATE chunks SET path=? WHERE id=?", (path, cur[0]))
                        stats["repathed"] += 1
                    doc, srcs = _doc_value(f), _sources_value(f)
                    if cur[2] != doc or cur[3] != srcs:
                        c.execute("UPDATE factmap SET doc=?, sources=? WHERE fid=? AND src=?",
                                  (doc, srcs, fid, source))
                if len(pending) >= batch_size:
                    upsert_batch(pending)
                    pending = []
            if pending:
                upsert_batch(pending)
            c.commit()

            for fid, (cid, _h, _doc, _srcs) in have.items():
                if fid not in seen:
                    delete_chunk(c, cid)
                    c.execute("DELETE FROM factmap WHERE fid=? AND src=?", (fid, source))
                    stats["deleted"] += 1
            c.commit()

            # sweep orphan chunks (e.g. from the pre-factmap build) not referenced by this source's
            # factmap. Never touch a path the vault indexer owns (`files`): a real page may legitimately
            # live under a similar folder.
            orphans = [r[0] for r in c.execute(
                "SELECT c.id FROM chunks c WHERE c.path GLOB ?"
                " AND NOT EXISTS (SELECT 1 FROM factmap fm WHERE fm.src=? AND fm.chunk_id=c.id)"
                " AND c.path NOT IN (SELECT path FROM files)", (glob, source))]
            for rid in orphans:
                delete_chunk(c, rid)
            stats["orphans_swept"] = len(orphans)
            c.commit()
            stats["db_fact_chunks"] = c.execute(
                "SELECT count(*) FROM chunks c WHERE c.path GLOB ?"
                " AND c.path NOT IN (SELECT path FROM files)", (glob,)).fetchone()[0]
            stats["db_total_chunks"] = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
            stats["source"] = source
            stats["seconds"] = round(time.time() - t0, 1)
            stats["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(os.path.expanduser(STATE), "w") as fh:
                json.dump(stats, fh, indent=1)
            print(json.dumps(stats), flush=True)
        finally:
            c.close()
    finally:
        lock.close()  # release the writer lock before the process ends


def adapters():
    return {"hindsight": adapter_hindsight, "honcho": adapter_honcho}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sync memory facts into the neurovault index")
    parser.add_argument("--source", choices=SOURCES, dest="source", default=None,
                        help="fact source (default: NV_FACT_SOURCE or hindsight)")
    parser.add_argument("--drop", choices=SOURCES, dest="drop", default=None,
                        help="delete all mirrored chunks and factmap rows for one source, then exit")
    if argv is None:
        prog = os.path.basename(sys.argv[0] or "")
        cli = (__name__ == "__main__" or "sync_facts" in prog
               or any(a.startswith(("--source", "--drop")) for a in sys.argv[1:]))
        argv = sys.argv[1:] if cli else []
    args = parser.parse_args(argv)
    if args.drop:
        drop_source(args.drop)
        return 0
    raw_source = args.source if args.source else cfg("FACT_SOURCE", "hindsight", env_name="NV_FACT_SOURCE")
    source = str(raw_source or "hindsight").strip().lower()
    if source not in SOURCES:
        raise SystemExit(f"sync_facts: unknown fact source {source!r} (expected hindsight or honcho)")
    stats = {"bank_facts": 0, "skipped_malformed": 0, "seeded": 0, "inserted": 0,
             "updated": 0, "repathed": 0, "deleted": 0}
    sync(source, stats)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
