"""Nightly sync: Hindsight bank facts -> vaultvec index (path HINDSIGHT/facts).

Incremental: tracks fact-id -> chunk-rowid in a side table `factmap`.
Only new/changed facts are embedded. Deletions in the bank are removed here.
Writes a state JSON next to the DB (health signal: timestamp + counts).

Env: VV_FACT_DB (target index; default VV_DB, then ~/.neurovault/index.db), VV_FACT_BATCH
(facts per embed call, default 32), HS_API_URL, HS_BANK.
Run: python tools/sync_facts.py
"""
import hashlib, json, os, pathlib, re, sqlite3, sys, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "neurovault"))
import vaultvec as v

HS_URL = os.environ.get("HS_API_URL", "http://127.0.0.1:8890")
BANK = os.environ.get("HS_BANK", "hermes")
DB = os.environ.get("VV_FACT_DB") or os.environ.get("VV_DB") or os.path.expanduser("~/.neurovault/index.db")
STATE = os.environ.get("VV_FACT_STATE", DB + ".sync.json")
PATH = "HINDSIGHT/facts"  # prefix; each fact's chunk path is PATH/<type>/<YYYY-MM-DD>
PGLOB = PATH + "*"  # matches both the bare PATH (pre-type-layout rows) and PATH/<type>/<date>;
# GLOB, not LIKE: LIKE is case-insensitive, so it would also match a vault folder named hindsight/facts
PAGE = 1000
MALFORMED_WARN_LIMIT = 10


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


def th(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def delete_chunk(c, rid):
    row = c.execute("SELECT text FROM chunks WHERE id=?", (rid,)).fetchone()
    if row:  # fts is external-content: it must be told the old text to remove it
        c.execute("INSERT INTO fts(fts,rowid,text) VALUES('delete',?,?)", (rid, row[0]))
    for tbl in ("chunks", "vec"):
        c.execute(f"DELETE FROM {tbl} WHERE rowid=?", (rid,))


def main():
    t0 = time.time()
    facts = dump_facts()
    db_path = os.path.expanduser(DB)
    pathlib.Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    lock = v.writer_lock(db_path, blocking=True)  # wait for an in-flight index run; never write concurrently
    c = v.con(db_path)
    v.check_identity(c)  # never write default-model vectors into an index built with another model
    c.execute("CREATE TABLE IF NOT EXISTS factmap(fid TEXT PRIMARY KEY, chunk_id INTEGER, th TEXT)")
    c.commit()
    have = {fid: (cid, h) for fid, cid, h in c.execute("SELECT fid, chunk_id, th FROM factmap")}
    stats = {"bank_facts": len(facts), "skipped_malformed": 0, "seeded": 0, "inserted": 0,
             "updated": 0, "repathed": 0, "deleted": 0}
    valid = []
    for i, f in enumerate(facts):
        reason = malformed_reason(f)
        if reason:
            stats["skipped_malformed"] += 1
            if stats["skipped_malformed"] <= MALFORMED_WARN_LIMIT:
                print(f"sync_facts: skipping malformed bank item #{i}: {reason}", flush=True)
            continue
        valid.append((f["id"], f["fact_type"], f["text"], f))
    if stats["skipped_malformed"] > MALFORMED_WARN_LIMIT:
        print(f"sync_facts: skipped {stats['skipped_malformed']} malformed bank items "
              f"(showing first {MALFORMED_WARN_LIMIT} warnings)", flush=True)

    if not have:  # legacy mirror built without factmap: seed by exact text match, no embedding
        by_text = {}
        for rid, text in c.execute("SELECT id, text FROM chunks WHERE path GLOB ?"
                                   " AND path NOT IN (SELECT path FROM files)", (PGLOB,)):
            by_text.setdefault(text, rid)
        rows = []
        for fid, ft, raw, f in valid:
            text = f"[{ft}] {raw}"
            rid = by_text.get(text)
            if rid is not None:
                rows.append((fid, rid, th(text)))
        c.executemany("INSERT OR IGNORE INTO factmap(fid, chunk_id, th) VALUES(?,?,?)", rows)
        c.commit()
        have = {fid: (cid, h) for fid, cid, h in c.execute("SELECT fid, chunk_id, th FROM factmap")}
        stats["seeded"] = len(rows)
        print(f"seeded factmap from existing chunks: {len(rows)}", flush=True)

    # Safety: an empty or truncated API reply must not look like "every fact was deleted".
    if have and len(facts) < 0.5 * len(have) and os.environ.get("VV_FORCE") != "1":
        raise SystemExit(f"refusing to sync: bank returned {len(facts)} facts but {len(have)} are mirrored "
                         f"(API error or truncated page?). VV_FORCE=1 to override.")

    emb = None
    mx = c.execute("SELECT COALESCE(max(n),-1) FROM chunks WHERE path GLOB ?", (PGLOB,)).fetchone()[0] + 1
    cur_paths = {cid: p for cid, p in c.execute("SELECT id, path FROM chunks WHERE path GLOB ?", (PGLOB,))}
    batch_size = max(1, int(os.environ.get("VV_FACT_BATCH", "32")))

    def embedder():
        nonlocal emb
        if emb is None:
            emb = v.embedder()
        return emb

    def upsert_batch(items):
        """items: (fid, path, text, kind, old_rowid-or-None). One embed call per batch, then write."""
        nonlocal mx
        vecs = list(embedder().embed([text for _, _, text, _, _ in items]))
        if len(vecs) != len(items):
            raise SystemExit(f"embedder returned {len(vecs)} vectors for {len(items)} facts")
        for (fid, path, text, kind, old), vec in zip(items, vecs):
            if old is not None: delete_chunk(c, old)
            rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", (path, mx, text)).lastrowid
            mx += 1
            c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, text))
            c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, v.vec_blob(vec)))
            c.execute("INSERT OR REPLACE INTO factmap(fid, chunk_id, th) VALUES(?,?,?)", (fid, rid, th(text)))
            stats[kind] += 1
        c.commit()

    seen = set()
    pending = []
    for fid, ft, raw, f in valid:
        seen.add(fid)
        path, text = fact_path(f), f"[{ft}] {raw}"
        cur = have.get(fid)
        if cur is None:
            pending.append((fid, path, text, "inserted", None))
        elif cur[1] != th(text):
            pending.append((fid, path, text, "updated", cur[0]))
        elif cur_paths.get(cur[0]) != path:  # same text, richer citation path: no re-embedding
            c.execute("UPDATE chunks SET path=? WHERE id=?", (path, cur[0]))
            stats["repathed"] += 1
        if len(pending) >= batch_size:
            upsert_batch(pending); pending = []
    if pending: upsert_batch(pending)
    c.commit()

    for fid, (cid, _h) in have.items():
        if fid not in seen:
            delete_chunk(c, cid)
            c.execute("DELETE FROM factmap WHERE fid=?", (fid,))
            stats["deleted"] += 1
    c.commit()

    # sweep orphan chunks (e.g. from the pre-factmap build) not referenced by factmap. Never touch a
    # path the vault indexer owns (`files`): a real page may legitimately live under a similar folder.
    orphans = [r[0] for r in c.execute(
        "SELECT id FROM chunks WHERE path GLOB ? AND id NOT IN (SELECT chunk_id FROM factmap)"
        " AND path NOT IN (SELECT path FROM files)", (PGLOB,))]
    for rid in orphans:
        delete_chunk(c, rid)
    stats["orphans_swept"] = len(orphans)
    c.commit()
    stats["db_fact_chunks"] = c.execute(
        "SELECT count(*) FROM chunks WHERE path GLOB ? AND path NOT IN (SELECT path FROM files)", (PGLOB,)).fetchone()[0]
    stats["db_total_chunks"] = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
    stats["seconds"] = round(time.time() - t0, 1)
    stats["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(os.path.expanduser(STATE), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats), flush=True)
    lock.close()  # release the writer lock before the process ends


if __name__ == "__main__":
    main()
