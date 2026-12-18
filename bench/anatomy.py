"""Miss-anatomy report for the private benchmark question sets.

Usage: python bench/anatomy.py [db] [--depth 200] [--coll COLL]

For every private question it prints only aggregate tables (never question or
answer text):
  * fused-list rank buckets per set at --depth (default 200),
  * for misses at k=5, the rank bucket of the answer in the BM25-only and
    vector-only rankings,
  * chunk kind (note / session / hs-export / fact) of the first answering chunk.

Importing this module only defines helpers; it does not read bench/private or
open any database. All I/O happens inside main().
"""
import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["heldout", "eval", "eval_hs", "fresh60"]
BUCKETS = ["1", "2-5", "6-10", "11-40", "41-200", ">200"]


def bucket(rank):
    """Map a 0-based hit index (None = not found) to a rank bucket label."""
    if rank is None or rank >= 200:
        return ">200"
    if rank <= 0:
        return "1"
    if rank <= 4:
        return "2-5"
    if rank <= 9:
        return "6-10"
    if rank <= 39:
        return "11-40"
    return "41-200"


def first_rank(expected, hits):
    """0-based index of the first hit whose text contains any expected string
    (case-insensitively), or None. *expected* may be a string or a list of strings.
    Hits are tuples whose last element is the chunk text."""
    if isinstance(expected, str):
        wanted = [expected.lower()]
    else:
        wanted = [str(x).lower() for x in expected]
    for i, hit in enumerate(hits):
        text = hit[-1]
        if not isinstance(text, str):
            text = str(text)
        low = text.lower()
        if any(w in low for w in wanted):
            return i
    return None


FACT_PREFIXES = ("HINDSIGHT/facts", "FACTS/")


def is_fact(path):
    """Same rule as vaultvec.is_fact: legacy Hindsight or provider-neutral FACTS/ paths."""
    for pre in FACT_PREFIXES:
        if path == pre or path.startswith(pre if pre.endswith("/") else pre + "/"):
            return True
    return False


def chunk_kind(path, hs_prefix, sess_prefix):
    """Classify a chunk path as fact / hs-export / session / note."""
    if is_fact(path):
        return "fact"
    if path.startswith(hs_prefix):
        return "hs-export"
    if path.startswith(sess_prefix):
        return "session"
    return "note"


def _load(name):
    with open(os.path.join(ROOT, "bench", "private", name + ".json")) as fh:
        return json.load(fh)


def _single_list(c, v, q, depth, mode):
    """Rank one query with VV_MODE=mode, restore the env, hydrate ids to hits."""
    saved = os.environ.get("VV_MODE")
    os.environ["VV_MODE"] = mode
    try:
        ids = v._rank(c, q, depth)[0]
    finally:
        if saved is None:
            os.environ.pop("VV_MODE", None)
        else:
            os.environ["VV_MODE"] = saved
    rows = v.chunk_rows(c, ids)
    # Tuple shape whose last element is the text, like v.search hits.
    return [rows[rid] for rid in ids if rid in rows]


def _bucket_table(title, counts):
    print(title)
    width = max([len("set")] + [len(n) for n in counts])
    print(f"{'set':<{width}}  " + "  ".join(f"{b:>7}" for b in BUCKETS))
    for name in counts:
        row = counts[name]
        print(f"{name:<{width}}  " + "  ".join(f"{row.get(b, 0):>7}" for b in BUCKETS))


def _kind_table(title, kinds, kind_names):
    print(title)
    width = max([len("set")] + [len(n) for n in kinds])
    print(f"{'set':<{width}}  " + "  ".join(f"{k:>9}" for k in kind_names))
    for name in kinds:
        row = kinds[name]
        print(f"{name:<{width}}  " + "  ".join(f"{row.get(k, 0):>9}" for k in kind_names))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print aggregate miss anatomy for private bench sets.")
    ap.add_argument("db", nargs="?", help="index DB to analyze (default: VV_DB or the live DB)")
    ap.add_argument("--depth", type=int, default=200, help="fused pool depth (default 200)")
    ap.add_argument("--coll", default=os.environ.get("VV_COLL", "main"))
    a = ap.parse_args(argv)

    db = a.db or os.environ.get("VV_DB") or os.path.expanduser("~/.neurovault/index.db")
    os.environ["VV_DB"] = db
    sys.path.insert(0, os.path.join(ROOT, "neurovault"))
    import vaultvec as v  # noqa: E402

    depth = max(5, a.depth)
    hs_prefix = getattr(v, "HS", "Memories/hindsight/")
    sess_prefix = getattr(v, "SESS", "Sessions/")
    kind_names = ["note", "session", "hs-export", "fact"]

    fused_counts = collections.OrderedDict()
    bm25_counts = collections.OrderedDict()
    vec_counts = collections.OrderedDict()
    kind_counts = collections.OrderedDict()

    c = v.con(v.DB, ro=True)
    try:
        for name in SETS:
            qs = _load(name)
            fused_counts[name] = collections.Counter()
            bm25_counts[name] = collections.Counter()
            vec_counts[name] = collections.Counter()
            kind_counts[name] = collections.Counter()
            for _typ, q, exp in qs:
                fused = v.search(q, depth, pool=depth, rerank=False, coll=a.coll)
                idx = first_rank(exp, fused)
                fused_counts[name][bucket(idx)] += 1
                if idx is not None:
                    kind_counts[name][chunk_kind(fused[idx][1], hs_prefix, sess_prefix)] += 1
                if first_rank(exp, fused[:5]) is None:
                    fts_hits = _single_list(c, v, q, depth, "fts")
                    vec_hits = _single_list(c, v, q, depth, "vec")
                    bm25_counts[name][bucket(first_rank(exp, fts_hits))] += 1
                    vec_counts[name][bucket(first_rank(exp, vec_hits))] += 1
    finally:
        c.close()

    _bucket_table(f"fused rank buckets (depth={depth}):", fused_counts)
    _bucket_table("misses at k=5: BM25-only rank buckets:", bm25_counts)
    _bucket_table("misses at k=5: vector-only rank buckets:", vec_counts)
    _kind_table("first answering chunk kind (fused):", kind_counts, kind_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
