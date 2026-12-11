"""Public benchmark: synthetic vault, runs anywhere, no private data.

Usage: python bench/public_bench.py [k]      (env: VV_RERANKER, VV_WEIGHT_*, ... apply as usual)
Builds a throwaway vault + index in a temp dir, then reports:
  recall@k and precision@k per question kind, MRR, update consistency (new value above old),
  freshness (seconds from writing a note to finding it), latency p50/p95, retrieval token overhead.
"""
import os, sys, time, tempfile, shutil, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "neurovault")); sys.path.insert(0, os.path.join(HERE, "public"))
HARD = "--hard" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
K = int(args[0]) if args else 5

tmp = tempfile.mkdtemp(prefix="nvbench-")
for k in [k for k in os.environ if k.startswith("VV_") and k not in ("VV_RERANKER", "VV_RERANK_N", "VV_MODEL", "VV_DIM", "VV_MODE") and not k.startswith("VV_WEIGHT")]:
    del os.environ[k]
os.environ["VV_HOME"] = os.path.join(tmp, "vault")
os.environ["VV_DB"] = os.path.join(tmp, "index.db")

import build_vault  # noqa: E402
import vaultvec as v  # noqa: E402

try:
    build_vault.build(os.environ["VV_HOME"])
    QS = list(build_vault.QUESTIONS)
    if HARD:
        import hard_set
        for rel, txt in hard_set.NOTES.items():
            p = os.path.join(os.environ["VV_HOME"], rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(txt)
        QS = hard_set.QUESTIONS
    t0 = time.time(); v.index(); idx_s = time.time() - t0

    by_kind, lat, toks, mrrs, upd = {}, [], [], [], []
    for kind, q, exp, stale in QS:
        t = time.time(); hits = v.search(q, K, coll="main"); lat.append((time.time() - t) * 1000)
        texts = [h[3].lower() for h in hits]
        rank = next((i for i, x in enumerate(texts) if exp.lower() in x), None)
        hit = rank is not None
        prec = sum(exp.lower() in x for x in texts) / max(1, len(texts))
        mrrs.append(1 / (rank + 1) if hit else 0.0)
        toks.append(sum(len(h[3]) for h in hits) / 4)
        r = by_kind.setdefault(kind, [0, 0, 0.0]); r[0] += hit; r[1] += 1; r[2] += prec
        if stale:
            old = next((i for i, x in enumerate(texts) if stale.lower() in x and exp.lower() not in x), None)
            upd.append(hit and (old is None or rank < old))
            if not (hit and (old is None or rank < old)):
                print(f"  UPDATE FAIL: {q!r} new@{rank} old@{old}")
        elif not hit:
            print(f"  MISS ({kind}): {q!r}")

    tot_h = sum(r[0] for r in by_kind.values()); tot_n = sum(r[1] for r in by_kind.values())
    print(f"index: {idx_s:.1f}s for {len(build_vault.NOTES) + 120} notes")
    for kd, (h, n, p) in by_kind.items():
        print(f"  {kd:7s} recall@{K} {h}/{n}   precision@{K} {p / n:.2f}")
    print(f"TOTAL recall@{K}: {tot_h}/{tot_n}   MRR {statistics.mean(mrrs):.2f}")
    print(f"update consistency (new above old): {sum(upd)}/{len(upd)}")

    # freshness: write a brand-new note, time incremental index + first successful search
    tok = "zephyrquill4471"
    p = os.path.join(os.environ["VV_HOME"], "Inbox", "new.md"); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(f"# Fresh\nThe code word for the garage is {tok}.\n")
    t0 = time.time(); v.index()
    found = any(tok in h[3] for h in v.search("what is the code word for the garage", K, coll="main"))
    print(f"freshness: new note searchable after {time.time() - t0:.1f}s ({'found' if found else 'NOT FOUND'})")

    lat.sort()
    print(f"latency p50 {lat[len(lat) // 2]:.0f}ms p95 {lat[int(len(lat) * .95)]:.0f}ms   "
          f"retrieval overhead ~{statistics.mean(toks):.0f} tokens/query (top-{K})")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
