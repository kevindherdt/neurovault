"""Score your own vault: python bench/eval_questions.py questions.json [k] [collection]

questions.json is a list of [kind, question, expected] where `expected` is a substring (or a list
of substrings, any one counts) that must appear in the text of one of the top-k hits.
Uses the index named by VV_DB / VV_HOME exactly like the CLI does; it never indexes.
Searches the default collection (VV_COLL / first configured) unless a collection is passed.
Try the knobs against the same file:  VV_MODE=fts|vec|hybrid   VV_RERANKER=...  VV_STOP=1
"""
import json, os, sys, time, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "neurovault"))
import vaultvec as v  # noqa: E402

qs = json.load(open(sys.argv[1]))
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
COLL = sys.argv[3] if len(sys.argv) > 3 else None
by, lat, mrr = collections.defaultdict(lambda: [0, 0]), [], []
for kind, q, exp in qs:
    es = [x.lower() for x in (exp if isinstance(exp, list) else [exp])]
    t = time.time()
    hits = v.search(q, K, coll=COLL) if COLL else v.search(q, K)
    lat.append((time.time() - t) * 1000)
    rank = next((i for i, h in enumerate(hits, 1) if any(e in h[-1].lower() for e in es)), 0)
    by[kind][0] += bool(rank); by[kind][1] += 1; mrr.append(1 / rank if rank else 0)
for kind, (a, n) in sorted(by.items()):
    print(f"  {kind:<10} recall@{K} {a}/{n}")
lat.sort()
print(f"TOTAL recall@{K}: {sum(a for a, _ in by.values())}/{len(qs)}  MRR {sum(mrr) / len(mrr):.2f}  "
      f"latency p50 {lat[len(lat) // 2]:.0f}ms p95 {lat[int(len(lat) * .95)]:.0f}ms")
