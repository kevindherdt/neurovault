"""Public benchmark: synthetic vault, runs anywhere, no private data.

Usage: python bench/public_bench.py [k] [--hard|--para] [--assert]
  (env: VV_RERANKER, VV_WEIGHT_*, ... apply as usual)
Builds a throwaway vault + index in a temp dir, then reports:
  recall@k and precision@k per question kind/set, MRR, update consistency (new value above
  old), freshness (seconds from writing a note to finding it), latency p50/p95, token overhead.
Sets:
  (default)  the 32-question easy set over 140 notes
  --hard     the 31-question hard set (near-duplicate notes, buried facts, table rows)
  --para     all three sets over ~4,150 notes: 4,000 same-domain distractors + the 72
             pure-paraphrase questions from para_set.py (the paraphrase-gap study corpus)
  --nl       the 30-question Dutch/French set over 140 notes, incl. cross-language questions
--assert turns the published thresholds (THRESHOLDS) into a non-zero exit, for CI.
"""
import argparse, os, shutil, statistics, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "neurovault")); sys.path.insert(0, os.path.join(HERE, "public"))

# minimums measured on the engine at main; leave a little room for library drift
THRESHOLDS = {
    "easy": {"k": 5, "total": 32, "update": 4},
    "hard": {"k": 1, "total": 31},
    "para": {"k": 5, "easy": 25, "hard": 27, "para": 47, "update": 4},
    "nl": {"k": 5, "total": 28},  # default English model; NV_PRESET=multilingual answers 30/30
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="public synthetic benchmark")
    ap.add_argument("k", nargs="?", type=int, default=5)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--hard", action="store_true", help="hard set only")
    mode.add_argument("--para", action="store_true", help="distractor corpus + easy/hard/para sets")
    mode.add_argument("--nl", action="store_true", help="Dutch/French set (smoke test for the multilingual preset)")
    ap.add_argument("--assert", dest="assert_", action="store_true", help="exit 1 on a missed threshold")
    ap.add_argument("--distractors", type=int, default=4000, help="with --para (default 4000)")
    a = ap.parse_args(argv)
    K = a.k

    tmp = tempfile.mkdtemp(prefix="nvbench-")
    # keep only the knobs that change ranking; a stray VV_DB would index someone's real vault
    for k in [k for k in os.environ if k.startswith("VV_") and k not in (
            "VV_RERANKER", "VV_RERANK_N", "VV_MODEL", "VV_DIM", "VV_MODE",  # ranking modes under test
            "VV_QPREFIX", "VV_QPREFIX_MAXWORDS", "VV_FACT_WEIGHTS", "VV_PATHCAP", "VV_CRUMB", "VV_CONF") and not k.startswith("VV_WEIGHT")]:
        del os.environ[k]
    os.environ["VV_HOME"] = os.path.join(tmp, "vault")
    os.environ["VV_DB"] = os.path.join(tmp, "index.db")

    import build_vault  # noqa: E402
    import vaultvec as v  # noqa: E402

    def quad(qs):  # question tuples may omit the trailing stale field
        return [tuple(q) if len(q) == 4 else tuple(q) + (None,) for q in qs]

    try:
        if a.nl:  # Dutch/French notes, incl. cross-language questions (Dutch note asked in English)
            import build_vault_nl  # noqa: E402
            build_vault_nl.build(os.environ["VV_HOME"])
            sets = [("nl", quad(build_vault_nl.QUESTIONS))]
            n_notes = len(build_vault_nl.NOTES) + 120
        else:
            build_vault.build(os.environ["VV_HOME"])
            sets = [("easy", quad(build_vault.QUESTIONS))]
            n_notes = len(build_vault.NOTES) + 120
        if a.hard or a.para:
            import hard_set
            for rel, txt in hard_set.NOTES.items():
                p = os.path.join(os.environ["VV_HOME"], rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(txt)
            n_notes += len(hard_set.NOTES)
            sets = [("hard", quad(hard_set.QUESTIONS))]
        if a.para:
            import distractors, para_set
            scored = quad(build_vault.QUESTIONS) + quad(hard_set.QUESTIONS) + quad(para_set.QUESTIONS)
            # a distractor must never contain an answer one of the scored sets expects
            n_notes += distractors.build(os.environ["VV_HOME"], n=a.distractors,
                                         avoid=[q[2] for q in scored])
            sets = [("easy", quad(build_vault.QUESTIONS)), ("hard", quad(hard_set.QUESTIONS)), ("para", quad(para_set.QUESTIONS))]
        orig_qs = {q for _, q, _, _ in quad(hard_set.ORIGINAL_QUESTIONS)} if (a.hard or a.para) else set()

        t0 = time.time(); v.index(); idx_s = time.time() - t0

        by_kind, by_set, lat, toks, mrrs, upd = {}, {}, [], [], [], []
        split = {}
        for setname, QS in sets:
            for kind, q, exp, stale in QS:
                t = time.time(); hits = v.search(q, K, coll="main"); lat.append((time.time() - t) * 1000)
                texts = [h[3].lower() for h in hits]
                rank = next((i for i, x in enumerate(texts) if exp.lower() in x), None)
                hit = rank is not None
                if a.hard or a.nl:  # hard: original 23 vs new items; nl: the cross-language kind
                    s = split.setdefault(kind if a.nl else ("original" if q in orig_qs else "new"), [0, 0])
                    s[0] += hit; s[1] += 1
                prec = sum(exp.lower() in x for x in texts) / max(1, len(texts))
                mrrs.append(1 / (rank + 1) if hit else 0.0)
                toks.append(sum(len(h[3]) for h in hits) / 4)
                r = by_kind.setdefault(kind, [0, 0, 0.0]); r[0] += hit; r[1] += 1; r[2] += prec
                s = by_set.setdefault(setname, [0, 0]); s[0] += hit; s[1] += 1
                if stale:
                    old = next((i for i, x in enumerate(texts) if stale.lower() in x and exp.lower() not in x), None)
                    upd.append(hit and (old is None or rank < old))
                    if not (hit and (old is None or rank < old)):
                        print(f"  UPDATE FAIL: {q!r} new@{rank} old@{old}")
                elif not hit:
                    print(f"  MISS ({setname}/{kind}): {q!r}")

        tot_h = sum(r[0] for r in by_set.values()); tot_n = sum(r[1] for r in by_set.values())
        print(f"index: {idx_s:.1f}s for {n_notes} notes")
        for kd, (h, n, p) in by_kind.items():
            print(f"  {kd:15s} recall@{K} {h}/{n}   precision@{K} {p / n:.2f}")
        print(f"TOTAL recall@{K}: {tot_h}/{tot_n}   MRR {statistics.mean(mrrs):.2f}")
        if a.hard:
            for name in ("original", "new"):
                h, n = split.get(name, (0, 0))
                print(f"  hard {name}: recall@{K} {h}/{n}")
        if a.nl:
            h, n = split.get("cross", (0, 0))
            print(f"  nl cross-language: recall@{K} {h}/{n}")
        if a.para:
            for name, (h, n) in by_set.items():
                print(f"  set {name}: recall@{K} {h}/{n}")
        print(f"update consistency (new above old): {sum(upd)}/{len(upd)}")

        # freshness: write a brand-new note, time incremental index + first successful search
        tok = "zephyrquill4471"
        p = os.path.join(os.environ["VV_HOME"], "Inbox", "new.md"); os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(f"# Fresh\nFresh note about the bicycle shed.\nThe code word for the garage is {tok}.\n")
        t0 = time.time(); v.index()
        found = any(tok in h[3] for h in v.search("what is the code word for the garage", K, coll="main"))
        print(f"freshness: new note searchable after {time.time() - t0:.1f}s ({'found' if found else 'NOT FOUND'})")

        lat.sort()
        print(f"latency p50 {lat[len(lat) // 2]:.0f}ms p95 {lat[int(len(lat) * .95)]:.0f}ms   "
              f"retrieval overhead ~{statistics.mean(toks):.0f} tokens/query (top-{K})")

        if a.assert_:
            sys.exit(0 if check(a, K, by_set, upd) else 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check(a, K, by_set, upd):
    """Compare the run against THRESHOLDS; True when every applicable threshold passes."""
    mode = "para" if a.para else "hard" if a.hard else "nl" if a.nl else "easy"
    th = THRESHOLDS[mode]
    if K != th["k"]:
        print(f"THRESHOLD {mode}: skipped (needs k={th['k']}, ran k={K})")
        return True
    ok = True
    def need(name, got, minimum):
        nonlocal ok
        good = got >= minimum
        ok &= good
        print(f"THRESHOLD {mode} {name}: {got} >= {minimum}  {'ok' if good else 'FAIL'}")
    if "total" in th:
        h, n = by_set.get(mode, (0, 0))
        need(f"recall@{K}", h, th["total"])
    for name in ("easy", "hard", "para"):
        if name in th:
            need(f"{name} recall@{K}", by_set.get(name, (0, 0))[0], th[name])
    if "update" in th:
        need("update consistency", sum(upd), th["update"])
    return ok


if __name__ == "__main__":
    main()
