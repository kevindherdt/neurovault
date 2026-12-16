"""Ranking knobs: query instruction prefix, per-fact-type weights, the per-note top-k cap and the
confidence signal a caller uses to decide whether to escalate.

Run with the fastembed venv python: env -u PYTHONPATH -u VIRTUAL_ENV <venv>/bin/python -m unittest discover tests
"""
import importlib.util, os, pathlib, shutil, sqlite3, sys, tempfile, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "neurovault" / "vaultvec.py"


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


def make_vault(tmp, extra_fact_chunks=0):
    """One note that repeats 'zebra' in five chunks (so a per-note cap has something to drop),
    four single-chunk notes, and optionally several Hindsight-mirror chunks that share one path."""
    vault = tmp / "vault"
    (vault / "Projects").mkdir(parents=True)
    long_body = "\n\n".join(f"zebra paragraph {i} " + "padding words here " * 60 for i in range(5))
    (vault / "Projects" / "zebra.md").write_text("# Zebra\n\n" + long_body + "\n")
    for i, name in enumerate(("alpha", "beta", "gamma", "delta")):
        (vault / "Projects" / f"{name}.md").write_text(
            f"# {name.title()}\n\nzebra the zebra reference in {name} number {i}\n")
    if extra_fact_chunks:
        fact_dir = vault / "HINDSIGHT" / "facts" / "observation"
        fact_dir.mkdir(parents=True)
        for i in range(extra_fact_chunks):
            (fact_dir / f"2026-12-0{i + 1}.md").write_text(f"[observation] zebra fact number {i}\n")
    return vault


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.db = self.tmp / "index.db"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def engine(self, name, vault=None, **env):
        e = {"VV_HOME": str(vault or self.tmp / "vault"), "VV_DB": str(self.db)}
        e.update(env)
        return load(name, **e)

    def index(self, vault=None, **env):
        eng = self.engine("vv_idx", vault=vault, **env)
        eng.index()
        return eng


class QueryPrefix(Base):
    def test_prefix_applies_to_every_query_by_default(self):
        m = self.engine("vv_q1", VV_QPREFIX="Represent this: ")
        self.assertEqual(m.qprefix("how do ports work"), "Represent this: how do ports work")

    def test_prefix_can_be_limited_to_short_questions(self):
        m = self.engine("vv_q2", VV_QPREFIX="Represent this: ", VV_QPREFIX_MAXWORDS="4")
        self.assertEqual(m.qprefix("how are the ports"), "Represent this: how are the ports")  # 4 words
        self.assertEqual(m.qprefix("how are the ports and what listens on them"), "how are the ports and what listens on them")

    def test_no_prefix_leaves_the_query_alone(self):
        m = self.engine("vv_q3")
        self.assertEqual(m.qprefix("  plain query "), "  plain query ")


class FactType(Base):
    def test_type_from_citation_path(self):
        m = self.engine("vv_t1")
        self.assertEqual(m.fact_type("HINDSIGHT/facts/observation/2026-12-09", "no header"), "observation")
        self.assertEqual(m.fact_type("HINDSIGHT/facts/world/2026-12-09", "[experience] x"), "world")

    def test_type_falls_back_to_the_text_header(self):
        m = self.engine("vv_t2")
        self.assertEqual(m.fact_type("HINDSIGHT/facts", "[experience] something happened"), "experience")
        self.assertEqual(m.fact_type("HINDSIGHT/facts", "no header at all"), "")

    def test_weights_are_read_and_bad_values_ignored(self):
        m = self.engine("vv_t3", VV_FACT_WEIGHTS="observation=0.25, experience=0.5,bogus=nan")
        self.assertEqual(m.FACT_TYPE_W, {"observation": 0.25, "experience": 0.5})

    def test_type_weights_apply_only_to_that_type(self):
        vault = make_vault(self.tmp, extra_fact_chunks=2)
        self.index(vault, VV_WEIGHT_FACTS="1")
        plain = self.engine("vv_t4a")
        down = self.engine("vv_t4b", VV_FACT_WEIGHTS="observation=0.01")
        hits_plain = plain.search("zebra fact", k=8)
        hits_down = down.search("zebra fact", k=8)
        s_plain = {p: s for s, p, _, _ in hits_plain if p.startswith("HINDSIGHT")}
        s_down = {p: s for s, p, _, _ in hits_down if p.startswith("HINDSIGHT")}
        self.assertTrue(s_plain, "fact chunks should be findable")
        for p, s in s_down.items():
            self.assertAlmostEqual(s, s_plain[p] * 0.01, places=4)


class PathCap(Base):
    def test_cap_still_returns_k_distinct_notes(self):
        vault = make_vault(self.tmp)
        self.index(vault)
        capped = self.engine("vv_c1", VV_PATHCAP="1")
        hits = capped.search("zebra", k=3)
        paths = [p for _, p, _, _ in hits]
        self.assertEqual(len(paths), 3, paths)  # the cap must not shrink k
        self.assertEqual(len(set(paths)), 3, paths)  # one chunk per note

    def test_cap_exempts_hindsight_mirror_chunks(self):
        vault = make_vault(self.tmp, extra_fact_chunks=3)
        self.index(vault, VV_WEIGHT_FACTS="40")  # force the mirror chunks above the notes
        capped = self.engine("vv_c2", VV_PATHCAP="1", VV_WEIGHT_FACTS="40")
        paths = [p for _, p, _, _ in capped.search("zebra fact", k=3)]
        self.assertGreaterEqual(sum(p.startswith("HINDSIGHT") for p in paths), 2, paths)

    def test_cap_off_by_default(self):
        vault = make_vault(self.tmp)
        self.index(vault)
        plain = self.engine("vv_c3")
        self.assertEqual(plain.PATHCAP, 0)
        self.assertTrue(any(p == "Projects/zebra.md" for _, p, _, _ in plain.search("zebra", k=3)))


class Confidence(Base):
    def test_meta_is_normalised(self):
        vault = make_vault(self.tmp)
        self.index(vault)
        eng = self.engine("vv_m1")
        meta = {}
        hits = eng.search("zebra", k=5, meta=meta)
        self.assertTrue(hits)
        self.assertGreater(meta["conf"], 0.0)
        self.assertLessEqual(meta["conf"], 1.0)
        self.assertGreaterEqual(meta["gap"], 0.0)
        self.assertLessEqual(meta["gap"], 1.0)

    def test_reply_line_can_be_hidden(self):
        vault = make_vault(self.tmp)
        self.index(vault)
        on = self.engine("vv_m2")
        off = self.engine("vv_m3", VV_CONF="0")
        self.assertTrue(on.request({"q": "zebra", "k": 2}).startswith("# confidence "))
        self.assertFalse(off.request({"q": "zebra", "k": 2}).startswith("# confidence "))

    def test_single_list_mode_normalises_to_its_own_best(self):
        """VV_MODE=fts runs one list, so a rank-1 hit is a perfect score for that mode (conf 1.0).
        The old 2/RRF_K normaliser capped every one-list query at 0.5 and mis-flagged them."""
        vault = make_vault(self.tmp)
        self.index(vault)
        eng = self.engine("vv_m4")
        meta = {}
        old = os.environ.get("VV_MODE")
        os.environ["VV_MODE"] = "fts"  # _rank reads the mode per call, not per import
        try:
            eng.search("paragraph", k=5, meta=meta)  # body word only: no title/path boost
        finally:
            if old is None: os.environ.pop("VV_MODE", None)
            else: os.environ["VV_MODE"] = old
        self.assertAlmostEqual(meta["top"], 1.0 / eng.RRF_K, places=6)
        self.assertAlmostEqual(meta["conf"], 1.0, places=6)

    def test_hybrid_zero_fts_matches_votes_only_the_non_empty_list(self):
        """A hybrid query with no FTS rows but one vector hit has one voting list, not two.
        The old code appended the empty FTS list too, capping a rank-1 hit at conf 0.5."""
        eng = self.engine("vv_m_half")
        c = eng.con(str(self.db))
        cur = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        ("Projects/vec.md", 0, "unrelated body"))
        rid = cur.lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, "unrelated body"))
        c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)",
                  (rid, eng.vec_blob([0.1] * eng.DIM)))
        c.commit()
        c.close()

        class FakeEmb:
            def embed(self, texts):
                for _ in texts:
                    yield [0.1] * eng.DIM

        eng._EMB = FakeEmb()
        old = os.environ.get("VV_MODE")
        os.environ["VV_MODE"] = "hybrid"
        try:
            meta = {}
            hits = eng.search("zzzz", k=5, meta=meta)
        finally:
            if old is None: os.environ.pop("VV_MODE", None)
            else: os.environ["VV_MODE"] = old
        self.assertEqual([p for _, p, _, _ in hits], ["Projects/vec.md"])
        self.assertAlmostEqual(meta["top"], 1.0 / eng.RRF_K, places=6)
        self.assertAlmostEqual(meta["conf"], 1.0, places=6)

    def test_reranker_does_not_change_the_fused_confidence(self):
        """conf/gap are the fusion scores of the returned hits; a reordering must not move them."""
        vault = make_vault(self.tmp)
        self.index(vault)
        plain = self.engine("vv_m5")
        m0 = {}
        plain_hits = plain.search("zebra", k=5, meta=m0)
        fake = self.engine("vv_m6")
        fake.RERANK_MODEL, fake.RERANK_N = "fake", 10
        fake._rerank = lambda q, hits, c: list(reversed(hits))  # cheapest possible "reranker"
        m1 = {}
        fake_hits = fake.search("zebra", k=5, meta=m1)
        self.assertEqual(m0["conf"], m1["conf"])
        self.assertEqual(m0["gap"], m1["gap"])
        self.assertNotEqual([h[1] for h in plain_hits], [h[1] for h in fake_hits])  # it did reorder


class SearchPool(Base):
    def test_k_larger_than_pool_is_not_truncated(self):
        eng = self.engine("vv_pool")
        c = eng.con(str(self.db))
        for i in range(60):
            cur = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                            (f"Notes/{i:02d}.md", 0, f"zebra chunk {i}"))
            rid = cur.lastrowid
            c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, f"zebra chunk {i}"))
        c.commit()
        c.close()
        old = os.environ.get("VV_MODE")
        os.environ["VV_MODE"] = "fts"
        try:
            hits = eng.search("zebra", 50)
        finally:
            if old is None: os.environ.pop("VV_MODE", None)
            else: os.environ["VV_MODE"] = old
        self.assertEqual(len(hits), 50)


class HalfLife(Base):
    def test_unparseable_log_date_does_not_crash_search(self):
        eng = self.engine("vv_half", VV_HALF_LIFE="30")
        c = eng.con(str(self.db))
        cur = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)",
                        ("Sessions/2026-99-99.md", 0, "zebra session log"))
        rid = cur.lastrowid
        c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, "zebra session log"))
        c.commit()
        c.close()
        old = os.environ.get("VV_MODE")
        os.environ["VV_MODE"] = "fts"
        try:
            hits = eng.search("zebra", k=5)
        finally:
            if old is None: os.environ.pop("VV_MODE", None)
            else: os.environ["VV_MODE"] = old
        self.assertEqual([p for _, p, _, _ in hits], ["Sessions/2026-99-99.md"])


class TieBreak(Base):
    def test_equal_scores_keep_vector_rank_order(self):
        """search() sorts the fused score dict by value only; equal scores must keep _rank's order."""
        vault = make_vault(self.tmp)
        self.index(vault)
        eng = self.engine("vv_k1")
        c = eng.con(eng.coll_db(eng.default_coll()), ro=True)
        ranked, score, nlists = eng._rank(c, "zebra", 40)
        self.assertEqual(nlists, 2)
        self.assertEqual(sorted(score, key=score.get, reverse=True), ranked)  # search's exact expression

    def test_search_takes_equal_score_ties_from_the_dict_order(self):
        """The root cause of the hard-set regression: search sorts by score only, so equal scores
        fall back to dict insertion order. _rank must therefore hand it a dict in tie-break order."""
        vault = make_vault(self.tmp)
        self.index(vault)
        eng = self.engine("vv_k2")
        c = eng.con(eng.coll_db(eng.default_coll()), ro=True)
        ids = {p: i for i, p in c.execute("SELECT id, path FROM chunks")}
        c.close()
        a, b = ids["Projects/alpha.md"], ids["Projects/beta.md"]
        eng._rank = lambda _c, _q, _n: ([a, b], {b: 1.0, a: 1.0}, 2)
        self.assertEqual([h[1] for h in eng.search("zebra", k=2)], ["Projects/beta.md", "Projects/alpha.md"])


if __name__ == "__main__":
    unittest.main()
