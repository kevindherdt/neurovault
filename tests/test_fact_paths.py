"""Provider-neutral fact paths: legacy HINDSIGHT/facts mirrors and FACTS/<source>/... chunks
are weighted, typed and classified the same way by the engine and the anatomy helper."""
import importlib.util
import os
import pathlib
import shutil
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "neurovault" / "vaultvec.py"


def load(name, **env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, ENGINE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return mod


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def engine(self, name, db=None, **env):
        e = {"VV_HOME": str(self.tmp / "vault"), "VV_DB": str(db or self.tmp / "index.db")}
        e.update(env)
        return load(name, **e)


class IsFact(TempDirCase):
    def test_constants(self):
        m = self.engine("vv_fp_const")
        self.assertEqual(m.FACT_PATH, "HINDSIGHT/facts")
        self.assertEqual(m.FACT_PREFIXES, ("HINDSIGHT/facts", "FACTS/"))

    def test_positives(self):
        m = self.engine("vv_fp_pos")
        for path in (
            "HINDSIGHT/facts",
            "HINDSIGHT/facts/observation/2026-12-18",
            "HINDSIGHT/facts/world/2026-12-18",
            "FACTS/honcho/explicit/2026-12-18",
            "FACTS/hindsight/observation/2026-12-18",
        ):
            self.assertTrue(m.is_fact(path), path)

    def test_negatives(self):
        m = self.engine("vv_fp_neg")
        for path in (
            "Projects/FACTS",
            "Projects/FACTS.md",
            "Projects/FACTS/notes.md",
            "Notes/archive/FACTS/2026-12-18.md",
            "hindsight/facts/2026-12-18",
            "hindsight/facts",
            "HINDSIGHT/facts.md",
            "FACTS",
        ):
            self.assertFalse(m.is_fact(path), path)


class FactType(TempDirCase):
    def test_hindsight_layout_kept(self):
        m = self.engine("vv_ft_hs")
        self.assertEqual(m.fact_type("HINDSIGHT/facts/observation/2026-12-09", "no header"), "observation")
        self.assertEqual(m.fact_type("HINDSIGHT/facts/world/2026-12-09", "[experience] x"), "world")
        self.assertEqual(m.fact_type("HINDSIGHT/facts", "[experience] something happened"), "experience")
        self.assertEqual(m.fact_type("HINDSIGHT/facts", "no header at all"), "")

    def test_facts_source_layout(self):
        m = self.engine("vv_ft_fp")
        self.assertEqual(m.fact_type("FACTS/honcho/explicit/2026-12-18", "no header"), "explicit")
        self.assertEqual(m.fact_type("FACTS/honcho/world/2026-12-18", "[experience] x"), "world")
        self.assertEqual(m.fact_type("FACTS/honcho", "[observation] fallback"), "observation")
        self.assertEqual(m.fact_type("FACTS/honcho", "no header at all"), "")


class FactWeighting(TempDirCase):
    def test_facts_from_any_provider_weighted_like_hindsight(self):
        # Fresh databases with identical content except for the path; the query word appears
        # in neither path, so the title/path boost cannot skew the comparison.
        scores = {}
        for i, path in enumerate((
            "HINDSIGHT/facts/observation/2026-12-18",
            "FACTS/honcho/explicit/2026-12-18",
            "Projects/note.md",
        )):
            eng = self.engine(f"vv_fw_{i}", db=self.tmp / f"{i}.db", VV_WEIGHT_FACTS="0.4")
            qv = [1.0] + [0.0] * (eng.DIM - 1)
            text = "quux"
            c = eng.con()
            try:
                rid = c.execute("INSERT INTO chunks(path,n,text) VALUES(?,?,?)", (path, 0, text)).lastrowid
                c.execute("INSERT INTO fts(rowid,text) VALUES(?,?)", (rid, text))
                c.execute("INSERT INTO vec(rowid,embedding) VALUES(?,?)", (rid, eng.vec_blob(qv)))
                c.commit()
            finally:
                c.close()

            class FakeEmb:
                def embed(self, texts):
                    for _ in texts:
                        yield list(qv)

            eng._EMB = FakeEmb()
            hits = eng.search("quux", k=5)
            self.assertEqual([p for _, p, _, _ in hits], [path])
            scores[path] = hits[0][0]
        hs = scores["HINDSIGHT/facts/observation/2026-12-18"]
        fp = scores["FACTS/honcho/explicit/2026-12-18"]
        note = scores["Projects/note.md"]
        self.assertAlmostEqual(hs, fp, places=12)
        self.assertLess(hs, note)
        self.assertAlmostEqual(hs / note, 0.4, places=12)


class AnatomyPrefix(unittest.TestCase):
    def test_chunk_kind_both_prefixes(self):
        spec = importlib.util.spec_from_file_location("anatomy_fp", ROOT / "bench" / "anatomy.py")
        a = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(a)
        self.assertEqual(a.chunk_kind("FACTS/honcho/explicit/2026-12-18", "Memories/hindsight/", "Sessions/"), "fact")
        self.assertEqual(a.chunk_kind("HINDSIGHT/facts/world/2026-01-01", "Memories/hindsight/", "Sessions/"), "fact")
        self.assertEqual(a.chunk_kind("Projects/FACTS/notes.md", "Memories/hindsight/", "Sessions/"), "note")
        self.assertEqual(a.chunk_kind("hindsight/facts/x.md", "Memories/hindsight/", "Sessions/"), "note")


if __name__ == "__main__":
    unittest.main()
