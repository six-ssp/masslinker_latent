"""Synthetic tests. No real archive, outcome table or model needed."""
from pathlib import Path
import unittest

from masslinker_latent.fm2 import fm2_metadata as m


class MetadataTests(unittest.TestCase):
    def test_assay_registry_takes_priority(self):
        generic = "LC-MS_positive_reverse-phase_metabolite_profiling.txt"
        self.assertEqual(m.assay_kind("MTBLS12058", generic), "lipidomics")
        self.assertEqual(m.assay_kind("MTBLS7776", generic), "lipidomics")
        self.assertEqual(m.assay_kind("MTBLS6039", generic), "metabolomics")
        self.assertEqual(m.assay_kind("MTBLS2542", "a_Lipid_LC-MS_negative"), "lipidomics")
        self.assertEqual(m.assay_kind("MTBLS2542", "a_Metabo_LC-MS_positive"), "metabolomics")
        with self.assertRaises(ValueError):
            m.assay_kind("MTBLS2542", generic)

    def test_declared_file_must_be_unique(self):
        p = Path("NEG_fake.mzML")
        c = {("fake.mzML", 17): ["x"]}
        self.assertEqual(m.local_declaration(p, 17, c), "x")
        with self.assertRaises(ValueError):
            m.local_declaration(p, 18, c)
        with self.assertRaises(ValueError):
            m.local_declaration(Path("NEG_extra_fake.mzML"), 17, c)
        c["NEG_fake.mzML", 17] = ["y"]
        with self.assertRaises(ValueError):
            m.local_declaration(p, 17, c)

    def test_quarantine_technical_aliases(self):
        self.assertIsNone(m.held_role("MTBLS354", "x001"))
        self.assertEqual(m.held_role("MTBLS354", "xCC001"), "cc")
        self.assertEqual(m.held_role("MTBLS354", "xc001"), "ambiguous_c")
        self.assertIsNone(m.held_role("MTBLS2319", "xc001"))
        self.assertTrue(m.held_role("MTBLS2319", "pooled_QC"))

    def test_no_patient_claim_or_duplicate_inference(self):
        def row(study, sign):
            return m.record(study, sign, "serum", "metabolomics", "synthetic-x",
                            "LC", {"age", "sex"}, "1"*64, "synthetic.mzML")
        a = row("MTBLS2319", "negative")
        self.assertEqual(a["specimen_key"], row("MTBLS2319", "positive")["specimen_key"])
        self.assertNotEqual(a["specimen_key"], row("MTBLS7776", "negative")["specimen_key"])
        self.assertTrue(a["has_age"] and a["has_sex"] and not a["has_gender"])
        self.assertIsNone(a["subject_key"])
        self.assertIsNone(a["repeat_key"])
        self.assertNotIn("synthetic", str(a))
        self.assertNotIn("age", a)

    def test_excluded_study_or_wrong_digest(self):
        study = "MTBLS2319"
        row = m.record(study, "positive", "serum", "metabolomics", "x", "LC", (),
                       "1"*64, "synthetic.mzML")
        for name in m.EXCLUDED:
            with self.assertRaises(ValueError):
                m.scope(name, "sample", "x")
            self.assertFalse(m.verified(row, row, {"1"*64: name}))
        self.assertTrue(m.verified(row, row, {}))
        for k, value in (("path_sha256", "3"*64), ("source_sha256", "2"*64), ("study", "ST001930")):
            self.assertFalse(m.verified(row, row | {k: value}, {}))
