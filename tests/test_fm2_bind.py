"""Synthetic tests for pretraining eligibility and linkage."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from masslinker_latent.fm2 import bind, pack
from masslinker_latent.fm2.workers import key
from scripts.fm2_inventory import walk
from scripts.fm2_check import closest


class Admission(unittest.TestCase):
    def test_intensity_units(self):
        import numpy as np
        a = np.array([[1., 2., 0.], [3., 0., 4.]])
        self.assertEqual(closest(a, a*3., chunk=1)["near_pairs"], 2)
        self.assertEqual(closest(a, [[0., 1., 0.]])["near_pairs"], 0)
        with self.assertRaisesRegex(ValueError, "invalid_area"):
            closest(a, [[0., 0., 0.]])

    def test_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = sqlite3.connect(":memory:")
            db.execute("create table files(path text primary key, kind text, size integer)")
            p = Path(tmp)
            (p/"fake.mzML").write_bytes(b"<mzML/>")
            (p/"other.mzXML").write_bytes(b"<mzXML/>")
            (p/"alias.mzML").symlink_to(p/"fake.mzML")
            (p/"notes.txt").write_text("not an acquisition")
            got = walk(p, db)
            self.assertEqual(got["matches"], 2)
            self.assertEqual({r[0] for r in db.execute("select kind from files")}, {".mzml", ".mzxml"})
            db.close()

    def test_primary_binding(self):
        h = key("raw")
        record = dict(study="ST000292", source_sha256=h, specimen_key=key("specimen"),
                      path_sha256=key("path"), subject_key=None, polarity="positive",
                      medium="plasma", omics="metabolomics", has_age=True, has_gender=False,
                      has_sex=False, age=45, phenotype="discard", arbitrary="other")
        registered = bind.historic_index([dict(source_sha256=h, source_group="opaque",
                                               study_id="ST000292")])
        approved = bind.bind(record, registered)
        self.assertTrue(approved["has_age"])
        self.assertEqual(approved["legacy_key"], key("opaque"))
        for field in ("phenotype", "age", "arbitrary"):
            self.assertNotIn(field, approved)
        for s in bind.PROTOCOL_PLASMA:
            flagged = bind.bind(dict(record, study=s, medium="serum"), {})
            self.assertTrue(flagged["matrix_conflict"])
            self.assertEqual(flagged["declared_medium"], "serum")
            self.assertEqual(flagged["medium"], "plasma")
        opposite = bind.bind(dict(record, polarity="negative"), registered)
        self.assertIsNone(approved["repeat_key"])
        self.assertIsNone(opposite["repeat_key"])
        with self.assertRaises(ValueError):
            bind.bind(dict(record, study="ST000919"), registered)
        with self.assertRaises(ValueError):
            bind.bind(dict(record, study="MTBLS1839"), {})
        with self.assertRaises(ValueError):
            bind.exclude(registered, set(), set())

    def test_technical_balance_and_aliases(self):
        records = []
        for i in range(10):
            study = ["ST002238", "MTBLS4294"][i] if i < 2 else f"ST99{i:04d}"
            records.append(dict(study=study, medium="serum", omics=pack.ASSAY[i%2],
                                polarity=pack.SIGN[i%2], study_only=key(study)))
        pack.assign(records)
        self.assertEqual(records[0]["split"], records[1]["split"])
        assigned = [row["split"] for row in records]
        for s in ("val", "train"):
            self.assertEqual(set(pack.ASSAY), {x["omics"] for x in records if x["split"] == s})
        pack.assign(records[::-1])
        self.assertEqual(assigned, [row["split"] for row in records])
