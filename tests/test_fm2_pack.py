import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from masslinker_latent.fm2 import pack
from masslinker_latent.fm2.workers import key, validate


class Corpus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.denied = {k: {key("blocked")} for k in ("files", "areas", "identities")}
        self.records = [self.stub(i) for i in range(6)]

    def stub(self, i):
        sign = pack.SIGN[i%2]
        row = dict(study=f"ST99{i//2:04d}", medium="serum", omics="metabolomics",
                   specimen_key=key(f"sample{i//2}"), subject_key=key(f"person{i//2}"),
                   method_key=key("method"), path_sha256=key(f"path{i}"),
                   source_sha256=key(f"file{i}"), polarity=sign, has_sex=True, has_age=False,
                   has_gender=False, untargeted_human_lcms=True, extra="private")
        a = np.zeros(8192)
        a[200:400] = np.arange(1, 201) + i
        q = dict(active=60, scans=61, bins=200, stable=200, tic=float(a.sum()),
                 dominant=float(a.max()/a.sum()), region=0., mz05=105., mz50=150., mz95=195.,
                 functions=[0], reasons=[])
        meta = dict(sha256=row["source_sha256"], by_sign={sign: q})
        np.savez_compressed(self.tmp/(row["path_sha256"]+".npz"), meta=json.dumps(meta), **{sign: a})
        return row

    def test_seal(self):
        rows, result = pack.assemble(self.records+[self.records[0]], self.tmp, self.denied)
        self.assertEqual(result["excluded"]["metabolomics"]["duplicate"], 1)
        self.assertEqual(result["all"]["linkage"]["specimen_key"]["dual"], 3)
        self.assertEqual(result["all"]["linkage"]["subject_key"]["within_omics_pairs"], 3)
        dest = self.tmp/"out"
        sha = pack.write(dest, rows, result, {})
        dest.chmod(0o700)
        self.assertEqual(pack.verify(dest, sha), (4, 2))
        self.assertNotIn("private", (dest/"train.jsonl").read_text())
        (dest/"train.jsonl").chmod(0o600)
        (dest/"train.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "artifact_sha"):
            pack.verify(dest, sha)

    def test_exclusion_and_conflict(self):
        for study in pack.EXCLUDED:
            with self.assertRaises(ValueError):
                validate(dict(study=study.lower(), path="ok"))
        with self.assertRaises(ValueError):
            validate(dict(study="ST993001", path="nested/mtbls14248/entry"))
        for field in ("source_sha256", "subject_key", "specimen_key", "legacy_key"):
            item = dict(self.records[0], **{field: key("blocked")})
            self.assertIsNone(pack.join(item, self.tmp, self.denied)[0])
        with self.assertRaisesRegex(ValueError, "raw_sha"):
            pack.join(dict(self.records[0], source_sha256=key("changed")), self.tmp, self.denied)
        with self.assertRaisesRegex(ValueError, "eligibility"):
            pack.join(dict(self.records[0], untargeted_human_lcms=False), self.tmp, self.denied)
        alt = dict(self.records[0], subject_key=key("other"))
        rows, report = pack.assemble([alt, *self.records], self.tmp, self.denied)
        self.assertEqual(report["excluded"]["metabolomics"]["conflicting_identity"], 2)
        self.assertEqual(len(rows), 5)

    def test_ambiguous_cache(self):
        x, _ = pack.join(self.records[0], self.tmp, self.denied)
        with self.assertRaisesRegex(ValueError, "inconsistent_vector"):
            list(pack.unique([x, dict(x, area_sha=key("different"))]))
        (self.tmp/(x["path_sha256"]+".error")).write_text("fail")
        with self.assertRaisesRegex(ValueError, "ambiguous_cache"):
            pack.join(x, self.tmp, self.denied)

    def test_area_and_split(self):
        item, _ = pack.join(self.records[0], self.tmp, self.denied)
        self.denied["areas"].add(item["area_sha"])
        self.assertEqual(pack.join(self.records[0], self.tmp, self.denied)[1], "excluded_area")
        rows, _ = pack.assemble(self.records, self.tmp, self.denied)
        for row in rows:
            row["subject_key"] = key("impossible.shared")
        with self.assertRaisesRegex(ValueError, "partition_overlap"):
            pack.assign(rows)
        for alias, registered in pack.STUDY_ALIASES.items():
            self.assertEqual(pack.canonical(alias), pack.canonical(registered))

    def test_qc_counting_and_pairs(self):
        self.records[1]["polarity"] = "positive"
        rows, report = pack.assemble(self.records, self.tmp, self.denied)
        self.assertEqual(report["excluded"]["metabolomics"]["polarity_mismatch"], 1)
        self.assertEqual(report["all"]["same_method_repeat_pairs"], 0)
        self.assertEqual(len(rows), 5)
        mock = [dict(rows[0], repeat_key=key("repeat")) for _ in range(3)]
        self.assertEqual(pack.summarize(mock)["same_method_repeat_pairs"], 3)
        mock[-1]["method_key"] = key("another-method")
        with self.assertRaisesRegex(ValueError, "bad_repeat"):
            pack.summarize(mock)

    def test_audit_binds_distribution_with_equal_tic_and_split(self):
        rows, _ = pack.assemble(self.records, self.tmp, self.denied)
        original = pack.rows_sha(rows)
        vec = rows[0]["vector"]
        changed = np.roll(vec, 1)
        self.assertAlmostEqual(vec.sum(), changed.sum())
        other = dict(rows[0], area_sha=pack.digest(changed.tobytes()))
        self.assertNotEqual(original, pack.rows_sha([other, *rows[1:]]))
        self.assertNotEqual(original, pack.rows_sha(rows[::-1]))
        rows[0]["split"] = "val" if rows[0]["split"] == "train" else "train"
        self.assertNotEqual(original, pack.rows_sha(rows))
