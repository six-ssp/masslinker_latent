"""Small synthetic checks for the local technical registry adapter."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from masslinker_latent.fm2.additional import available, export, metadata, relative


class TestAdditional(unittest.TestCase):
    def row(self, study="ST001849", path="input/x.mzML", **kwargs):
        return metadata(study, path, "a" * 64, "positive", "plasma", "specimen42",
                        subject="volunteer73", **kwargs)

    def test_coverage_only(self):
        self.assertEqual(available({"Additional sample data": {
            "Sex": "F", "Age at Symptom onset (years)": 55,
        }}), (False, True, False))
        self.assertEqual(available({"Additional sample data": {"Age (years)": "22"},
                                    "Factors": {"Gender": "Male"}}), (True, False, True))
        self.assertEqual(available({"Additional sample data": {"Age (years)": "NaN"}}),
                         (False, False, False))
        serialized = json.dumps(self.row())
        for token in ("specimen42", "volunteer73", "input/", "x.mzML"):
            self.assertNotIn(token, serialized)

    def test_pair_scoping(self):
        first = self.row()
        second = self.row(path="input/y.mzML", omics="lipidomics")
        third = self.row(study="ST000292", repeated=True)
        self.assertEqual(first["specimen_key"], second["specimen_key"])
        self.assertNotEqual(first["method_key"], second["method_key"])
        self.assertNotEqual(first["subject_key"], third["subject_key"])
        self.assertEqual(len(third["repeat_key"]), 64)
        self.assertIsNone(first["repeat_key"])

    def test_reject(self):
        for kwargs in (dict(study="ST004767"), dict(path="ST004767/aliased.mzML"),
                       dict(omics="unknown")):
            with self.assertRaises(ValueError):
                self.row(**kwargs)
        self.assertEqual(relative("/mount/data/audit/x.mzML"), Path("data/audit/x.mzML"))
        with self.assertRaises(ValueError):
            relative("/mount/data/audit/../x.mzML")
        with TemporaryDirectory() as root:
            path = Path(root) / "metadata.jsonl"
            with self.assertRaises(ValueError):
                export(path, [self.row(), self.row(path="copy.mzML")], 2)
            self.assertFalse(path.exists())
            export(path, [self.row()], 1)
            self.assertEqual(json.loads(path.read_bytes()), self.row())


if __name__ == "__main__":
    unittest.main()
