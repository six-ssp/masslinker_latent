"""Only generated spectra and invented receipt hashes are used here."""
import base64
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from masslinker_latent.fm2.breast_extract import (
    STUDIES, _check_thermo, assemble, digest, extract, validate_roster,
)


def spectrum(level, sign, values):
    def vector(accession, data):
        b = base64.b64encode(np.array(data, "<f8").tobytes()).decode("ascii")
        return (f'<binaryDataArray><cvParam accession="{accession}"/>'
                '<cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/>'
                f'<binary>{b}</binary></binaryDataArray>')

    return (f'<spectrum defaultArrayLength="3"><cvParam accession="MS:1000511" value="{level}"/>'
            f'<cvParam accession="{sign}"/>' + vector("MS:1000514", [40.2, 40.49, 40.5]) +
            vector("MS:1000515", values) + "</spectrum>")


def roster():
    study = [s for s, n in STUDIES.items() for _ in range(n)]
    ids = [sha256(f"fake-{i}".encode()).hexdigest() for i in range(len(study))]
    rows = [dict(study=s, sha256=h) for s, h in zip(study, ids)]
    return rows, ids, study


class TestBreastExtract(unittest.TestCase):
    def test_no_clock_polarity_ms1_and_raw_proof(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "example.mzML"
            p.write_text('<mzML><run><spectrumList count="3">' +
                         spectrum(1, "MS:1000130", [1., 3., 9.]) +
                         spectrum(1, "MS:1000129", [1e3, 1e3, 1e3]) +
                         spectrum(2, "MS:1000130", [1e5, 1e5, 1e5]) +
                         "</spectrumList></run></mzML>")
            row = dict(study="ST003936", path=str(p), sha256=digest(p), size=p.stat().st_size,
                       scans=1, other_polarity=1)
            area, qc = extract(row, scratch=d)
            self.assertEqual(area.shape, (8192,))
            self.assertEqual(area.dtype, np.float64)
            self.assertEqual(area.sum(), 13.)
            np.testing.assert_array_equal(area[80:82], [4., 9.])
            self.assertEqual(qc["other_level"], 1)
            self.assertIn("few_scans", qc["reasons"])
            with self.assertRaisesRegex(ValueError, "historical_scan_count"):
                extract(dict(row, scans=2), scratch=d)
            with self.assertRaisesRegex(ValueError, "digest_mismatch"):
                extract(dict(row, sha256="0" * 64), scratch=d)

    def test_reject_partial_duplicate_or_misbound_roster(self):
        rows, ids, study = roster()
        validate_roster(rows, ids, study)
        with self.assertRaisesRegex(ValueError, "count"):
            validate_roster(rows[:-1], ids, study)
        with self.assertRaisesRegex(ValueError, "cohort_counts"):
            validate_roster(rows, [ids[1]] + ids[1:], study)
        with self.assertRaisesRegex(ValueError, "original_hash"):
            validate_roster(rows[::-1], ids, study)
        with self.assertRaisesRegex(ValueError, "study_mismatch"):
            validate_roster(rows, ids, study[::-1])

    def test_thermo_conversion_check_requires_all_six_matching_arrays(self):
        # Synthetic legacy receipts retain only the first 1,828 negative windows.
        computed = {f"{p}_{k}": np.ones((5, 1831)) for p in ("positive", "negative")
                    for k in ("moments", "signal_state", "scan_fraction")}
        with TemporaryDirectory() as d:
            receipt = Path(d) / "reference.npz"
            np.savez(receipt, **{k: v[:, :1828] if k.startswith("negative_") else v
                                 for k, v in computed.items()})
            row = dict(native_path=receipt, native_sha256=digest(receipt))
            with patch("masslinker_latent.mzml_threshold_sensitivity_v1.inspect",
                       return_value=({}, computed)):
                _check_thermo(None, row, None)
                computed["positive_scan_fraction"][0, -1] = 0.
                with self.assertRaisesRegex(ValueError, "conversion_difference"):
                    _check_thermo(None, row, None)
                del computed["positive_scan_fraction"]
                with self.assertRaisesRegex(ValueError, "reference_schema"):
                    _check_thermo(None, row, None)

    def test_assembly_is_bound_to_original_order_and_area(self):
        rows, ids, study = roster()
        area = np.ones(8192, dtype=np.float64)
        h = sha256(area.tobytes()).hexdigest()
        out = [(area, dict(study=r["study"], original_sha256=r["sha256"],
                           tic=area.sum(), area_sha256=h)) for r in rows]
        packet = assemble(rows, ids, study, out)
        self.assertEqual(set(packet), {"ids", "study", "area"})
        self.assertEqual(packet["area"].shape, (348, 8192))
        np.testing.assert_array_equal(packet["ids"], ids)
        with self.assertRaisesRegex(ValueError, "binding"):
            assemble(rows, ids, study, out[::-1])
        area[0] += 1.
        with self.assertRaisesRegex(ValueError, "area_hash"):
            assemble(rows, ids, study, out)


if __name__ == "__main__":
    unittest.main()
