"""Synthetic regression fixtures. These spectra are generated from arithmetic progressions."""
import base64
from io import BytesIO
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

import numpy as np

from masslinker_latent.fm.evaluation.untargeted import accumulate
from masslinker_latent.fm2 import area, waters, workers


def b64(x, compressed):
    raw = zlib.compress(x) if compressed else x
    return base64.b64encode(raw).decode()


def array(values, what, code="<f8", compressed=True):
    cv = "1000523" if code == "<f8" else "1000521"
    comp = "1000574" if compressed else "1000576"
    return (f'<binaryDataArray><cvParam accession="MS:{what}"/><cvParam accession="MS:{cv}"/>'
            f'<cvParam accession="MS:{comp}"/><binary>'
            f'{b64(np.array(values, code).tobytes(), compressed)}</binary></binaryDataArray>')


def xml(rows):
    body = "".join(f'<spectrum index="{i}" id="function={func} process=0 scan={i}" '
                   f'defaultArrayLength="{len(x)}"><cvParam accession="MS:1000511" value="{ms}"/>'
                   f'<referenceableParamGroupRef ref="{sign}"/><cvParam accession="MS:1000127"/>'
                   f'<scanList><scan><cvParam accession="MS:1000016" value="{time}"/></scan></scanList>'
                   f'<binaryDataArrayList>{array(x, "1000514")}'
                   f'{array(y, "1000515", "<f4", False)}</binaryDataArrayList></spectrum>'
                   for i, (ms, sign, func, time, x, y) in enumerate(rows))
    return (f'<mzML><referenceableParamGroup id="+"><cvParam accession="MS:1000130"/>'
            f'</referenceableParamGroup><referenceableParamGroup id="-"><cvParam accession="MS:1000129"/>'
            f'</referenceableParamGroup><spectrumList count="{len(rows)}">{body}</spectrumList></mzML>').encode()


class Reader(unittest.TestCase):
    def test_area_matches_registered_and_ignores_clock(self):
        x, y = [0, 100, 100.49, 100.5, 4095.99, 5000], [5, 9, 2, 1, 3, -5]
        data = [(1, "+", 1, 3, x, y), (1, "+", 1, 0, [100], [19]),
                (1, "-", 1, 7, [123], [18]), (2, "+", 1, 2, [100], [10**6])]
        fixture = xml(data)
        expected = accumulate([(0, x, y), (1, [100], [19])])["area"]
        self.assertEqual(expected[200], 30)
        a, qc = area.read_ms1(BytesIO(fixture), "positive", expected_sha256=hashlib.sha256(fixture).hexdigest())
        np.testing.assert_array_equal(expected, a)
        swapped = fixture.replace(b'value="3"', b'value="nonsense"')
        v, m = workers.inspect(BytesIO(swapped))
        np.testing.assert_array_equal(v["positive"], expected)
        self.assertEqual(v["negative"].sum(), 18)
        self.assertEqual(m["ignored"], {"other_level": 1})
        self.assertEqual(qc["tic"], 39)
        self.assertEqual(qc["other_polarity"], 1)
        with self.assertRaisesRegex(ValueError, "digest_mismatch"):
            area.read_ms1(BytesIO(fixture), "positive", expected_sha256="0"*64)

    def test_mzxml_byte_order_polarity_and_nesting(self):
        for endian, kind, zipped in (("network", ">f4", True), ("little", "<f8", False)):
            raw = np.array([[12.5, 1], [83.75, 8], [83.75, 3]], kind).tobytes()
            b = b64(raw, zipped)
            fixture = (f'<mzXML><msRun scanCount="2"><scan polarity="-" msLevel="1" peaksCount="3">'
                       f'<peaks byteOrder="{endian}" precision="{np.dtype(kind).itemsize*8}" '
                       f'contentType="m/z-int" compressionType="{"zlib" if zipped else "none"}">'
                       f'{b}</peaks><scan msLevel="2"/></scan></msRun></mzXML>').encode()
            observed, _ = area.read_ms1(BytesIO(fixture), "negative")
            np.testing.assert_array_equal(observed, accumulate([
                (0, [12.5, 83.75, 83.75], [1, 8, 3]), (1, [], [])])["area"])
            self.assertEqual(observed[167], 11)
            with self.assertRaisesRegex(ValueError, "empty_tic"):
                area.read_ms1(BytesIO(fixture), "positive")

    def test_functions(self):
        b = xml([(1, "+", 1, 2, [400], [10]), (1, "+", 2, 4, [400], [1000])])
        _, m = area.read_ms1(BytesIO(b), "positive")
        self.assertIn("unresolved_functions", m["reasons"])
        a, meta = waters.analytical(BytesIO(b), hashlib.sha256(b).hexdigest())
        self.assertEqual(a.sum(), 10)
        self.assertEqual(meta["ignored"]["excluded_function_2"], 1)
        with self.assertRaises(ValueError):
            waters.analytical(BytesIO(b), "f"*64)

    def test_waters_receipt_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"synthetic.mzML"
            src.write_bytes(xml([(1, "+", 1, 2, [400], [10]), (1, "+", 2, 4, [400], [1000])]))
            row = dict(study="ST003780", path=str(src))
            (root/"more.jsonl").write_text(json.dumps(row))
            (root/"metadata").mkdir()
            registry = root/"metadata/native_sha.jsonl"
            registry.write_text(json.dumps(dict(study=row["study"], polarity="positive",
                                                path_sha256=workers.key(str(src)),
                                                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())))
            self.assertEqual(waters.prepare(root), 1)
            self.assertEqual(waters.prepare(root), 1)
            src.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "stale_function_cache"):
                waters.prepare(root)

    def test_zero_length_zlib_placeholder(self):
        self.assertEqual(area.binary("", 0, True), b"")
        with self.assertRaisesRegex(ValueError, "zlib"):
            area.binary("", 8, True)
        b = xml([(1, "+", 1, 0, [], []), (1, "+", 1, 1, [33], [40])])
        b = b.replace(b64(b"", True).encode(), b"")
        values, q = area.read_ms1(BytesIO(b), "positive")
        self.assertEqual((values.sum(), q["scans"], q["active"]), (40, 2, 1))
        with self.assertRaisesRegex(ValueError, "empty_tic"):
            area.read_ms1(BytesIO(xml([(1, "+", 1, 0, [], [])])), "positive")

    def test_corruption(self):
        for x, y, why in (([0], [0], "empty_tic"), ([4096], [1], "mass_outside_grid"),
                          ([1], [np.inf], "nonfinite"), ([-1], [1], "mass_outside_grid")):
            with self.assertRaisesRegex(ValueError, why):
                area.read_ms1(BytesIO(xml([(1, "+", 1, 1, x, y)])), "positive")
        b = xml([(1, "+", 1, 1, [1], [8])])
        for problem in (b.replace(b'count="1"', b'count="2"'), b[:-8],
                        b.replace(b"MS:1000130", b"MS:1000777"),
                        b.replace(b"MS:1000574", b"MS:1002312")):
            with self.assertRaises((ValueError, area.ET.ParseError)):
                workers.inspect(BytesIO(problem))
        with self.assertRaisesRegex(ValueError, "zlib"):
            area.binary(b64(zlib.compress(b"x")+b"extra", False), 1, True)

    def test_exact_qc_edges(self):
        for n, bins, outcome in ((50, 128, []), (49, 130, ["few_scans"]), (70, 127, ["few_bins"])):
            totals = area.Totals()
            for _ in range(n):
                totals.add(np.arange(bins), np.ones(bins))
            self.assertEqual(totals.finish()[1]["reasons"], outcome)
        totals = area.Totals()
        totals.add(np.arange(256), np.ones(256))
        for _ in range(60):
            totals.add(np.ones(1), np.array([1e9]))
        self.assertEqual(totals.finish()[1]["reasons"], ["low_support", "dominant_peak"])
