"""Synthetic complete MS1 files only. No network, model or study inputs."""
from base64 import b64encode, b64decode
from hashlib import sha256
import os
import struct
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from masslinker_latent.fm.evaluation.mzdata_intake import convert_mzdata, iter_mzdata


def _spectrum(index, minutes, empty=False):
    attrs = {"msLevel": "1", "mzRangeStart": str(index), "mzRangeStop": "345.5"}
    s = ET.Element("spectrum", id=str(index))
    i = ET.SubElement(ET.SubElement(s, "spectrumDesc"), "spectrumInstrument", attrs)
    for code, value in [(36, "Scan"), (37, "Positive"), (38, str(minutes))]:
        ET.SubElement(i, "cvParam", accession="PSI:10000"+str(code), value=value)
    for tag, precision, data in [
            ("mzArrayBinary", "64", struct.pack("<dd", 100.000000000001, 228.5)),
            ("intenArrayBinary", "32", struct.pack("<ff", 0.0000025, 1010.5))]:
        child = ET.SubElement(ET.SubElement(s, tag), "data", precision=precision,
                              length="0" if empty else "2", endian="little")
        if not empty:
            child.text = "\n"+b64encode(data).decode("ascii")+"\n"
    return s


def _file(*, empty=False, method="HILIC_POS"):
    doc = ET.fromstring("""<mzData version="1.05"><cvLookup/>
      <description><admin><sampleName>PRIVATE</sampleName>
        <sourceFile><fileType>Agilent</fileType></sourceFile></admin>
        <instrument><source><cvParam accession="PSI:1000008" value="Esi"/></source>
        <analyzerList><analyzer><cvParam accession="PSI:1000010"
          value="QuadrupoleTimeOfFlight"/></analyzer></analyzerList>
        <additional><userParam name="acquisitionDateTime" value="2025-05-01T11:12:30Z"/>
        </additional></instrument><dataProcessing><processingMethod>
        <cvParam accession="PSI:1000035" value="PeakDetectedSpectrum"/>
        </processingMethod></dataProcessing></description></mzData>""")
    if method is not None:
        ET.SubElement(doc.find("./description/instrument/additional"),
                      "userParam", name="acquisitionMethod", value=method)
    scans = ET.SubElement(doc, "spectrumList", count="3")
    for n, tm in enumerate(["0.025", "0.05", "0.12"], 1):
        scans.append(_spectrum(n, tm, empty and n == 2))
    return ET.tostring(doc)


def test_complete_scan_byte_fidelity(tmp_path):
    src, dest = tmp_path/"input", tmp_path/"clean.mzML"
    src.write_bytes(_file(method="PRIVATE_RP_C18.m"))
    captured = []
    report = convert_mzdata(src, dest, expected_size=src.stat().st_size,
                            expected_sha256=sha256(src.read_bytes()).hexdigest(),
                            reader=os.environ.get("MS1_PREFIX_READER"),
                            on_scan=lambda *x: captured.append(x))
    assert report["scans"] == 3 and report["empty_scans"] == 0
    assert report["declared_mz"] is None and report["chromatography_hint"] == "C18"
    assert report["acquisition_time"] == "2025-05-01T11:12:30+00:00"
    assert report["mzml_sha256"] == sha256(dest.read_bytes()).hexdigest()
    assert "PRIVATE" not in str(report) and b"PRIVATE" not in dest.read_bytes()
    assert dest.stat().st_mode & 0o077 == 0
    scans = ET.parse(dest).find("./run/spectrumList")
    assert int(scans.attrib["count"]) == len(scans) == len(captured) == 3
    for s, (t, mz, intensity) in zip(scans, captured):
        assert float(s.find("./scanList/scan/cvParam").get("value")) == t
        assert mz.dtype == np.dtype("<f8") and intensity.dtype == np.dtype("<f4")
        assert not mz.flags.writeable and not intensity.flags.writeable
        a, b = [b64decode(el.text) for el in s.iter("binary")]
        assert a == mz.tobytes() == struct.pack("<dd", 100.000000000001, 228.5)
        assert b == intensity.tobytes() == struct.pack("<ff", .0000025, 1010.5)
    with pytest.raises(FileExistsError):
        convert_mzdata(src, dest)


@pytest.mark.parametrize("method,hint", [
    (None, None), ("unknown", None), ("RP_HILIC", None), ("HILIC_POS", "HILIC"),
    ("reverse phase", "C18"), ("C18POS", "C18")])
def test_empty_scan_retains_time_without_range_inference(tmp_path, method, hint):
    src = tmp_path/"input"
    src.write_bytes(_file(empty=True, method=method))
    receipt = {}
    rows = list(iter_mzdata(src, receipt=receipt))
    assert receipt["empty_scans"] == 1 and receipt["declared_mz"] is None
    assert receipt["chromatography_hint"] == hint
    assert [v[0] for v in rows] == [1.5, 3., .12 * 60]
    assert len(rows[1][1]) == len(rows[1][2]) == 0
    path = tmp_path/"empty.mzML"
    convert_mzdata(src, path, reader=os.environ.get("MS1_PREFIX_READER"))
    assert ET.parse(path).findall(".//spectrum")[1].get("defaultArrayLength") == "0"


@pytest.mark.parametrize("old,new", [
    (b"</mzData>", b""), (b"</mzData>", b"</mzData>tail"),
    (b"Positive", b"Negative"), (b'msLevel="1"', b'msLevel="2"'),
    (b'count="3"', b'count="4"'), (b'id="2"', b'id="1"'),
    (b'value="0.05"', b'value="0.01"'), (b'value="0.05"', b'value="NaN"'),
    (b'length="2"', b'length="0"'), (b'precision="64"', b'precision="32"'),
    (b"little", b"big"), (b"Esi", b"EI"), (b"Scan", b"MRM"),
    (b"<mzData ", b"<!DOCTYPE x><mzData "), (b"</data>", b"!</data>"),
    (b64encode(struct.pack("<dd", 100.000000000001, 228.5)),
     b64encode(struct.pack("<dd", np.inf, 228.5)))])
def test_reject_incomplete_or_malformed_input(tmp_path, old, new):
    src, dest = tmp_path/"input", tmp_path/"clean.mzML"
    assert old in _file()
    src.write_bytes(_file().replace(old, new, 1))
    with pytest.raises(ValueError):
        convert_mzdata(src, dest)
    assert set(tmp_path.iterdir()) == {src}


@pytest.mark.parametrize("kwargs", [{"expected_size": 1}, {"expected_sha256": "0"*64}])
def test_wrong_receipt_cannot_publish(tmp_path, kwargs):
    src, dest = tmp_path/"input", tmp_path/"clean.mzML"
    src.write_bytes(_file())
    with pytest.raises(ValueError):
        convert_mzdata(src, dest, **kwargs)
    assert set(tmp_path.iterdir()) == {src}
