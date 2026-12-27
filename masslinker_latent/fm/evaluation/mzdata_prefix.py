"""Bounded technical checks for Agilent mzData 1.05, never a cohort reader.

Only complete spectra inside a prefix are tested. No filenames, source paths,
sample annotations or acquisition IDs are forwarded to the reader fixture.
"""
import base64
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from xml.etree import ElementTree as ET

CAP = 128 * 1024


def limited_header(response, size):
    """Pass a streaming, uncompressed HTTP response in a closing context.

    Some public repositories ignore Range. Never access .content, retry
    as a full download, or accept a response for a small/unknown member.
    """
    if type(size) is not int or size <= CAP * 2:
        raise ValueError("missing or insufficient catalog size")
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("unexpected transfer encoding")
    if response.status == 206:
        if response.headers.get("Content-Range") != f"bytes 0-{CAP - 1}/{size}":
            raise ValueError("wrong range")
    elif response.status != 200 or response.headers.get("Content-Range") is not None:
        raise ValueError("unexpected HTTP response")
    elif int(response.headers.get("Content-Length", size)) != size:
        raise ValueError("size mismatch")
    block = response.read(CAP)
    if len(block) != CAP:
        raise ValueError("short prefix")
    return block


@dataclass(frozen=True)
class _Scan:
    seconds: float
    mz: bytes
    intensity: bytes


def _one(root, path):
    items = root.findall(path)
    if len(items) != 1:
        raise ValueError("missing or ambiguous element")
    return items[0]


def _cv(element, code):
    el = _one(element, ".//cvParam[@accession='PSI:" + code + "']")
    return el.get("value", "").casefold()


def _values(scan, tag, bits):
    x = _one(scan, tag + "/data")
    if (x.get("precision") != str(bits) or x.get("endian") != "little"
            or set(x.attrib) != {"length", "precision", "endian"}):
        raise ValueError("unexpected mzData binary format")
    n = int(x.get("length"))
    raw = base64.b64decode("".join((x.text or "").split()), validate=True)
    if n <= 0 or len(raw) != n * (bits // 8):
        raise ValueError("invalid array length")
    if not all(math.isfinite(v) for v, in struct.iter_unpack("<d" if bits == 64 else "<f", raw)):
        raise ValueError("nonfinite array")
    return raw


def _scans(block):
    if not 0 < len(block) <= CAP or b"<!" in block or b"\0" in block:
        raise ValueError("unexpected XML preamble or size")
    end = block.rfind(b"</spectrum>")
    if end < 0 or b"</mzData>" in block:
        raise ValueError("need an incomplete file with complete spectra")
    root = ET.fromstring(block[:end + len(b"</spectrum>")] + b"</spectrumList></mzData>")
    if root.tag != "mzData" or root.get("version") != "1.05":
        raise ValueError("unrecognized mzData")
    inst = _one(root, "./description/instrument")
    if (_cv(inst, "1000008") != "esi" or _cv(inst, "1000010") != "quadrupoletimeofflight"
            or "agilent" not in (root.findtext("./description/admin/sourceFile/fileType") or "").casefold()):
        raise ValueError("expected Agilent ESI Q-TOF")
    if _cv(root, "1000035") != "peakdetectedspectrum":
        raise ValueError("unexpected processing state")
    scans = []
    for x in root.findall("./spectrumList/spectrum"):
        mode = _one(x, ".//spectrumInstrument")
        if (mode.get("msLevel") != "1" or _cv(mode, "1000037") != "positive"
                or _cv(mode, "1000036") != "scan"):
            raise ValueError("unexpected level, polarity or mode")
        rt = float(_cv(mode, "1000038")) * 60.
        if not math.isfinite(rt) or rt < 0 or (scans and rt < scans[-1].seconds):
            raise ValueError("invalid retention time")
        mz = _values(x, "mzArrayBinary", 64)
        intensity = _values(x, "intenArrayBinary", 32)
        if len(mz) != len(intensity) * 2:
            raise ValueError("unaligned arrays")
        scans.append(_Scan(rt, mz, intensity))
    if len(scans) < 2:
        raise ValueError("insufficient complete scans")
    return scans


def _fixture(scans):
    """Minimal local parser input, not a full standards-compliant export."""
    root = ET.Element("mzML")
    spectra = ET.SubElement(ET.SubElement(root, "run"), "spectrumList", count=str(len(scans)))
    for i, s in enumerate(scans):
        spec = ET.SubElement(spectra, "spectrum", index=str(i), defaultArrayLength=str(len(s.mz)//8))
        ET.SubElement(spec, "cvParam", accession="MS:1000511", value="1")
        ET.SubElement(spec, "cvParam", accession="MS:1000130")
        scan = ET.SubElement(ET.SubElement(spec, "scanList"), "scan")
        ET.SubElement(scan, "cvParam", accession="MS:1000016", value=repr(s.seconds),
                      unitName="second", unitAccession="UO:0000010")
        arrays = ET.SubElement(spec, "binaryDataArrayList", count="2")
        for code, precision, raw in [("1000514", "1000523", s.mz), ("1000515", "1000521", s.intensity)]:
            array = ET.SubElement(arrays, "binaryDataArray")
            for cv in (code, precision, "1000576"):
                ET.SubElement(array, "cvParam", accession="MS:"+cv)
            ET.SubElement(array, "binary").text = base64.b64encode(raw).decode("ascii")
    return ET.tostring(root)


def check_prefix(block, *, reader=None):
    """Optionally compare every decoded value to the local C++ reader."""
    scans = _scans(block)
    if reader is not None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"prefix.mzML"
            path.write_bytes(_fixture(scans))
            ref = Path(tmp)/"reference"
            with ref.open("wb") as out:
                for scan in scans:
                    out.write(struct.pack("<dI", scan.seconds, len(scan.mz)//8))
                    out.write(scan.mz)
                    out.write(scan.intensity)
            subprocess.run([str(Path(reader).resolve()), str(path), str(ref)],
                           stdout=subprocess.DEVNULL, timeout=10, check=True)
    return {"sha256": sha256(block).hexdigest(), "bytes": len(block),
            "positive_ms1": len(scans), "cpp_checked": reader is not None}
