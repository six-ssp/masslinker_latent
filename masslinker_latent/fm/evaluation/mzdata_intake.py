"""Streaming import of complete Agilent positive ESI Q-TOF mzData 1.05.

The output is a de-identified input for this project's C++ mzML reader.
It contains the stored peak arrays, not a reconstruction of instrument profile
data. The private receipt identifies acquisition-method hints only. Neither
visit nor chromatography is assigned from measured intensities or RT.
"""
import base64
from contextlib import nullcontext
from datetime import datetime
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import numpy as np

from .mzdata_prefix import _cv, _one


def _header(description):
    inst = _one(description, "./instrument")
    if (_cv(inst, "1000008") != "esi" or _cv(inst, "1000010") != "quadrupoletimeofflight"
            or "agilent" not in (description.findtext("./admin/sourceFile/fileType") or "").casefold()
            or _cv(description, "1000035") != "peakdetectedspectrum"):
        raise ValueError("unexpected instrument or processing")
    methods, times = set(), set()
    for p in description.iter("userParam"):
        key = re.sub("[^a-z]", "", p.get("name", "").lower())
        value = p.get("value", "").strip()
        if key == "acquisitionmethod" and value:
            methods.add(value)
        if key in {"acquisitiontime", "acquisitiondatetime", "acquisitiontimestamp",
                   "acquisitionstarttime", "acquisitionstartdatetime"}:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?", value):
                times.add(datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat())
    if len(methods) > 1 or len(times) > 1:
        raise ValueError("ambiguous acquisition metadata")
    method = next(iter(methods), "")
    hints = []
    if re.search(r"(?<![a-z])(?:c[-_ ]?18(?!\d)|rp(?:lc)?(?![a-z])|revers(?:e|ed)[-_ ]?phase)", method, re.I):
        hints.append("C18")
    if re.search("hilic", method, re.I):
        hints.append("HILIC")
    # Software completion times and per-scan peak extrema are not acquisition
    # timestamps or declared scan bounds. Neither is used as a substitute.
    return dict(method_sha256=sha256(method.encode()).hexdigest() if method else None,
                chromatography_hint=hints[0] if len(hints) == 1 else None,
                acquisition_time=next(iter(times), None), declared_mz=None)


def _array(scan, tag, dtype):
    data = _one(_one(scan, tag), "data")
    if (set(data.attrib) != {"precision", "endian", "length"} or len(data)
            or data.attrib["endian"] != "little"
            or data.attrib["precision"] != str(np.dtype(dtype).itemsize * 8)
            or not re.fullmatch(r"[0-9]{1,10}", data.attrib["length"])):
        raise ValueError("unexpected binary array declaration")
    raw = base64.b64decode("".join((data.text or "").split()), validate=True)
    arr = np.frombuffer(raw, dtype=dtype)
    if arr.size != int(data.attrib["length"]) or not np.isfinite(arr).all():
        raise ValueError("invalid array length or value")
    return arr


def _scan(s, previous):
    mode = _one(s, ".//spectrumInstrument")
    if (mode.get("msLevel") != "1" or _cv(mode, "1000037") != "positive"
            or _cv(mode, "1000036") != "scan"):
        raise ValueError("unexpected MS level, polarity or scan mode")
    seconds = float(_cv(mode, "1000038")) * 60.
    if not math.isfinite(seconds) or seconds < 0 or seconds < previous:
        raise ValueError("invalid scan time")
    mz = _array(s, "mzArrayBinary", "<f8")
    inten = _array(s, "intenArrayBinary", "<f4")
    if mz.size != inten.size or (mz < 0).any():
        raise ValueError("invalid m/z or mismatched peak arrays")
    return seconds, mz, inten


def _events(stream, digest):
    parser = ET.XMLPullParser(events=("start", "end"))
    carry = b""
    while block := stream.read(65536):
        if b"<!" in carry + block or b"\0" in block:
            raise ValueError("unsupported XML declaration or encoding")
        carry = block[-1:]
        digest.update(block)
        parser.feed(block)
        yield from parser.read_events()
    parser.close()
    yield from parser.read_events()


def iter_mzdata(source, *, expected_size=None, expected_sha256=None, receipt=None):
    """Yield (seconds, m/z float64, intensity float32) including empty scans.

    Exhaust the iterator before using any result. Only at EOF are the
    checksum, count, timestamps and terminal XML structure all verified.
    """
    digest, seen, stack = sha256(), set(), []
    n = empty = 0
    start = previous = expected = header = None
    with Path(source).open("rb") as stream:
        try:
            for event, el in _events(stream, digest):
                if event == "start":
                    parent = stack[-1] if stack else None
                    if parent is None:
                        if el.tag != "mzData" or el.get("version") != "1.05":
                            raise ValueError("expected mzData 1.05")
                    elif el.tag == "spectrumList":
                        if len(stack) != 1 or header is None or expected is not None:
                            raise ValueError("unexpected spectrum list")
                        if not re.fullmatch(r"[0-9]{1,10}", el.get("count", "")):
                            raise ValueError("invalid declared scan count")
                        expected = int(el.attrib["count"])
                    elif el.tag == "spectrum":
                        if parent.tag != "spectrumList":
                            raise ValueError("unexpected spectrum location")
                        key = el.get("id")
                        if not key or key in seen:
                            raise ValueError("missing or duplicate scan identifier")
                        seen.add(key)
                    elif len(stack) == 1 and el.tag not in {"cvLookup", "description"}:
                        raise ValueError("unexpected root child")
                    elif parent.tag == "spectrumList":
                        raise ValueError("unexpected spectrum list child")
                    stack.append(el)
                    continue
                stack.pop()
                if el.tag == "description" and len(stack) == 1:
                    if header is not None:
                        raise ValueError("duplicate description")
                    header = _header(el)
                    el.clear()
                elif el.tag == "spectrum":
                    previous, mz, inten = _scan(el, 0. if previous is None else previous)
                    if start is None:
                        start = previous
                    n += 1
                    empty += int(mz.size == 0)
                    stack[-1].remove(el)
                    el.clear()
                    yield previous, mz, inten
        except ET.ParseError as exc:
            raise ValueError("invalid or incomplete mzData XML") from exc
        size = stream.tell()
    if stack or n != expected or n < 2 or previous <= start:
        raise ValueError("incomplete spectrum list or invalid run duration")
    if expected_size is not None and size != expected_size:
        raise ValueError("source size mismatch")
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError("source digest mismatch")
    if receipt is not None:
        receipt.update(header, scans=n, empty_scans=empty, bytes=size, sha256=digest.hexdigest())


def _write_scan(out, index, seconds, mz, intensity):
    out.write((f'<spectrum index="{index}" defaultArrayLength="{mz.size}">'
               '<cvParam accession="MS:1000511" value="1"/><cvParam accession="MS:1000130"/>'
               '<scanList><scan><cvParam accession="MS:1000016" unitAccession="UO:0000010" '
               f'unitName="second" value="{seconds!r}"/></scan></scanList>'
               '<binaryDataArrayList count="2">').encode("ascii"))
    for code, precision, arr in (("1000514", "1000523", mz), ("1000515", "1000521", intensity)):
        out.write((f'<binaryDataArray><cvParam accession="MS:{code}"/>'
                   f'<cvParam accession="MS:{precision}"/>'
                   '<cvParam accession="MS:1000576"/><binary>').encode("ascii"))
        out.write(base64.b64encode(arr))
        out.write(b"</binary></binaryDataArray>")
    out.write(b"</binaryDataArrayList></spectrum>")


def convert_mzdata(source, destination, *, expected_size=None, expected_sha256=None,
                   reader=None, on_scan=None):
    """Publish a new private mzML only after complete validation.

    The optional callback receives read-only arrays during parsing. Discard
    all callback state on error. The optional C++ comparator checks every
    double, original single-precision intensity, and time before publication.
    """
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError("destination already exists")
    receipt = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        path, ref = Path(scratch)/"scan.mzML", Path(scratch)/"reference"
        with path.open("wb") as out, (ref.open("wb") if reader else nullcontext()) as binary:
            out.write(b'<mzML><run><spectrumList count="')
            pos = out.tell()
            out.write(b'0000000000">')
            scans = iter_mzdata(source, expected_size=expected_size,
                                expected_sha256=expected_sha256, receipt=receipt)
            for i, (seconds, mz, intensity) in enumerate(scans):
                _write_scan(out, i, seconds, mz, intensity)
                if binary is not None:
                    binary.write(struct.pack("<dI", seconds, mz.size))
                    binary.write(mz)
                    binary.write(intensity)
                if on_scan is not None:
                    on_scan(seconds, mz, intensity)
            out.write(b"</spectrumList></run></mzML>")
            out.seek(pos)
            out.write(f"{receipt['scans']:010d}".encode("ascii"))
        if reader:
            subprocess.run([str(Path(reader).resolve()), str(path), str(ref)],
                           stdout=subprocess.DEVNULL, timeout=180, check=True)
        digest = sha256()
        with path.open("rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
        receipt.update(mzml_sha256=digest.hexdigest(), cpp_checked=bool(reader))
        path.chmod(0o600)
        os.link(path, dest)
    return receipt
