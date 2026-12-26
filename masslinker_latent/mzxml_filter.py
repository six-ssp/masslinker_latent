"""Opt-in lossless mzXML binary normalization for the supplied C++ parser.

The C++ parser consumes literal, uncompressed <peaks> arrays. This version
validates and decompresses explicitly declared zlib arrays without converting
floating point values, changing precision, or changing byte order. Selection of
MS1 scans, polarity, and retention times remains in the original strict filter.
"""
import base64
import copy
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import zlib

from .encode import filter_ms1, tag

FILTER_COMPATIBILITY_ID = "mzxml_lossless_zlib_v1"
MAX_SCAN_BYTES = 67108864  # 64 MiB; literal also permits pinned stdlib AST extraction.


def normalize_peak_array(scan, peaks):
    precision = peaks.attrib.get("precision")
    if precision not in {"32", "64"} or peaks.attrib.get("byteOrder") != "network":
        raise ValueError("Lossless mzXML normalization requires explicit 32/64-bit network byte order")
    ordering = [peaks.attrib[key] for key in ("contentType", "pairOrder") if key in peaks.attrib]
    if not ordering or any(value != "m/z-int" for value in ordering):
        raise ValueError("Lossless mzXML normalization requires explicit m/z-int peak pairs")
    number = scan.attrib.get("peaksCount", "")
    if not number.isdecimal():
        raise ValueError("Lossless mzXML normalization requires a nonnegative peaksCount")
    expected_bytes = int(number) * 2 * (int(precision) // 8)
    if expected_bytes > MAX_SCAN_BYTES:
        raise ValueError("Declared mzXML scan exceeds the explicit 64 MiB decoded-array limit")
    compression = peaks.attrib.get("compressionType", "none")
    if compression not in {"none", "zlib"}:
        raise ValueError(f"Unsupported mzXML peak compression: {compression}")
    payload = base64.b64decode("".join((peaks.text or "").split()), validate=True)
    if compression == "zlib":
        compressed_len = peaks.attrib.get("compressedLen")
        if compressed_len is not None and (not compressed_len.isdecimal() or int(compressed_len) != len(payload)):
            raise ValueError("mzXML compressedLen differs from the encoded payload")
        decoder = zlib.decompressobj()
        decoded = decoder.decompress(payload, expected_bytes + 1)
        if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
                or len(decoded) != expected_bytes):
            raise ValueError("mzXML zlib stream is truncated, has trailing bytes, or differs from peaksCount")
    else:
        decoded = payload
        if len(decoded) != expected_bytes:
            raise ValueError("mzXML binary array size differs from peaksCount")
    result = copy.deepcopy(peaks)
    result.tag = "peaks"
    result.set("compressionType", "none")
    result.set("compressedLen", "0")
    result.text = base64.b64encode(decoded).decode("ascii")
    return result, compression


def filter_ms1_lossless_mzxml(source, destination, polarity):
    source, destination = Path(source), Path(destination)
    if source.suffix.lower() != ".mzxml":
        raise ValueError("Lossless mzXML strategy requires an mzXML source")
    if source.resolve() == destination.resolve():
        raise ValueError("Source must remain read only; use a separate filtered destination")
    with tempfile.TemporaryDirectory(prefix="masslinker_mzxml_") as temporary:
        selected = Path(temporary) / "selected.mzXML"
        # Preserve all strict v1 selection rules. The temporary output may still
        # contain namespaced/compressed peaks, which are normalized below.
        counts = filter_ms1(source, selected, polarity)
        compressed = plain = 0
        with destination.open("wb") as output:
            output.write(b"<mzXML><msRun>")
            for _, element in ET.iterparse(selected, events=("end",)):
                if tag(element) != "scan":
                    continue
                arrays = [child for child in element if tag(child) == "peaks"]
                if len(arrays) != 1:
                    raise ValueError("Selected mzXML scan must contain exactly one direct peaks array")
                normalized, compression = normalize_peak_array(element, arrays[0])
                scan = ET.Element("scan", dict(element.attrib))
                scan.append(normalized)
                output.write(ET.tostring(scan, encoding="utf-8"))
                compressed += int(compression == "zlib")
                plain += int(compression == "none")
                element.clear()
            output.write(b"</msRun></mzXML>")
    counts.update(mzxml_zlib_arrays=compressed, mzxml_uncompressed_arrays=plain)
    return counts
