"""Lossless positive-intensity sums. Acquisition clocks never enter this module."""
import base64
from collections import Counter
import hashlib
import re
from xml.etree import ElementTree as ET
import zlib

import numpy as np

BINS = 8192
MAX_ARRAY = 128 * 1024 * 1024
NUMPRESS = {"MS:1002312", "MS:1002313", "MS:1002314", "MS:1002746", "MS:1002747", "MS:1002748"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def binary(text, size, compressed):
    require(0 <= size <= MAX_ARRAY, "array_size")
    data = base64.b64decode("".join((text or "").split()), validate=True)
    if size == 0 and not data:
        return b""  # Some instruments omit the zlib frame only for empty arrays.
    if compressed:
        d = zlib.decompressobj()
        data = d.decompress(data, size + 1)
        require(d.eof and not d.unused_data and not d.unconsumed_tail, "zlib")
    require(len(data) == size, "decoded_size")
    return data


def tag(e):
    return e.tag.rsplit("}", 1)[-1]


def params(e, groups):
    cv = {}
    for x in e:
        k = tag(x)
        if k == "referenceableParamGroupRef":
            cv.update(groups[x.attrib["ref"]])
        elif k == "cvParam":
            cv[x.attrib["accession"]] = x.get("value")
    return cv


def mzml(e, groups):
    arrays = {}
    count = int(e.attrib["defaultArrayLength"])
    require(count >= 0, "bad_peak_count")
    for x in e.iter():
        if tag(x) != "binaryDataArray":
            continue
        cv = set(params(x, groups))
        kind = cv & {"MS:1000514", "MS:1000515"}
        if not kind:
            continue
        require(len(kind) == 1 and not kind.intersection(arrays), "duplicate_array")
        require(not NUMPRESS.intersection(cv), "numpress")
        require(len(cv & {"MS:1000574", "MS:1000576"}) == 1, "compression")
        require(len(cv & {"MS:1000523", "MS:1000521"}) == 1, "precision")
        dt = np.dtype("<f8" if "MS:1000523" in cv else "<f4")
        b, = (y for y in x if tag(y) == "binary")
        raw = binary(b.text, count*dt.itemsize, "MS:1000574" in cv)
        arrays[kind.pop()] = np.frombuffer(raw, dt)
    require(len(arrays) == 2, "missing_array")
    return arrays["MS:1000514"], arrays["MS:1000515"]


def mzxml(e):
    x, = (child for child in e if tag(child) == "peaks")
    endian = {"network": ">", "big": ">", "little": "<"}[x.attrib["byteOrder"]]
    order = {x.get(k) for k in ("pairOrder", "contentType") if k in x.attrib}
    require(order == {"m/z-int"}, "invalid_pair_order")
    dt = np.dtype(endian + {"32": "f4", "64": "f8"}[x.attrib["precision"]])
    compression = x.get("compressionType", "none")
    require(compression in ("none", "zlib"), "compression")
    size = int(e.attrib["peaksCount"])*dt.itemsize*2
    if not size and not (x.text or "").strip():
        return np.empty(0), np.empty(0)
    a = np.frombuffer(binary(x.text, size, compression == "zlib"), dt).reshape(-1, 2)
    return a[:, 0], a[:, 1]


class DigestStream:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()
        self.n = 0
        self.tail = b""

    def read(self, n):
        buf = self.stream.read(n)
        require(b"<!ENTITY" not in self.tail + buf, "entity_declaration")
        self.tail = buf[-12:]
        self.hash.update(buf)
        self.n += len(buf)
        return buf


def scans(stream, counters, groups):
    """Select actual MS1 and polarity from the acquisition, excluding reference scans."""
    fmt = None
    declared = None
    seen = 0
    for action, e in ET.iterparse(stream, events=("start", "end")):
        name = tag(e)
        if action == "start":
            if fmt is None:
                require(name in ("indexedmzML", "mzML", "mzXML"), "format")
                fmt = "mzXML" if name == "mzXML" else "mzML"
            if name == "spectrumList" and fmt == "mzML":
                declared = int(e.attrib["count"])
            if name == "msRun" and fmt == "mzXML" and e.get("scanCount"):
                declared = int(e.attrib["scanCount"])
            continue
        if name == "referenceableParamGroup":
            groups[e.attrib["id"]] = params(e, groups)
            e.clear()
        elif fmt == "mzML" and name == "spectrum":
            seen += 1
            cv = params(e, groups)
            if "MS:1000804" in cv:
                types = {x.get("accession") for x in e.iter() if tag(x) == "cvParam"}
                require("MS:1000617" in types and "MS:1000514" not in types, "ambiguous_optical")
                counters["optical"] += 1
            elif cv["MS:1000511"] == "1":
                pos, neg = "MS:1000130" in cv, "MS:1000129" in cv
                require(pos != neg, "polarity")
                if re.search(r"(?:lock[ _-]?mass|\breference\b|\bcalibration\b)", e.get("id", ""), re.I):
                    counters["reference"] += 1
                else:
                    m = re.search(r"(?:^|\s)function=(\d+)(?:\s|$)", e.get("id", ""))
                    yield ("positive" if pos else "negative"), (int(m[1]) if m else 0), e
            else:
                counters["other_level"] += 1
            e.clear()
        elif fmt == "mzXML" and name == "scan":
            seen += 1
            if e.attrib["msLevel"] == "1":
                polarity = {"+": "positive", "-": "negative"}[e.attrib["polarity"]]
                if e.get("scanType", "").casefold() in ("calibration", "lockmass", "reference"):
                    counters["reference"] += 1
                else:
                    yield polarity, 0, e
            else:
                counters["other_level"] += 1
            e.clear()
        elif name in ("chromatogram", "index", "offset"):
            e.clear()
    require(seen and declared in (None, seen), "scan_count")


class Totals:
    def __init__(self):
        self.area = np.zeros(BINS)
        self.support = np.zeros(BINS, np.int64)
        self.peaks = np.zeros(BINS, np.int64)
        self.tic = 0.
        self.n = self.active = 0

    def add(self, mass, intensity):
        require(mass.shape == intensity.shape and mass.ndim == 1, "pair_size")
        require(np.isfinite(mass).all() and np.isfinite(intensity).all(), "nonfinite")
        self.n += 1
        ok = intensity > 0
        if not ok.any():
            return
        x = mass[ok].astype(np.float64, copy=False)
        y = intensity[ok].astype(np.float64, copy=False)
        require(x.min() >= 0 and x.max() < BINS/2, "mass_outside_grid")
        self.active += 1
        idx = (x * 2).astype(np.intp)
        a = np.bincount(idx, weights=y)
        self.area[:len(a)] += a
        self.peaks[:len(a)] += np.bincount(idx)
        self.support[:len(a)] += a > 0
        self.tic += y.sum()

    def finish(self):
        require(self.n and self.active and self.tic > 0 and np.isfinite(self.tic), "empty_tic")
        require(np.isfinite(self.area).all() and np.all(self.area >= 0) and
                np.isclose(self.area.sum(), self.tic, atol=0, rtol=1e-10), "conservation")
        q = np.searchsorted(np.cumsum(self.peaks), np.ceil(self.peaks.sum() * np.array([.05, .5, .95])))
        nonempty = int((self.area > 0).sum())
        stable = int((self.support >= 3).sum())
        share = float(self.area.max()/self.tic)
        metrics = dict(scans=self.n, active=self.active, bins=nonempty, stable=stable,
                       tic=float(self.tic), dominant=share, region=float(self.area[800:2400].sum()/self.tic),
                       mz05=float(q[0]/2), mz50=float(q[1]/2), mz95=float(q[2]/2))
        reasons = [reason for fail, reason in (
            (self.active < 50, "few_scans"), (nonempty < 128, "few_bins"),
            (stable < 64, "low_support"), (share > .98, "dominant_peak")) if fail]
        metrics["reasons"] = reasons
        return self.area, metrics


def read_ms1(stream, polarity, *, expected_sha256=None, functions=None):
    """Read an uncompressed file-like object. Never parse RT or compute an RT feature."""
    require(polarity in ("positive", "negative"), "invalid_selection")
    source, counts, total = DigestStream(stream), Counter(), Totals()
    functions_seen = set()
    groups = {}
    for sign, func, item in scans(source, counts, groups):
        if sign != polarity:
            counts["other_polarity"] += 1
            continue
        functions_seen.add(func)
        if functions is not None and func not in functions:
            counts["reference"] += 1
            continue
        if tag(item) == "scan":
            total.add(*mzxml(item))
        else:
            total.add(*mzml(item, groups))
    digest = source.hash.hexdigest()
    require(expected_sha256 is None or expected_sha256 == digest, "digest_mismatch")
    area, metrics = total.finish()
    metrics.update(sha256=digest, size=source.n, functions=sorted(functions_seen), **counts)
    if functions is None and len(functions_seen) > 1:
        metrics["reasons"].append("unresolved_functions")
    return area, metrics
