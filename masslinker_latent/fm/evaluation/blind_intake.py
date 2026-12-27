"""CPU-only intake of technical archive metadata. No models or outcome fields.

The release lane is LC-MS, positive mode. File extension, study-level polarity
and download success are insufficient to admit a file. Only a separate,
validated MS1 reader can prove compatibility. Never infer a subject from
similar file names or a hospital from a ZIP name.
"""
from collections import Counter
from hashlib import sha256
import io
from pathlib import PurePosixPath
import struct
import zipfile
import zlib


class _Tail(io.RawIOBase):
    """Virtual archive; reads outside the verified directory tail fail closed."""

    def __init__(self, data, total):
        self.data = data
        self.total = total
        self.pos = 0

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.total)[whence] + offset
        if self.pos < 0:
            raise ValueError("invalid offset")
        return self.pos

    def read(self, size=-1):
        pos = len(self.data) + self.pos - self.total
        if pos < 0:
            raise ValueError("incomplete directory")
        part = self.data[pos:] if size < 0 else self.data[pos:pos + size]
        self.pos += len(part)
        return part


def raw_directory(tail, total, sizes):
    """Check a single Thermo ZIP/ZIP64 directory without extracting members."""
    if len(tail) > total or total <= 0:
        raise ValueError("bad archive size")
    with zipfile.ZipFile(_Tail(tail, total)) as archive:
        items = [item for item in archive.infolist() if not item.is_dir()]
    seen = set()
    for item in items:
        path = PurePosixPath(item.filename.replace("\\", "/"))
        key = path.name.casefold()
        if (path.is_absolute() or ".." in path.parts or key in seen
                or path.suffix.lower() != ".raw" or item.file_size <= 0
                or item.compress_type != zipfile.ZIP_DEFLATED or item.flag_bits & 1
                or not 0 <= item.header_offset < total):
            raise ValueError("unsupported or ambiguous member")
        seen.add(key)
    if not seen or sorted(i.file_size for i in items) != sorted(map(int, sizes)):
        raise ValueError("directory does not match registry")
    return items


def instrument_prefix(block, item):
    """Inspect only a bounded DEFLATE prefix. Not a CRC check on the whole RAW."""
    if len(block) < 30 or len(block) > 65536:
        raise ValueError("invalid prefix length")
    m = struct.unpack_from("<4s5H3L2H", block)
    pos = 30 + sum(m[-2:])
    if (m[0] != b"PK\x03\x04" or m[3] != 8 or m[2] & 1 or pos >= len(block)
            or m[6] not in (0, item.CRC) or block[30:30+m[-2]].decode("ascii") != item.filename):
        raise ValueError("local header mismatch")
    data = zlib.decompressobj(-15).decompress(block[pos:pos + item.compress_size], 250000)
    t = data.replace(b"\0", b"").lower()
    if b"finnigan" not in t[:40]:
        raise ValueError("unrecognized RAW signature")
    return dict(header=sha256(block).hexdigest(), prefix=len(block),
                tsq=b"tsq8000" in t or b"tsq 8000" in t,
                trace=b"trace" in t and b"1300" in t, gc=b"gc" in t,
                electron=b"electron" in t,
                orbit=any(key in t for key in (b"orbitrap", b"q exactive", b"qexactive")))


def _stem(name):
    if not isinstance(name, str):
        raise ValueError("invalid filename")
    value = PurePosixPath(name.strip().replace("\\", "/")).name.casefold().removesuffix(".raw")
    if not value:
        raise ValueError("missing filename")
    return value


def reconcile(technical_names, files_by_archive, qc_archives):
    """Local technical file keys only. Returns counts without file or sample IDs."""
    if not set(qc_archives) <= files_by_archive.keys():
        raise ValueError("unrecognized QC archive")
    declared = Counter(map(_stem, technical_names))
    names = {k: list(map(_stem, v)) for k, v in files_by_archive.items()}
    counts = Counter(value for k in names for value in names[k])
    controls = {v for k in qc_archives for v in names[k]}
    eligible = {v for v, n in declared.items() if n == counts[v] == 1 and v not in controls}
    groups = []
    for key, members in names.items():
        groups.append(dict(qc=key in qc_archives, files=len(members),
                           exact=sum(x in eligible for x in members)))
    return dict(declared=sum(declared.values()), distinct=len(declared),
                exact=len(eligible), unresolved=sum(declared.values())-len(eligible),
                unassigned=sum(g["files"] for g in groups if not g["qc"])-len(eligible),
                duplicate_basenames=sum(n > 1 for n in counts.values()), groups=groups)


def header_summary(rows, expected):
    """Aggregate signatures, without interpreting a header as an LC-MS pass."""
    if type(expected) is not int or expected < 1 or len(rows) > expected:
        raise ValueError("inconsistent number of headers")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("repeated member")
    metrics = ("tsq", "trace", "gc", "electron", "orbit")
    if not all(type(row[k]) is bool for row in rows for k in metrics):
        raise ValueError("invalid indicator")
    incompatible = sum(r["tsq"] and r["trace"] and r["gc"] and not r["orbit"] for r in rows)
    return dict(expected=expected, checked=len(rows), missing=expected-len(rows),
                incompatible=incompatible, needs_ms1_review=len(rows)-incompatible,
                indicators={k: sum(r[k] for r in rows) for k in metrics})
