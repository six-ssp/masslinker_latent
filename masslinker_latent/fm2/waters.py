"""Optional re-extraction for an explicitly registered Waters centroid method.

Use only on the accession with documented function identifiers. Require full XML
and matching member SHA. Stage in a separate directory, never generalize to other methods.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

import numpy as np

from . import area
from .workers import key, validate


def analytical(stream, digest):
    source = area.DigestStream(stream)
    counts, groups, total = Counter(), {}, area.Totals()
    skipped = 0
    for sign, func, item in area.scans(source, counts, groups):
        area.require(area.tag(item) == "spectrum" and re.fullmatch(
            r"function=[12] process=0 scan=\d+", item.get("id", "")), "unexpected_method")
        if func == 2:
            skipped += 1
            continue
        area.require(sign == "positive" and func == 1 and
                     "MS:1000127" in area.params(item, groups), "analytical_method")
        total.add(*area.mzml(item, groups))
    area.require(source.hash.hexdigest() == digest and skipped > 0, "method_digest")
    values, metrics = total.finish()
    metrics["functions"] = [1]
    counts["excluded_function_2"] = skipped
    return values, dict(sha256=digest, size=source.n, ignored=dict(counts),
                        by_sign={"positive": metrics})


def stage(row, directory):
    validate(row)
    area.require(row["study"] == "ST003780", "unregistered_function_selection")
    path = Path(row["path"])
    stat = path.stat()
    with path.open("rb", buffering=1024*1024) as stream:
        values, info = analytical(stream, row["source_sha256"])
    area.require(info["size"] == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns,
                 "file_changed")
    info["mtime"] = stat.st_mtime_ns
    dest = Path(directory) / (key(row["path"]) + ".npz")
    with dest.open("xb") as file:
        os.fchmod(file.fileno(), 0o600)
        np.savez_compressed(file, positive=values, meta=json.dumps(info, sort_keys=True))


def prepare(root):
    """Stage only complete, admitted acquisitions after fm2_metadata has bound them."""
    dest = root/"waters"
    dest.mkdir(mode=0o700, exist_ok=True)
    jobs = {}
    for row in map(json.loads, (root/"more.jsonl").read_text().splitlines()):
        if row["study"] == "ST003780":
            validate(row)
            h = key(row["path"])
            area.require(h not in jobs, "duplicate_request")
            jobs[h] = row
    seen = set()
    for item in map(json.loads, (root/"metadata/native_sha.jsonl").read_text().splitlines()):
        if item["study"] != "ST003780":
            continue
        h = item["path_sha256"]
        area.require(h in jobs and h not in seen and item["polarity"] == "positive",
                     "unknown_function_request")
        seen.add(h)
        src = Path(jobs[h]["path"])
        target = dest/(h + ".npz")
        if not target.exists():
            stage(dict(jobs[h], source_sha256=item["source_sha256"]), dest)
        with np.load(target, allow_pickle=False) as ar:
            info = json.loads(str(ar["meta"]))
        stat = src.stat()
        area.require(info["sha256"] == item["source_sha256"] and info["mtime"] == stat.st_mtime_ns
                     and info["size"] == stat.st_size and info["ignored"]["excluded_function_2"] > 0
                     and info["by_sign"]["positive"]["functions"] == [1], "stale_function_cache")
    area.require(seen, "missing_method")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(prepare(parser.parse_args().root))
