"""CPU staging only. Only an allowlisted, independently audited join can enter a split."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from . import area

EXCLUDED = frozenset("""
MTBLS12985 MTBLS1839 MTBLS3628 MTBLS6990 ST003740 ST003936 ST004098
MSV000087756 MSV000097229 MTBLS8920 ST004767 ZENODO15409053
MSV000092213 ST001937 MTBLS14248 ST002498
""".split())


def validate(row):
    study = row["study"].upper()
    area.require(bool(re.fullmatch(r"(MTBLS|MSV|ST|ZENODO)\d+", study)), "accession")
    area.require(not any(x in (study + " " + row["path"].upper()) for x in EXCLUDED), "blocked")


def key(path):
    return hashlib.sha256(os.fsencode(path)).hexdigest()


def inspect(stream):
    source = area.DigestStream(stream)
    counts, groups = Counter(), {}
    totals, functions = defaultdict(area.Totals), defaultdict(set)
    for sign, func, item in area.scans(source, counts, groups):
        functions[sign].add(func)
        data = area.mzxml(item) if area.tag(item) == "scan" else area.mzml(item, groups)
        totals[sign].add(*data)
    area.require(bool(totals), "no_ms1")
    info = dict(sha256=source.hash.hexdigest(), size=source.n, ignored=dict(counts), by_sign={})
    arrays = {}
    for sign, total in totals.items():
        if not total.active:
            info["by_sign"][sign] = dict(reasons=["empty_tic"])
            continue
        arrays[sign], metrics = total.finish()
        metrics["functions"] = sorted(functions[sign])
        if len(functions[sign]) != 1:
            metrics["reasons"].append("unresolved_functions")
        info["by_sign"][sign] = metrics
    return arrays, info


def run(job):
    path, out = job
    dest = out / (key(path) + ".npz")
    try:
        stat = os.stat(path)
        if dest.exists() and not dest.with_suffix(".error").exists():
            with np.load(dest, allow_pickle=False) as cached:
                prior = json.loads(str(cached["meta"]))
            if prior["mtime"] == stat.st_mtime_ns and prior["size"] == stat.st_size:
                return "cached", 0
        with open(path, "rb", buffering=1024*1024) as f:
            arrays, info = inspect(f)
        area.require(stat.st_mtime_ns == os.stat(path).st_mtime_ns and
                     info["size"] == stat.st_size, "file_changed")
        info["mtime"] = stat.st_mtime_ns
        tmp = dest.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(tmp, meta=json.dumps(info, sort_keys=True), **arrays)
        tmp.replace(dest)
        dest.with_suffix(".error").unlink(missing_ok=True)
        return "parsed", stat.st_size
    except Exception as exc:
        reason = str(exc) if isinstance(exc, ValueError) and re.fullmatch(
            "[a-z_]+", str(exc)) else type(exc).__name__
        dest.with_suffix(".error").write_text(reason + "\n")
        return reason, 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("requests", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    paths = {}
    for line in args.requests.read_text().splitlines():
        row = json.loads(line)
        validate(row)
        paths[row["path"]] = args.out
    start, n, tally = time.monotonic(), 0, Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (status, size) in enumerate(pool.map(run, paths.items()), 1):
            tally[status] += 1
            n += size
            if i % 50 == 0 or i == len(paths):
                print(i, len(paths), dict(tally), n, round(time.monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
