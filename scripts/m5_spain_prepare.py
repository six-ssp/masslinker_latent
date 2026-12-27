"""MSV000092213 Phase A. Only technical records and masked rosters enter encoding."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masslinker_latent.data import read_xlsx, collapse_groups
from masslinker_latent.fm.evaluation.mzdata_intake import iter_mzdata
from masslinker_latent.fm.evaluation.spain_intake import (
    PANELS, RAG, digest, pin, put, require, seal_intake,
)
from masslinker_latent.fm.evaluation.untargeted import accumulate

ENCODER = "2b4e87fa9cdda7a14faf92507bc5cd57ced9d1e537173fb511bd0c62f906b69d"
SCHEMA = "469d76f65d776c767d75e9f1a6993e1273806aa5a0b1f8fab7124068f0becc4a"
PROTON = 1.0072764665789


def load(path):
    return json.loads(path.read_bytes())


def range_evidence(path):
    """Per-scan extrema that change are not a fixed instrument declaration."""
    values = set()
    with path.open("rb") as stream:
        tail = b""
        while block := stream.read(1 << 18):
            joined = tail + block
            values.update(re.findall(rb'<spectrumInstrument[^>]*mzRangeStart="([^"]+)"'
                                     rb'[^>]*mzRangeStop="([^"]+)"', joined))
            if len(values) > 1:
                return None
            tail = joined[-1024:]
    return tuple(map(float, values.pop())) if values else None


def sidecar(stream, bounds, limits):
    """Exact sidecar of the development replay plus non-overlapping TIC accounting."""
    hits = np.zeros((2, len(bounds)), dtype=np.int32)
    within = 0.
    peaks = []
    # Count an ion only once across overlapping open windows.
    lower, upper = (np.sort(bounds[:, j]) for j in (0, 1))

    def observe():
        nonlocal within
        for time, x, y in stream:
            for row, cut in enumerate((0, 1000)):
                a = x[y > cut]
                if not (np.diff(a) >= 0).all():
                    a = np.sort(a)
                hits[row] += (a.searchsorted(bounds[:, 0], "right") <
                              a.searchsorted(bounds[:, 1], "left"))
            positive = y > 0
            x0 = x[positive]
            peaks.append(x0)
            matched = lower.searchsorted(x0, "left") > upper.searchsorted(x0, "right")
            within += y[positive][matched].sum(dtype=np.float64)
            yield time, x, y

    bins = accumulate(observe())
    require(bins["tic"] > 0, "empty positive acquisition")
    total, strong = hits
    seen, high = total > 0, strong > 0
    valid = np.ones(len(bounds), dtype=bool)
    coverage = valid.copy()
    if limits is not None:
        coverage &= (bounds[:, 0] >= limits[0]) & (bounds[:, 1] <= limits[1])
    require(coverage.any() and not np.any(seen & ~coverage), "inconsistent declared range")
    data = dict(mode="positive", valid=valid, coverage=coverage, high=high, seen=seen,
                hits=total, strong=strong, raw_hits=total, raw_strong=strong, weak=seen & ~high,
                scans=np.int32(bins["scans"]), area=bins["area"], tic=bins["tic"])
    mz = np.quantile(np.concatenate(peaks), [.05, .5, .95])
    physical = dict(scans=bins["scans"], bins=int((bins["area"] > 0).sum()),
                    mz05=mz[0], mz50=mz[1], mz95=mz[2], in_window=within / bins["tic"],
                    seen=int(seen.sum()), strong=int(high.sum()), coverage=int(coverage.sum()),
                    fixed_range=int(limits is not None))
    return data, physical


def one(args):
    private, exe, key, entry = args
    directory = private/"front"/key
    stored = directory/"verified.json"
    if stored.exists():
        meta = load(stored)
        pin(directory/"front.npz", meta["feature"])
        require(meta["key"] == key and meta["inputs"] == entry and meta["encoder"] == ENCODER
                and meta["script"] == digest(__file__), "untrusted resume")
        return meta["physical"]
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    locator = entry["locator"]
    require(re.fullmatch("[a-f0-9]{64}", locator), "bad locator")
    source = private/"raw"/(locator+".xml")
    mzml = private/"decoded"/(locator+".mzML")
    pin(mzml, entry["mzml"])
    schema = load(ROOT/"assets/schema.json")
    bounds = np.array([r["window"] for r in schema["groups"]], float) + PROTON
    signals, physical = sidecar(iter_mzdata(source, expected_sha256=key),
                                bounds, range_evidence(source))
    require(physical["scans"] == entry["scans"], "inconsistent scan count")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        inp, out = Path(tmp)/"input", Path(tmp)/"out"
        inp.mkdir()
        os.link(mzml, inp/"sample.mzML")
        with (directory/"encode.log").open("wb") as f:
            subprocess.run([str(exe), str(inp), str(out), "positive", str(ROOT/"encoder/data"),
                            "--method", "ridge", "--intensity-min", "1000"],
                           stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1200)
        x, valid = collapse_groups(read_xlsx(out/"sample/sample.xlsx", schema), schema)
        require(x.shape == (1828, 60) and valid.all() and np.isfinite(x).all(), "RBF import")
        physical["fit"] = int((x[:, :20] != 0).any(axis=1).sum())
        feature = Path(tmp)/"front.npz"
        np.savez(feature, x=x, sha=key, **signals)
        feature.chmod(0o400)
        feature.replace(directory/"front.npz")
    put(stored, dict(feature=digest(directory/"front.npz"), physical=physical, inputs=entry,
                     encoder=ENCODER, script=digest(__file__), key=key))
    return physical


def block_outcomes(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and "outcomes" in os.fsdecode(args[0]):
        raise PermissionError("labels sealed")


def encode(root, receipt, workers):
    sys.addaudithook(block_outcomes)
    private = root/"private"
    pin(private/"intake.json", receipt)
    pin(root/"rag/denied.json", RAG)
    meta = load(private/"intake.json")
    for name in ["inputs.json", "roster.json"]:
        pin(private/name, meta["pins"][name])
    inputs, roster = map(load, (private/"inputs.json", private/"roster.json"))
    exe = root.parent/"m5_intake_v1/cpp/build/msi_linker"
    pin(exe, ENCODER)
    pin(ROOT/"assets/schema.json", SCHEMA)
    require("MASSLINKER_REPLAY_FIXED_CACHE:BOOL=ON" in (exe.parent/"CMakeCache.txt").read_text(),
            "incorrect C++ replay mode")
    keys = sorted(inputs)
    with ProcessPoolExecutor(workers) as pool:
        records = {}
        for i, v in enumerate(pool.map(one, ((private, exe, k, inputs[k]) for k in keys)), 1):
            records[keys[i-1]] = v
            if i % 20 == 0:
                print("C++", i, len(keys), flush=True)
    summary = {}
    for panel in PANELS:
        ids = roster[panel]["baseline"] + roster[panel]["followup"]
        vals = [records[k] for k in ids]
        summary[panel] = dict(
            n=len(vals), scans=sum(v["scans"] for v in vals),
            fixed=sum(v["fixed_range"] for v in vals),
            quantiles={k: np.quantile([v[k] for v in vals], [.25, .5, .75]).tolist()
                       for k in vals[0] if k != "fixed_range"})
    pin(exe, ENCODER)
    print("physical", put(private/"physical.json", summary), flush=True)


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["seal", "encode"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--intake-sha")
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    if opt.stage == "seal":
        listing = root.parent/"m5_candidates_v1/massive/files_MSV000092213.json"
        print("intake", seal_intake(root, listing))
    else:
        encode(root, opt.intake_sha, opt.workers)


if __name__ == "__main__":
    main()
