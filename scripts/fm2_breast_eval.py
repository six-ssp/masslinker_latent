"""CPU-only breast M1 readout. Use private paths for every input and output.

Run with python -m scripts.fm2_breast_eval --area ... --four ... --audit ... --out ...
The CPU extractor must first complete all 348 original-file identity checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm.evaluation.fm2_breast_eval import (
    METRICS, SIDES, SIZES, STUDIES, TRACKS, make_study, predict_fold, reference_panels, resample,
)

# Only aggregate archive digests, never a sample digest.
PINS = {
    "area.npz": "7febec379830ec7a74ff95a854bae99dc1ab37cc13c5773e3d80b532e6758ee6",
    "labels.npz": "83c503614ed80ffb46b4985f5b0e5d99be8e343452169f0664a688ea897e86d1",
    "scores.npz": "db579e68455c6db8534ed64ad1f9720fc9396fa020e6e1d04d04f455391a4305",
    "inputs.json": "99bbea1422b7cacfd8e6efbfcfad24b80256542b84a33f60a71b453e63a7148d",
    "timeline.json": "0284028015a8650df65eafd15cc8161b1c0401d22fb48e38367708c9b7ad0d3e",
}


def digest(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.name in PINS and sha != PINS[path.name]:
        raise ValueError("frozen archive mismatch")
    return sha


def validate(area, ids, study, labels):
    n = sum(SIZES)
    if (area.shape != (n, 8192) or area.dtype.kind != "f" or not np.isfinite(area).all()
            or (area < 0).any() or not (area > 0).any(axis=1).all()):
        raise ValueError("incomplete or invalid 0.5 Da cache")
    if (len(np.unique(ids)) != n or not np.array_equal(study, np.repeat(STUDIES, SIZES))
            or not np.array_equal(ids, labels["ids"]) or not np.array_equal(study, labels["study"])):
        raise ValueError("roster or study changed")


def predict(area, ids, study, y):
    groups = {s: make_study(s, ids[study == s], area[study == s]) for s in STUDIES}
    folds, audit = {}, {}
    for name, target in groups.items():
        sources = [g for s, g in groups.items() if s != name]
        source_y = {g.name: y[study == g.name] for g in sources}
        folds[name], cuts = predict_fold(sources, source_y, target)
        refs = reference_panels(target.ids, STUDIES.index(name))
        breadth = {}
        for n in (5, 10):
            counts = [len(np.unique(r[:, :n])) for r in refs.transpose(1, 0, 2)]
            breadth[str(n)] = [min(counts), float(np.median(counts)), max(counts)]
        audit[name] = dict(cuts=cuts, changed=target.changed, movable=target.movable,
                           reference_min_median_max=breadth)
    return {k: np.concatenate([folds[s][k] for s in STUDIES]) for k in folds[STUDIES[0]]}, audit


def dates(root, labels):
    """Only used after the model margins have been rendered and frozen."""
    inputs = root / "native_pathway_compression_20261127_v2" / "inputs.json"
    timeline = root / "MSV000097229_full_clock_20261122_v1" / "timeline.json"
    for f in (inputs, timeline):
        digest(f)
    slots = np.array(json.loads(inputs.read_bytes())["roster"][STUDIES[-1]], int)
    mapping = {r["slot"]: r["local_wall_clock"][:10] for r in json.loads(timeline.read_bytes())}
    days = np.array([mapping[i] for i in slots])
    y = labels.astype(bool)
    if not np.array_equal(slots < 101, y) or (days[y, None] == days[~y]).sum() != 562:
        raise ValueError("MSV timeline alignment")
    return days


def interval(x):
    valid = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(valid, [.025, .975])
    return dict(value=x[0], low=lo, high=hi, draws=len(valid))


def summarize(y, study, scores, days):
    results = {}
    for j, s in enumerate(STUDIES):
        at = study == s
        margins = {k: v[at] for k, v in scores.items()}
        results[s] = resample(y[at], margins, j, days=days if s == STUDIES[-1] else None)
    for group, weights in (("weighted", SIZES), ("macro", None)):
        results[group] = {
            k: np.average([results[s][k][:, :4] for s in STUDIES], axis=0, weights=weights)
            for k in results[STUDIES[0]]
        }
    out = {}
    for group, data in results.items():
        for track in TRACKS:
            real = data["real_" + track]
            for baseline in [side + "_" + track for side in SIDES] + ["direct", "narrow_real"]:
                data[track + "_minus_" + baseline] = real - data[baseline]
        names = METRICS + ("same_day", "other_day") if group == STUDIES[-1] else METRICS
        out[group] = {k: {m: interval(x) for m, x in zip(names, values.T)} for k, values in data.items()}
    return out


def run(args):
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    label_file = args.four / "labels.npz"
    receipt = {"cache": digest(args.area), "labels": digest(label_file), "inputs": PINS}
    if receipt["cache"] != PINS["area.npz"]:
        raise ValueError("expected the fixed 348-acquisition extraction")
    with np.load(args.area, allow_pickle=False) as z, np.load(label_file, allow_pickle=False) as labels:
        area, ids, study = z["area"], z["ids"], z["study"]
        validate(area, ids, study, labels)
        y = labels["y"]
    pred, receipt["audit"] = predict(area, ids, study, y)
    if digest(args.area) != receipt["cache"]:
        raise ValueError("cache changed during scoring")
    private = args.out / "private_margins.npz"
    with private.open("xb") as fp:
        np.savez_compressed(fp, **pred)
    receipt["predictions"] = digest(private)
    (args.out / "prediction_receipt.json").write_text(json.dumps(receipt, indent=2))
    # Old predictions, calendar and test labels enter the metrics only.
    old_file = args.four / "scores.npz"
    digest(old_file)
    with np.load(old_file, allow_pickle=False) as old:
        np.testing.assert_array_equal(ids, old["ids"])
        for k in ("direct", "narrow_real"):
            pred[k] = old["margins"][:, list(old["methods"]).index(k)]
    days = dates(args.audit, y[study == STUDIES[-1]])
    stats = summarize(y, study, pred, days)
    summary = args.out / "aggregate.json"
    summary.write_text(json.dumps(stats, allow_nan=False, indent=2))
    print("Summary SHA-256", digest(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("area", "four", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
