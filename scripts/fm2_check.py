"""Additional label-free cross-check against technical duplicates with changed intensity units."""
import argparse
import json
from pathlib import Path

import numpy as np

from masslinker_latent.fm2 import bind, pack
from masslinker_latent.fm2.area import require


def roots(x):
    x = np.asarray(x, dtype=np.float64)
    total = x.sum(axis=1, keepdims=True)
    require(x.ndim == 2 and np.isfinite(total).all() and (total > 0).all() and (x >= 0).all(),
            "invalid_area")
    return np.sqrt(x / total)


def closest(a, b, chunk=128):
    """Squared Hellinger distance after unit-sum normalization, independent of TIC magnitude."""
    y = roots(b)
    best, near = 1., 0
    for i in range(0, len(a), chunk):
        x = roots(a[i:i+chunk])
        distances = np.maximum(0., 1. - x @ y.T)
        near += int((distances <= 1.e-8).sum())
        best = min(best, float(distances.min()))
    return dict(min_squared_hellinger=best, near_pairs=near)


def withheld(full, front, breast):
    with np.load(breast, allow_pickle=False) as f:
        bank = [np.load(full, allow_pickle=False), f["area"]]
    require([a.shape for a in bank] == [(794, 8192), (348, 8192)], "frozen_counts")
    for p in sorted(front.rglob("*.npz")):
        with np.load(p, allow_pickle=False) as f:
            bank.append(f["area"].reshape(1, 8192))
    result = np.vstack(bank)
    require(result.shape == (1472, 8192), "known_reference_count")
    return result


def checked(rows, references, deny):
    require({bind.area_sha(row) for row in references} == deny["areas"], "reference_mismatch")
    train, val = (np.stack([r["vector"] for r in rows if r["split"] == group])
                  for group in ("train", "val"))
    report = dict(train_val=closest(train, val), train_reference=closest(train, references),
                  val_reference=closest(val, references))
    require(not any(v["near_pairs"] for v in report.values()), "possible_reexport_review_required")
    return report


def main():
    p = argparse.ArgumentParser()
    for s in ("root", "full", "front", "breast"):
        p.add_argument("--" + s, type=Path, required=True)
    args = p.parse_args()
    d = args.root
    deny = {k: set(v) for k, v in json.loads((d/"exclude.json").read_text()).items()}
    rows, report = pack.assemble(bind.rows(d/"manifest.jsonl"), d/"stage", deny,
                                 {"ST003780": d/"waters", "ST004066": d/"zipstage"})
    refs = withheld(args.full, args.front, args.breast)
    result = checked(rows, refs, deny)
    result["rows"] = pack.rows_sha(rows)
    result["manifest"] = pack.sha(d/"manifest.jsonl")
    result["excluded"] = pack.sha(d/"exclude.json")
    result["summary"] = pack.digest(pack.lines([report]).encode())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
