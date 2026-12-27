"""Read-only CPU within-study comparison for the already released development cohorts.

For Spain this is a NEW post-release analysis of PRE vs CONTROL. Reconcile
the archived visit manifest to the previously published baseline roster.
Never run the unseal operation, open its protected outcome file, reuse the
blind-test margins, or change any M4/M5 artifact. Run as a module.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from masslinker_latent.fm.evaluation import briefing_within as within
from masslinker_latent.fm.evaluation.lung_release import intensity
from masslinker_latent.fm.evaluation.spain_intake import INVENTORY, amended_records, digest, pin, require

SEVEN = ("MTBLS6990", "ST003740", "MTBLS12985", "MSV000087756", "Zenodo15409053",
         "MTBLS1839", "MTBLS3628")
HZ, ES = "ST004767", "MSV000092213"
STUDIES = SEVEN + (HZ, ES)
SIZES = (151, 63, 40, 17, 255, 138, 29, 101, 80)


def verified(path, sha):
    pin(path, sha)
    return path


def read(path, sha):
    return json.loads(verified(path, sha).read_bytes())


def table(path, sha):
    with verified(path, sha).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def repository(root):
    """All inputs are private. Return hashes as opaque alignment keys, never covariates."""
    d = root / "phase0_baseline_20261226"
    q = root / "pathway_coverage_20261226/measure"
    t = root / "study_direction_pathways_20261205"
    h = root / "locked_pathway_20261226/holdout"
    hdr = read(q/"manifest.json", "6beff83b728b2d61777885419f2e6de33c620c2e6cec4f03e16ab0634c2ab7bf")
    names, path = [], []
    for f in ("clinical.npz", "hz.npz"):
        with np.load(verified(q/f, hdr["outputs"][f]), allow_pickle=False) as z:
            names.extend(z["ids"].tolist())
            path.append(z["desc"])
    require(len(set(names)) == len(names) == 794, "technical keys")
    e = d/"full7_v1/encoded"
    info = read(e/"verified.json", "a429354389d3f5c272b6193bd60a2f3ccd7b765b0d3c03161875e7d9ce07e859")
    require(hashlib.sha256("".join(names).encode()).hexdigest() == info["order_sha256"], "order")
    site, area = [np.load(verified(e/k, info["outputs"][k]), allow_pickle=False)
                  for k in ("site.npy", "area.npy")]
    src = read(t/"来源核验.json", "2d8225c49bf72e7ae61413cee717e200f97d656324e6e53dc3cf4bbadd5683c2")
    a = {r["sha"]: r for r in src["rows"]}
    c = {r["sha"]: r for r in table(root/"condition_train_20261225/audit/逐谱标识.csv",
                                   "e68440fe7d8e6b41b8621ab552a3376e6a1be9d19a6a086e53db64b03352eb44")}
    require(set(c) == set(names[:693]) and len(a) == len(src["rows"]), "seven-study binding")
    require(len({a[x]["canonical"] for x in c}) == 693, "canonical copies")
    y, groups = [], []
    x = np.zeros((794, 1828, 60), np.float32)
    with np.load(verified(t/"studies.npz", src["packet"]), allow_pickle=False) as z:
        lookup = {key: i for i, key in enumerate(z["sha"])}
        ptr, windows, values = z["ptr"], z["windows"], z["values"]
        for i, key in enumerate(names[:693]):
            require(a[key]["study"] == c[key]["study"] == site[i], "wrong study")
            require(int(c[key]["label"]) == int(a[key]["label"]), "label audit")
            j = lookup[key]
            sl = slice(*ptr[j:j+2])
            x[i, windows[sl]] = values[sl]
            y.append(int(c[key]["label"]))
            groups.append(a[key]["subject"])
    lock = read(h/"verification.json", "226b0e4ea3620450a2ae87758f899a5bdafb28307d7084014a63bb381bf2efcd")["inputs"]
    local = {r["positive"]: r for r in read(h/"identity.json", lock["identity.json"])["rows"]}
    labs = {r["sha"]: int(r["label"]) for r in table(h/"labels.csv", lock["labels.csv"])}
    with np.load(verified(h/"positive.npz", lock["positive.npz"]), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], names[693:])
        x[693:] = z["x"]
    require(set(names[693:]) == set(labs), "Hangzhou binding")
    for key in names[693:]:
        groups.append(local[key]["registry"])
        y.append(labs[key])
    require(sum(y[:693]) == 375 and sum(y[693:]) == 50, "clinical denominators")
    return np.array(names), site, np.asarray(groups), np.array(y), x, np.vstack(path), area


def polar(root):
    d = root/"phase0_baseline_20261226"
    p = d/"m5_spain_v1"
    v = p/"private"
    q = root/"pathway_coverage_20261226/measure"
    hdr = read(q/"manifest.json", "6beff83b728b2d61777885419f2e6de33c620c2e6cec4f03e16ab0634c2ab7bf")
    pin(q/"geometry.npz", hdr["outputs"]["geometry.npz"])
    src = verified(q/"pathpool.py", "8aed3fd5ed2008856ca9e8bde4814d2144fb7111a6510326b2b0b7a628e017f7")
    spec = importlib.util.spec_from_file_location("archived_p", src)
    pooled = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pooled)
    listing = read(d/"m5_candidates_v1/massive/files_MSV000092213.json", INVENTORY)
    visits = amended_records(listing)[0]["POLAR"]
    intake = read(v/"intake.json", "c2647d45d04dc8485c3edd9e8156f59227b05edd082bde42bbc66ea6448fd2ca")
    baseline = read(v/"roster.json", intake["pins"]["roster.json"])["POLAR"]["baseline"]
    files = read(v/"inputs.json", intake["pins"]["inputs.json"])
    receipt = read(p/"phase_a/receipt.json",
                   "746e59a7b8bb7dca2c1e23ea25db7a135767ecfd3e82e29a1bc670b24e94b4a9")
    locked = read(p/"phase_a/input_lock.json", receipt["files"]["input_lock.json"])["front"]
    mapping = {locator: (code, int(visit == "PRE")) for code, (visit, locator, _) in visits.items()
               if visit in ("PRE", "CONTROL")}
    require(len(mapping) == len(baseline) == 80 and set(mapping) ==
            {files[k]["locator"] for k in baseline}, "baseline mismatch")
    x, path, area, groups, y = [], [], [], [], []
    for k in baseline:
        f = v/"front"/k/"front.npz"
        with np.load(verified(f, locked[k]), allow_pickle=False) as z:
            require(z["sha"].item() == k and z["mode"].item() == "positive", "input identity")
            raw = z["x"]
            fit = z["high"]
            np.testing.assert_array_equal(fit, (raw[:, :20] != 0).any(1))
            w = np.flatnonzero(fit)
            val, loc, _ = pooled.measurements(w, raw[w])
            path.append(pooled.pool(w, val, loc, details=True)[1])
            x.append(raw)
            area.append(z["area"])
        code, label = mapping[files[k]["locator"]]
        y.append(label)
        groups.append(code)
    require(len(set(groups)) == 80 and sum(y) == 47, "visit counts")
    return (np.array(baseline), np.full(80, ES), np.array(groups), np.array(y), np.stack(x),
            np.stack(path), np.stack(area))


def run(it):
    i, y, groups, raw, path, area = it
    n = len(y)
    require(raw.shape == (n, 1828, 60) and path.shape == (n, 256, 9) and
            area.shape == (n, 8192) and n == SIZES[i], "feature shapes")
    blocks = [raw.reshape(n, -1), path.reshape(n, -1), intensity(area)]
    with threadpool_limits(limits=1):
        scores, sizes = within.out_of_fold(blocks, y, groups, within.SEED+i)
        result = within.statistics(y, groups, scores, 26001227+i)
    for j, score in enumerate(scores.T):
        cmp = confusion_matrix(y, score >= 0, labels=[1, 0])
        np.testing.assert_array_equal(cmp.T.ravel(), result[1][j])
        expect = (roc_auc_score(y, score), np.mean(y == (score >= 0)), balanced_accuracy_score(y, score >= 0))
        np.testing.assert_allclose(result[0][j, 0], expect, atol=1e-12, rtol=0)
    return i, result, dict(queries=sizes, groups=len(set(groups)), cases=int(y.sum()))


def jobs(root):
    seen, canonical = set(), set()
    for source in (repository, polar):
        names, site, groups, y, raw, path, area = source(root)
        for s in dict.fromkeys(site):
            ix = np.flatnonzero(site == s)
            require(not seen.intersection(names[ix]), "repeated file")
            seen.update(names[ix])
            for spectrum in area[ix]:
                h = hashlib.sha256(spectrum.tobytes()).digest()
                require(h not in canonical, "repeated spectrum")
                canonical.add(h)
            yield STUDIES.index(s), y[ix], groups[ix], raw[ix], path[ix], area[ix]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 10), default=3)
    opts = p.parse_args()
    os.umask(0o077)
    opts.out.mkdir(parents=True, exist_ok=True)
    results, audit = {}, {}
    with ProcessPoolExecutor(opts.workers) as pool:
        for i, result, counts in pool.map(run, jobs(opts.reports)):
            results[STUDIES[i]] = result
            audit[STUDIES[i]] = counts
    require(set(results) == set(STUDIES), "missing study")
    all_sites = within.combine(list(results.values()))
    results["seven"] = within.combine([results[k] for k in SEVEN])
    results["all"] = all_sites
    aggregate = {k: within.summary(v) for k, v in results.items()}
    for name, payload in (("folds", audit), ("aggregate", aggregate)):
        dest = opts.out/(name+".json")
        dest.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)+"\n")
        print(name, digest(dest))


if __name__ == "__main__":
    main()
