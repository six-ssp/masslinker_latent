"""CPU evaluation on the two *known* Spanish panels after FM2 checkpoint lock.

`prepare` is a technical pass and only reads blinded input receipts. The later
`predict` step gets development outcomes only. `evaluate` aligns the historical
visit audit after sealing new scores. Never invoke the M5 unseal driver.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm.evaluation import source_cut
from masslinker_latent.fm.evaluation.lung_release import intensity
from masslinker_latent.fm.evaluation.spain_intake import (
    INVENTORY, amended_records, digest, pin, put, require,
)
from masslinker_latent.fm.evaluation.spectrum_controls import swap_values

PANELS = {"POLAR": 80, "APOLAR": 81}
SITES = ("MTBLS6990", "ST003740", "MTBLS12985", "MSV000087756", "Zenodo15409053")
COUNTS = (151, 63, 40, 17, 255)
BUDGET = {0: "single", 5: "ref5", 10: "ref10"}
INTAKE = "c2647d45d04dc8485c3edd9e8156f59227b05edd082bde42bbc66ea6448fd2ca"
RECEIPT = "746e59a7b8bb7dca2c1e23ea25db7a135767ecfd3e82e29a1bc670b24e94b4a9"
RELEASE = "6c94533ffa86484e59148b010427c782164f43dce562ba3b97bae00b9226920e"
ENCODED = "a429354389d3f5c272b6193bd60a2f3ccd7b765b0d3c03161875e7d9ce07e859"


def read(path, expected):
    pin(path, expected)
    return json.loads(path.read_bytes())


def baseline(root):
    private = root / "m5_spain_v1/private"
    intake = read(private / "intake.json", INTAKE)
    roster = read(private / "roster.json", intake["pins"]["roster.json"])
    result = {}
    for arm, n in PANELS.items():
        keys = sorted(roster[arm]["baseline"])
        require(len(keys) == len(set(keys)) == n, "baseline roster")
        require(set(keys).isdisjoint(roster[arm]["followup"]), "technical alias")
        result[arm] = keys
    require(set(result["POLAR"]).isdisjoint(result["APOLAR"]), "duplicate acquisition")
    return result


def swap(area, seed):
    out, _ = swap_values(area, np.zeros_like(area), np.zeros(len(area), int),
                         seed=12270700 + seed)
    require(np.array_equal(out > 0, area > 0), "changed mask")
    require(np.array_equal(np.sort(out, axis=0), np.sort(area, axis=0)), "changed values")
    return out


def prepare(root, dest):
    """Write two positive MS1 matrices in the original order, then perturb within panel."""
    private = root / "m5_spain_v1/private"
    phase = root / "m5_spain_v1/phase_a"
    proof = read(phase / "receipt.json", RECEIPT)
    require(proof["lung"] == RELEASE, "wrong quantitative reference")
    locked = read(phase / "input_lock.json", proof["files"]["input_lock.json"])["front"]
    matrices = []
    for keys in baseline(root).values():
        rows = []
        for key in keys:
            path = private / "front" / key / "front.npz"
            pin(path, locked[key])
            with np.load(path, allow_pickle=False) as data:
                require(str(data["sha"].item()) == key and str(data["mode"].item()) == "positive",
                        "technical order or polarity")
                rows.append(data["area"])
        matrix = np.stack(rows)
        require(matrix.shape == (len(keys), 8192) and np.isfinite(matrix).all()
                and (matrix >= 0).all() and matrix.any(1).all(), "bad blind input")
        matrices.append(matrix)
    expanded = {"real": np.vstack(matrices), "polarity": np.ones(sum(PANELS.values()), np.int64)}
    for j in range(3):
        expanded[f"swap{j}"] = np.vstack([swap(a, j) for a in matrices])
    dest.mkdir(exist_ok=True, parents=True, mode=0o700)
    hashes = {}
    for name, arr in expanded.items():
        path = dest / (name + ".npy")
        with path.open("xb") as f:
            np.save(f, arr, allow_pickle=False)
        hashes[path.name] = digest(path)
    print("Area receipt", put(dest / "areas.json", hashes))


AREAS = "a7722f24269361831d32906f9c1264a189daf3bedcc97fdd944364b7fd5376c8"
LABEL_TABLE = "e68440fe7d8e6b41b8621ab552a3376e6a1be9d19a6a086e53db64b03352eb44"
METRICS = "6c98bd964a19195fbcee2690358e1b39e9f1f24a7b129b5b2dd0f67a53891dbf"


def refs(names):
    """Replay sorted M5 20-draw permutations, always excluding the query."""
    n = len(names)
    require(len(set(names)) == n and n >= 11, "nonunique reference pool")
    order = np.argsort(names)
    rng = np.random.default_rng([962261, 0, 0])
    take = np.empty((20, n, 10), dtype=int)
    for draw in take:
        p = order[rng.permutation(n)]
        for i in range(n):
            draw[i] = p[p != i][:10]
    return take


def source(root, roster):
    """Recover the three M5 primary and two auxiliary source sets after lock."""
    base = root / "full7_v1/encoded"
    manifest = read(base / "verified.json", ENCODED)
    for name in ("area.npy", "site.npy", "polarity.npy"):
        pin(base / name, manifest["outputs"][name])
    from .eval_seven import load_roster
    development = load_roster(root)
    keys = development.ids
    require(hashlib.sha256("".join(keys).encode()).hexdigest() == manifest["order_sha256"]
            and len(set(keys)) == len(keys) == 794, "development order")
    require(set(keys).isdisjoint(k for panel in roster.values() for k in panel),
            "source and target overlap")
    sites = np.load(base / "site.npy", allow_pickle=False)
    selected = np.concatenate([np.flatnonzero(sites == s) for s in SITES])
    require(set(selected) == set(range(526)), "changed development set")
    np.testing.assert_array_equal(sites[selected], np.repeat(SITES, COUNTS))
    require((np.load(base / "polarity.npy", allow_pickle=False)[selected] == 1).all(),
            "development polarity")
    # Every inner validation is a complete primary site. Reusing a rotation
    # is therefore allowed only when every row in its donor study is in train.
    for i in range(3):
        train, q, n = development.folds[0, i, 2]
        require(set(train) == set(selected) - set(q)
                and set(train[n:]) == set(selected[254:])
                and set(q) == set(selected[sites[selected] == SITES[i]]), "different M5 source split")
    lookup = {keys[i]: j for j, i in enumerate(selected)}
    labels = np.full(len(selected), -1, int)
    path = root.parent / "condition_train_20261225/audit/逐谱标识.csv"
    pin(path, LABEL_TABLE)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["sha"] not in lookup:
                continue
            i = lookup[row["sha"]]
            require(labels[i] < 0 and sites[selected[i]] == row["study"]
                    and row["label"] in ("0", "1"), "ambiguous development label")
            labels[i] = int(row["label"])
    require((labels >= 0).all(), "incomplete development fold")
    area = np.load(base / "area.npy", allow_pickle=False, mmap_mode="r")
    return selected, labels, sites[selected], area[selected]


def historical(root, roster):
    """Read sealed quantitative scores, never outcomes. Keep both extracts separate."""
    phase = root / "m5_spain_v1/phase_a"
    proof = read(phase / "receipt.json", RECEIPT)
    expected = {}
    for arm, keys in roster.items():
        file = phase / (arm + ".npz")
        pin(file, proof["files"][file.name])
        with np.load(file, allow_pickle=False) as data:
            np.testing.assert_array_equal(keys, data["keys"])
            np.testing.assert_array_equal(refs(keys), data["references"])
            hist = expected[arm] = {"gate": data["z_g"]}
            for tag in BUDGET.values():
                hist["raw_" + tag] = data["z_b_" + tag]
                hist["a0_" + tag] = data["a0_" + tag]
                np.testing.assert_allclose(.5 * (hist["raw_" + tag] + hist["gate"]),
                                           hist["a0_" + tag], rtol=0, atol=1.e-12)
    return expected


def gram(*blocks):
    """Dot products only. Centering, block scales and normalization belong to the fit."""
    require(blocks and all(a.ndim == 2 and a.shape[1] == blocks[0].shape[1] for a in blocks),
            "incompatible design")
    n = sum(map(len, blocks))
    out = np.zeros((n, n), dtype=np.float64)
    for start in range(0, blocks[0].shape[1], 8192):
        x = np.vstack([b[:, start:start+8192] for b in blocks]).astype(np.float64)
        require(np.isfinite(x).all(), "nonfinite embeddings")
        out += x @ x.T
    return out


def fit_readout(grams, y, sites, roster, *, training_swap=False):
    """OOF scales on three primary studies only, cut on untouched validation.

    Rows are fit, optional unperturbed validation bank (same order), then queries.
    Sites are each wholly in or out of every inner fold. The same within-site
    rotation may be reused whenever the entire site is on the fit side.
    """
    from .eval_seven import score

    n = len(sites)
    fit = np.arange(n)
    offset = n if training_swap else 0
    size = n + offset + sum(map(len, roster.values()))
    require(len(y) == n and all(g.shape == (size, size) for g in grams), "fit dimensions")
    ordered = np.concatenate([sites[sites == s] for s in SITES])
    require(set(sites) == set(SITES) and np.array_equal(sites, ordered), "source role order")
    n_primary = int(np.isin(sites, SITES[:3]).sum())
    inner = []
    for held in SITES[:3]:
        tr, q = fit[sites != held], fit[sites == held]
        scores = score(grams, tr, q + offset, y[tr], sites[tr], n_primary - len(q))
        inner.append((scores[0], y[q]))
    cut = source_cut(inner)
    scale = float(np.concatenate([v for v, _ in inner]).std())
    require(np.isfinite(scale) and scale > 1.e-12, "collapsed calibration")
    result = {}
    start = n + offset
    for arm, keys in roster.items():
        idx = np.arange(start, start + len(keys))
        scores = score(grams, fit, idx, y, sites, n_primary, refs(keys))
        result[arm] = {}
        for budget, tag in BUDGET.items():
            v = scores[budget]
            require(v.shape == ((20, len(keys)) if budget else (len(keys),))
                    and np.isfinite(v).all(), "unexpected predictions")
            margins = (v - cut) / scale
            result[arm][tag] = margins.mean(0) if budget else margins
        start += len(keys)
    return result, dict(cut=cut, sd=scale)


def predict(root, dest, lock):
    """All readouts are fixed before the known external visit ledger is read."""
    exports, inputs = verify_exports(dest, lock)
    roster = baseline(root)
    expected = historical(root, roster)
    selected, y, sites, src = source(root, roster)
    for name, fingerprint in read(dest / "areas.json", AREAS).items():
        pin(dest / name, fingerprint)
    output = {s: {} for s in PANELS}
    seven = dest.parent / "seven"
    files = [seven / name for name in ("epoch0.npy", "pretrained.npy")]
    files += [dest / f"z_{tag}.npy" for tag in ("epoch0", "real", "swap0", "swap1", "swap2")]
    raw = gram(intensity(src), intensity(np.load(dest / "real.npy", allow_pickle=False)))
    calibration = {}
    gap = 0.

    def run(name, grams, training_swap=False):
        nonlocal gap
        preds, cal = fit_readout(grams, y, sites, roster, training_swap=training_swap)
        calibration[name] = cal
        for arm, table in preds.items():
            for tag, margin in table.items():
                output[arm][name + "_" + tag] = margin
                if name == "raw":
                    ref = expected[arm]["raw_" + tag]
                    gap = max(gap, float(np.max(np.abs(margin - ref))))
                    np.testing.assert_allclose(margin, ref, rtol=0, atol=1.e-8)
                    output[arm]["a0_" + tag] = expected[arm]["a0_" + tag]
                if name == "fm":
                    output[arm]["fm_gate_" + tag] = .5 * (margin + expected[arm]["gate"])

    def features(file, length):
        z = np.load(file, mmap_mode="r", allow_pickle=False)
        require(z.dtype == np.float32 and z.ndim == 2 and z.shape[1] == 384*256
                and z.shape[0] >= length, "latent shape")
        return z

    run("raw", (raw,))
    epoch0 = features(files[0], 794)
    fm = features(files[1], 4*794)
    run("epoch0", (gram(epoch0[selected], features(files[2], 161)),))
    db = fm[selected]
    real = features(files[3], 161)
    deep = gram(db, real)
    run("fm", (deep,))
    run("fm_raw", (deep, raw))
    for j in range(3):
        run(f"train{j}", (gram(fm[(j+1)*794 + selected], db, real),), True)
        run(f"pred{j}", (gram(db, features(files[4+j], 161)),))
    for file in files:
        pin(file, inputs[str(file.relative_to(dest.parent))])
    with (dest / "frozen_scores.npz").open("xb") as f:
        np.savez_compressed(f, **{arm+"_"+key: scores for arm, table in output.items()
                                 for key, scores in table.items()})
    receipt = dict(lock=lock, inputs=inputs, exports=exports, calibration=calibration, raw_max_error=gap,
                   scores=digest(dest / "frozen_scores.npz"), script=digest(Path(__file__)))
    print("Score receipt", put(dest / "score_receipt.json", receipt))


def known_labels(root, roster):
    """Post-freeze only. Join the documented, previously unblinded visit archive.

    The original one-time blind-test outcome file is never read here.
    """
    private = root / "m5_spain_v1/private"
    intake = read(private / "intake.json", INTAKE)
    inputs = read(private / "inputs.json", intake["pins"]["inputs.json"])
    catalog = read(root / "m5_candidates_v1/massive/files_MSV000092213.json", INVENTORY)
    visits = amended_records(catalog)[0]
    joined = {}
    for arm, keys in roster.items():
        truth = {locator: int(visit == "PRE") for visit, locator, _ in visits[arm].values()
                 if visit in ("PRE", "CONTROL")}
        order = [inputs[i]["locator"] for i in keys]
        require(set(order) == set(truth) and len(set(order)) == PANELS[arm], "visit mismatch")
        joined[arm] = np.array([truth[k] for k in order])
        require(joined[arm].sum() == PANELS[arm] - 33, "unexpected reference controls")
    return joined


def summarize(y, scores):
    """M5 stratified 5,000 draws, paired across all models and interventions."""
    from masslinker_latent.fm.evaluation.spain_statistics import (
        _Resamples, _difference, _summary, DRAWS, SEED,
    )

    require(DRAWS == 5000 and SEED == 76085, "different resampling protocol")
    rs = _Resamples(y)
    result = {}
    for budget in BUDGET.values():
        def series(key):
            x = scores[key + "_" + budget]
            require(x.shape == y.shape and np.isfinite(x).all(), "unaligned model")
            return rs.series(x)

        runs = {k: series(k) for k in ("raw", "a0", "epoch0", "fm", "fm_raw", "fm_gate")}
        for side in ("train", "pred"):
            controls = [series(side + str(i)) for i in range(3)]
            runs[side] = {k: np.mean([r[k] for r in controls], axis=0) for k in controls[0]}
        deltas = {}
        for arm in ("fm", "fm_raw", "fm_gate"):
            for ref in ("raw", "epoch0", "a0"):
                deltas[arm + "-" + ref] = _difference(runs[arm], runs[ref])
        for ref in ("train", "pred"):
            deltas["fm-" + ref] = _difference(runs["fm"], runs[ref])
        result[budget] = dict(metrics={k: _summary(r) for k, r in runs.items()}, pairs=deltas)
    return result


def evaluate(root, dest, receipt):
    """Refuse stale predictions, reproduce all M5 single-branch controls and CIs."""
    pins = read(dest / "score_receipt.json", receipt)
    pin(Path(__file__), pins["script"])
    pin(dest.parent / "run/frozen.json", pins["lock"])
    path = dest / "frozen_scores.npz"
    pin(path, pins["scores"])
    y = known_labels(root, baseline(root))
    archived = read(root / "m5_spain_v1/private/metrics.json", METRICS)
    output = {}
    with np.load(path, allow_pickle=False) as f:
        for arm, labels in y.items():
            scores = {k[len(arm)+1:]: f[k] for k in f.files if k.startswith(arm+"_")}
            output[arm] = panel = summarize(labels, scores)
            for budget, row in panel.items():
                for current, previous in (("raw", "z_b_"), ("a0", "a0_")):
                    test = row["metrics"][current]
                    frozen = archived[arm]["models"][previous+budget]
                    for key in ("auc", "acc", "ba", "positive_rate"):
                        np.testing.assert_allclose([test[key], *test["ci"][key]],
                                                   [frozen[key], *frozen["ci"][key]], rtol=0, atol=1.e-12)
    print("Aggregate digest", put(dest / "aggregate.json", output))
    with (dest / "fragment.md").open("x", encoding="utf-8") as stream:
        stream.write(fragment(output, pins["raw_max_error"]))


def fragment(results, error):
    """Emit aggregate comparisons only, with all calibrations locked."""
    def cell(row, metric, delta=False):
        scale = 1 if metric == "auc" else 100
        fmt = ("+" if delta else "") + (".4f" if scale == 1 else ".2f")
        v, lo, hi = (format(x*scale, fmt) for x in [row[metric], *row["ci"][metric]])
        return f"{v} [{lo}, {hi}]"

    labels = {"raw": "原始全谱", "a0": "旧 A0", "epoch0": "第 0 轮", "fm": "冻结 FM2",
              "fm_raw": "FM2 + 全谱", "fm_gate": "FM2 + gate", "train": "FM2 训练换",
              "pred": "FM2 预测换"}
    options = {"single": "单谱", "ref5": "5 份", "ref10": "10 份"}
    lines = [
        "### 西班牙已拆封参考研究",
        "",
        "POLAR 80 份、APOLAR 81 份分别评分。两种提取物有重叠，不合并计算受试者数。"
        "沿用 M5 的术前与对照基线，剔除原登记的访视冲突编号，不使用术后谱。"
        "在来源三肺 254 份与胰腺辅助 272 份上做 M1 岭回归，主与辅权重分别为 70% 和 30%。"
        "每次留出一个完整肺研究，用三组来源折外分数定切点和尺度。"
        "全谱与 latent 在每个拟合折分别按加权能量缩放，再拼接读出。"
        "FM2 + gate 是标准化边界与原 gate 等权相加，切点为零。",
        "",
        "每个无标签参照面先排除查询谱，5 份取 10 份名单前五位。每份标本的 20 个参照分数先平均再计分，"
        "总计使用的不同参照可能超过 5 或 10 份。"
        f"逐例复核原始全谱六组历史边界，最大绝对差 {error:.2e}。"
        "历史全谱和 A0 的 AUC、ACC、BA、判阳率及其区间全部重现。"
        "逐面按病例和对照分层重抽 5,000 次，所有模型共享同一批抽样。"
        "训练换保留内折验证与目标真谱，预测换同步替换目标与参照谱。各自在同研究同分箱非空格内旋转，"
        "每轮重抽内先逐次计分，再平均三次干预。以下差值的 ACC 单位为百分点。",
        "",
        "| 面 | 参照 | 模型 | AUC [95%] | ACC % [95%] | BA % | 判阳 % |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for arm, groups in results.items():
        for tag, row in groups.items():
            for name, label in labels.items():
                m = row["metrics"][name]
                lines.append(f"| {arm} | {options[tag]} | {label} | {cell(m, 'auc')} | "
                             f"{cell(m, 'acc')} | {100*m['ba']:.2f} | {100*m['positive_rate']:.2f} |")
    lines.extend(["", "| 面 | 参照 | 配对差 | ΔAUC [95%] | ΔACC [95%] |",
                  "|---|---|---|---:|---:|"])
    for arm, groups in results.items():
        for tag, row in groups.items():
            for contrast in ("fm-raw", "fm-epoch0", "fm_raw-raw", "fm_raw-epoch0", "fm_gate-a0",
                             "fm-train", "fm-pred"):
                a, b = contrast.split("-")
                diff = row["pairs"][contrast]
                lines.append(f"| {arm} | {options[tag]} | {labels[a]} − {labels[b]} | "
                             f"{cell(diff, 'auc', True)} | {cell(diff, 'acc', True)} |")
    return "\n".join(lines) + "\n"


def verify_exports(dest, lock):
    run = dest.parent / "run"
    frozen = read(run / "frozen.json", lock)
    require(frozen["corpus"] == "392d607b86be7b527d298e0cdd2e37d257ccb3ef7e8d2a1afc839636a7e1fd4a",
            "corpus identity")
    require(frozen["file"] == "best_%02d.pt" % frozen["epoch"] and 1 <= frozen["epoch"] <= 30,
            "checkpoint identity")
    pin(run / frozen["file"], frozen["model"])
    pin(run / "initial.pt", frozen["initial"])
    pin(run / "events.jsonl", frozen["events"])
    seven = dest.parent / "seven"
    areas = read(dest / "areas.json", AREAS)
    training = {"export.npz": "4283edc112a7584456d93abd02a3c737a7243f438dc587b3a347ab201cd04d37"}
    receipts, inputs = {}, {}
    for folder, expected in ((seven, training), (dest, areas)):
        receipt = folder / "export_receipt.json"
        r = json.loads(receipt.read_bytes())
        require(r["frozen"] == lock, "unlocked checkpoint")
        require(expected == r["inputs"], "wrong embedding inputs")
        for name, expected_hash in expected.items():
            pin(folder / name, expected_hash)
        required = {"epoch0.npy", "pretrained.npy"} if folder == seven else {
            "z_" + v + ".npy" for v in ("real", "epoch0", "swap0", "swap1", "swap2")
        }
        require(required.issubset(r["outputs"]), "missing feature export")
        for name in required:
            pin(folder / name, r["outputs"][name])
            inputs[folder.name + "/" + name] = r["outputs"][name]
        receipts[folder.name] = digest(receipt)
    return receipts, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "predict", "evaluate"))
    parser.add_argument("--base", type=Path, default=Path("reports/phase0_baseline_20261226"))
    parser.add_argument("--sha", help="SHA-256 of frozen.json for predict or score_receipt.json for evaluate")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.base
    dest = root / "fm2_pretrain_v1/spain"
    if args.step == "prepare":
        prepare(root, dest)
    else:
        require(args.sha and len(args.sha) == 64, "missing digest")
        if args.step == "predict":
            predict(root, dest, args.sha)
        else:
            evaluate(root, dest, args.sha)


if __name__ == "__main__":
    main()
