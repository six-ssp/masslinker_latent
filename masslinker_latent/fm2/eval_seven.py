"""No-RT seven-study readout using the registered M1 splits and reference panels.

Export uses only the annotation-free spectrum roster, source splits and raw
areas. Fitting is a separate operation performed only after the physics-only
checkpoint decision. Scores and ordered features must remain private.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from masslinker_latent.fm.evaluation import _labels, _weights, source_cut
from masslinker_latent.fm.evaluation.spectrum_controls import swap_values


STUDIES = ("MTBLS6990", "ST003740", "MTBLS12985", "MSV000087756", "Zenodo15409053",
           "MTBLS1839", "MTBLS3628", "ST004767")
COUNTS = (151, 63, 40, 17, 255, 138, 29, 101)
BASE = Path("reports/phase0_baseline_20261226")
OUT = BASE/"fm2_pretrain_v1/seven"
LOCK = {
    "area.npy": "c2b05e75c39f6610fd8bf69ee23e7167f1e95f8ae58abe9e8a9a92ac18df16c8",
    "polarity.npy": "4bbcbe84472a8c3be37accdd25a5f73a7b521f72edf30f99bdb0a8e0fab9215d",
    "site.npy": "a57f88c3323f4d73645f2b4e44d6dfeac97b2b383f2620b24eebdffceb7e9101",
    "train.npz": "8b9b0189cac8c916c6bf785b523584642d1b3eef2bd53899b633a71d472a32f1",
    "splits.json": "4f66949410093f7317abf8df5b7d8319597c2a9e740219288b73347766b6fefb",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(path, expected=None):
    require(digest(path) == (expected or LOCK[path.name]), "archive mismatch " + path.name)
    return path


def score(grams, train, query, y, studies, main, refs=None):
    """M1 in the dual. The only labels accepted are for the training subset.

    grams contains one or two float64, uncentered feature dot-product matrices.
    refs indexes the query block locally, with one 10-row panel per query/draw.
    Returned scores precede subtraction of the independently fitted M1 cut.
    """
    t, q = np.asarray(train), np.asarray(query)
    require(1 <= len(grams) <= 2 and len(t) and len(q), "empty design")
    i = np.r_[t, q]
    require(i.ndim == 1 and i.dtype.kind in "iu" and i.min() >= 0 and
            len(set(i)) == len(i), "overlapping folds")
    n = len(t)
    y = _labels(y, n)
    w = _weights(studies, y, main)
    k = np.zeros((len(i), len(i)), dtype=np.float64)
    for gram in grams:
        a = np.asarray(gram)
        require(a.ndim == 2 and a.shape[0] == a.shape[1] and i.max() < len(a)
                and a.dtype == np.float64, "invalid Gram")
        block = a[np.ix_(i, i)]
        require(np.isfinite(block).all(), "nonfinite kernel")
        if len(grams) > 1:
            center = w @ block[:n, :n] @ w
            energy = float(w @ np.diag(block)[:n] - center)
            require(energy > 1e-13 * max(1., center), "degenerate block")
            block /= energy
        k += block
    mu = k[:, :n] @ w
    offset = mu[:n] @ w
    ck = k - mu[:, None] - mu[None, :] + offset
    norm = np.sqrt(np.maximum(0, ck.diagonal()))
    inv = np.divide(1., norm, out=np.zeros_like(norm),
                    where=norm**2 > np.maximum(1., np.diag(k) + offset)*1e-13)
    kernel = ck[:, :n] * inv[:n] * inv[:, None]
    system = (kernel[:n]+kernel[:n].T)/2 + np.diag(1./(n*w))
    a, b = solve(system, np.column_stack((2*y-1, np.ones(n))), assume_a="pos").T
    bias = a.sum()/b.sum()
    coef = a - bias*b
    raw = kernel @ coef + bias
    avg = float(w @ raw[:n])
    sd = max(.2, np.sqrt(w @ (raw[:n]-avg)**2))
    result = {0: (raw[n:] - avg)/sd}
    if refs is not None:
        refs = np.asarray(refs)
        require(refs.ndim == 3 and refs.shape[1:] == (len(q), 10) and refs.dtype.kind in "iu"
                and refs.min() >= 0 and refs.max() < len(q)
                and np.all(np.diff(np.sort(refs, axis=-1), axis=-1) > 0)
                and not np.any(refs == np.arange(len(q))[None, :, None]), "invalid reference")
        # Subtract panel mean in feature space, then add source mean. Centering
        # cancels. Compute both numerator and length from query dot products.
        h = ck[n:, :n] @ (coef * inv[:n])
        g = k[n:, n:]
        row = np.arange(len(q))[None, :, None]
        for budget in (5, 10):
            r = refs[:, :, :budget]
            numer = h[None, :] - h[r].mean(axis=-1)
            length2 = (np.diag(g)[None, :] - 2*g[row, r].mean(axis=-1)
                       + g[r[..., None], r[..., None, :]].mean(axis=(-2, -1)))
            energy = length2 + 2*(mu[None, n:] - mu[n:][r].mean(-1)) + 2*offset
            margin = np.divide(numer, np.sqrt(np.maximum(0, length2)), out=np.zeros_like(numer),
                               where=length2 > np.maximum(1., energy)*1e-13)
            result[budget] = (margin+bias-avg)/sd
    require(all(np.isfinite(v).all() for v in result.values()), "nonfinite scores")
    return result


@dataclass
class Roster:
    ids: np.ndarray
    site: np.ndarray
    groups: list
    folds: dict
    refs: list


def load_roster(base):
    """No outcomes in these inputs. The old train archive contains swaps and order keys."""
    with np.load(pin(base.parent/"path_fm_20261226/contrast/train.npz"), allow_pickle=False) as z:
        ids, row, ptr, take, keys = (z[k] for k in ("ids", "row", "ptr", "take", "keys"))
    plan = json.loads(pin(base.parent/"rank_transfer_20261226/splits.json").read_bytes())
    site = np.load(pin(base/"full7_v1/encoded/site.npy"), allow_pickle=False)
    pos = {v: i for i, v in enumerate(ids)}
    require(len(ids) == len(pos) == len(site) == 794, "roster")
    groups = [np.array(sorted(np.flatnonzero(site == s), key=lambda j: ids[j])) for s in STUDIES]
    require(tuple(map(len, groups)) == COUNTS and min(groups[-1]) == 693, "group sizes")
    idx = dict(zip(keys, [row[take[i:j]] for i, j in zip(ptr[:-1], ptr[1:])], strict=True))
    refs, folds = [], {}
    for j, s in enumerate(STUDIES):
        n = len(groups[j])
        rng = np.random.default_rng([962261, j, 0])
        draws = []
        for _ in range(20):
            order = rng.permutation(n)
            draws.append([order[order != i][:10] for i in range(n)])
        refs.append(np.array(draws))
        if j == 7:
            continue
        for k in range(5):
            part = plan[str(k)][s]
            primary, extra, inner = (part[f] for f in ("primary", "extra", "inner"))
            require(sorted(part["target"]) == ids[groups[j]].tolist()
                    and sorted(primary) == sorted(inner[0] + inner[1])
                    and len(set(primary + extra)) == len(primary + extra), "source identity")
            for fold in (0, 1, 2):
                held = set(inner[fold]) if fold < 2 else set()
                main = [i for i in primary if i not in held]
                t = np.array([pos[h] for h in main+extra])
                q = (np.array([pos[h] for h in inner[fold]]) if fold < 2 else
                     np.r_[groups[j], groups[7]] if j in (3, 4) else groups[j])
                require(np.array_equal(t, idx[f"{k}_{s}_{fold}"]) and not np.isin(t, q).any()
                        and not np.isin(site[t], [s, STUDIES[7]]).any(), "wrong split")
                folds[k, j, fold] = t, q, len(main)
    require(len(idx) == len(folds) == 105, "missing fold")
    return Roster(ids, site, groups, folds, refs)


def swap_index(roster):
    """Reuse only identical ordered donor sets. Other research sites are independent."""
    positions = np.arange(len(roster.ids))
    subsets, lookup = {}, {}
    start = len(positions)
    for trial in range(3):
        for s in STUDIES:
            group = positions[roster.site == s]
            subsets[trial, tuple(group)] = start + group
        start += len(positions)
    for tag, (t, q, _) in roster.folds.items():
        for kind, rows in (("train", t), ("test", q)):
            if kind == "test" and tag[-1] != 2:
                continue
            for trial in range(3):
                src = np.empty_like(rows)
                for s in np.unique(roster.site[rows]):
                    sel = np.flatnonzero(roster.site[rows] == s)
                    group = rows[sel]
                    key = (trial, tuple(group))
                    if key not in subsets:
                        subsets[key] = np.arange(start, start+len(group))
                        start += len(group)
                    src[sel] = subsets[key]
                lookup[tag, kind, trial] = src
    return subsets, lookup, start


def export(base, out):
    roster = load_roster(base)
    subsets, _, n = swap_index(roster)
    source = np.load(pin(base/"full7_v1/encoded/area.npy"), allow_pickle=False)
    sign = np.load(pin(base/"full7_v1/encoded/polarity.npy"), allow_pickle=False)
    require(np.array_equal(sign, np.where(np.isin(roster.site, STUDIES[5:7]), -1, 1)), "polarity")
    area = np.empty((n, 8192), np.float64)
    polarity = np.empty(n, np.int8)
    area[:len(sign)] = source
    polarity[:len(sign)] = sign
    used = np.arange(n) < len(sign)
    print("Export rows", n, "unique donor blocks", len(subsets), flush=True)
    for (trial, group), target in subsets.items():
        ids = np.asarray(group)
        a = source[ids]
        v, _ = swap_values(a, np.zeros_like(a), roster.site[ids], seed=12270700+trial)
        require(not used[target].any() and np.array_equal(v > 0, a > 0), "mask changed")
        used[target] = True
        area[target], polarity[target] = v, sign[ids]
    require(used.all(), "incomplete export")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = out/"export.npz"
    with path.open("xb") as f:
        np.savez(f, area=area, polarity=polarity)
    (out/"export.json").write_text(json.dumps(dict(n=n, export=digest(path), inputs=LOCK)))
    print("Export verified", digest(path), flush=True)

# Only the downstream entry point may access these archived labels and scores.
HISTORICAL = {
    "bin_ablation_v1/gate/margins.npz": "0b3c3fccdbaf1f0289bbba4d330e9134ee4660efc60024e0f5b6955cf53c54d5",
    "bin_ablation_v1/fit/private/all.npz": "923bb5bf99fdab30958a21982f8463b38bb225143b7b262946642f9e299e6bd0",
    "m2_lockin_v1/fit/private/all.npz": "5677745316a33849543bc5b7812655818922b52890fa0bb2f683ebfdc0a06cf3",
    "m2_lockin_v1/fit/private/source.json": "57f99da3482597583cce1238c70072de19568fc3af8fc2cc7bf2ef39f193d590",
    "m2_lockin_v1/stats/results/means.csv": "5419aabc939313ba84a9c17243cdf366cc643c43bca45425122e315c67c1b812",
}
BUDGETS = {0: "real", 5: "feature5", 10: "feature10"}
TRUE = ("raw", "e0", "fm", "fm_raw", "fm_gate", "a0")
SWAPS = tuple(side+str(i) for side in ("train", "test") for i in range(3))


def labels(base, roster, rows, hz=False):
    """Projection by key. For a fit pass only the current direction's source indices."""
    if hz:
        where = base.parent/"locked_pathway_20261226/holdout"
        proof = pin(where/"verification.json", "226b0e4ea3620450a2ae87758f899a5bdafb28307d7084014a63bb381bf2efcd")
        path = pin(where/"labels.csv", json.loads(proof.read_bytes())["inputs"]["labels.csv"])
    else:
        path = pin(base.parent/"condition_train_20261225/audit/逐谱标识.csv",
                   "e68440fe7d8e6b41b8621ab552a3376e6a1be9d19a6a086e53db64b03352eb44")
    allowed = {roster.ids[i]: int(i) for i in rows}
    require(len(allowed) == len(rows) and all((i >= 693) == hz for i in rows), "outcome scope")
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = allowed.get(row["sha"])
            if i is None:
                continue
            require(i not in result and row["label"] in ("0", "1")
                    and (hz or row["study"] == roster.site[i]), "invalid label projection")
            result[i] = int(row["label"])
    require(len(result) == len(rows), "missing outcome")
    return result


def gram(x):
    block = np.asarray(x, dtype=np.float64, order="C")
    require(block.ndim == 2 and np.isfinite(block).all(), "invalid feature matrix")
    return block @ block.T


def readout(tag, roster, source, blocks, frozen, swap):
    k, j, fold = tag
    t, q, main = roster.folds[tag]
    y = np.array([source[i] for i in t])
    sites = roster.site[t]
    refs = None
    if fold == 2:
        refs = roster.refs[j]
        if j in (3, 4):
            refs = np.concatenate([refs, roster.refs[-1]+len(roster.groups[j])], axis=1)
            require(np.array_equal(q, np.r_[roster.groups[j], roster.groups[-1]]), "reference order")
        require(np.all(roster.site[q][refs] == roster.site[q][None, :, None]), "wrong panel site")
    result = {arm: score(grams, t, q, y, sites, main, refs) for arm, grams in blocks.items()}
    for side in ("train", "test") if fold == 2 else ("train",):
        for trial in range(3):
            # A local matrix keeps the 98,304-column swap cache memory mapped.
            idx = swap[tag, side, trial]
            use = np.r_[idx, q] if side == "train" else np.r_[t, idx]
            lt, lq = np.arange(len(t)), np.arange(len(t), len(use))
            require(len(np.unique(use)) == len(use), "overlapping swap positions")
            result[side+str(trial)] = score((gram(frozen[use]),), lt, lq, y, sites, main, refs)
    return result


def direction(k, j, roster, source, blocks, frozen, swap, gate, cfg):
    name = f"{k}_{STUDIES[j]}"
    inner = {}
    required, outer, _ = roster.folds[k, j, 2]
    require(set(source) == set(required) and not set(source).intersection(outer), "source projection")
    for fold in (0, 1):
        tag = k, j, fold
        t, q, _ = roster.folds[tag]
        require(set(t).union(q) == set(required), "nested fold")
        pred = readout(tag, roster, source, blocks, frozen, swap)
        y = np.asarray([source[i] for i in q], bool)
        for key, scores in pred.items():
            inner.setdefault(key, []).append((scores[0], y))
    cuts = {m: source_cut(pairs) for m, pairs in inner.items()}
    sd = {m: float(np.std(np.concatenate([v for v, _ in pairs]))) for m, pairs in inner.items()}
    gate_sd = np.std(np.r_[gate[name+"_0"], gate[name+"_1"]])
    require(min(gate_sd, sd["raw"], sd["fm"]) > 1.e-12, "degenerate score")
    np.testing.assert_allclose([cfg[name]["sd_gate"], cfg[name]["sd_bin"], cfg[name]["cut_b"]],
                               [gate_sd, sd["raw"], cuts["raw"]], rtol=1e-10, atol=1e-10)
    zg = gate[name+"_2"]/gate_sd
    final = readout((k, j, 2), roster, source, blocks, frozen, swap)
    result = {}
    for b in BUDGETS:
        for m, d in final.items():
            result[m, b] = d[b] - cuts["fm" if m.startswith("test") else m]
        result["a0", b] = .5 * (result["raw", b]/sd["raw"]+zg)
        result["fm_gate", b] = .5 * (result["fm", b]/sd["fm"]+zg)
    return result


def predict(base, out, roster, workers=1):
    from masslinker_latent.fm.evaluation.lung_release import intensity
    _, swap, n = swap_index(roster)
    inp = json.loads((out/"export.json").read_bytes())
    require(inp["inputs"] == LOCK and inp["n"] == n and digest(out/"export.npz") == inp["export"],
            "export changed")
    files = [out/(name+".npy") for name in ("pretrained", "epoch0")]
    pins = {p.name: digest(p) for p in files}
    proof = json.loads((out/"export_receipt.json").read_bytes())
    require(digest(out.parent/"run/frozen.json") == proof["frozen"]
            and all(proof["outputs"][k] == v for k, v in pins.items())
            and proof["inputs"]["export.npz"] == inp["export"], "not the selected frozen release")
    frozen, e0 = [np.load(p, mmap_mode="r", allow_pickle=False) for p in files]
    require(frozen.dtype == e0.dtype == np.float32 and frozen.shape == (n, 384*256)
            and e0.shape == (794, 384*256), "wrong latent layout")
    area = np.load(pin(base/"full7_v1/encoded/area.npy"), allow_pickle=False)
    raw, fm = gram(intensity(area)), gram(frozen[:794])
    blocks = dict(raw=(raw,), e0=(gram(e0),), fm=(fm,), fm_raw=(fm, raw))
    locked = {name: pin(base/name, sha) for name, sha in HISTORICAL.items()}
    cfg = json.loads(locked["m2_lockin_v1/fit/private/source.json"].read_bytes())
    result = {(arm, b): np.full((5, 794) if not b else (5, 20, 794), np.nan)
              for b in BUDGETS for arm in TRUE+SWAPS}
    external = {k: [] for k in result}
    with np.load(locked["bin_ablation_v1/gate/margins.npz"], allow_pickle=False) as bank:
        gate = {key: bank[key] for key in bank.files}

    def fit_one(job):
        k, j = job
        rows = roster.folds[k, j, 2][0]
        source = labels(base, roster, rows)
        return direction(k, j, roster, source, blocks, frozen, swap, gate, cfg)

    # Bound peak workspace and preserve direction order for pancreas averaging.
    require(1 <= workers <= 7, "worker count")
    with ThreadPoolExecutor(workers) as pool:
        for k in range(5):
            work = [(k, j) for j in range(7)]
            for j, values in enumerate(pool.map(fit_one, work)):
                require(values.keys() == result.keys(), "missing method")
                q = roster.groups[j]
                for name, val in values.items():
                    result[name][k][..., q] = val[..., :len(q)]
                    if j in (3, 4):
                        external[name].append(val[..., len(q):])
            print("completed roster", k+1, flush=True)
    for name, values in result.items():
        two = np.stack(external[name])
        require(len(two) == 10, "missing pancreas direction")
        values[..., roster.groups[-1]] = (two[::2]+two[1::2])*.5
        require(np.isfinite(values).all(), "missing predictions")
    errors = {}
    for arm, rel, key in (("raw", "bin_ablation_v1/fit/private/all.npz", "full_int_"),
                          ("a0", "m2_lockin_v1/fit/private/all.npz", "a0_")):
        with np.load(locked[rel], allow_pickle=False) as archive:
            for b, suffix in BUDGETS.items():
                actual, expected = result[arm, b], archive[key+suffix]
                np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=0)
                np.testing.assert_array_equal(actual >= 0, expected >= 0)
                errors[f"{arm}_{b}"] = float(np.abs(actual-expected).max())
    require(pins == {p.name: digest(p) for p in files}, "features changed")
    path = out/"margins.npz"
    with path.open("xb") as f:
        np.savez(f, **{f"{key}_{b}": v for (key, b), v in result.items()})
    seal = dict(features=pins, margins=digest(path), replay_max=errors, exported=inp["export"])
    (out/"predictions.json").write_text(json.dumps(seal, sort_keys=True))
    print("Sealed arrays, maximum M1 and A0 replay error", max(errors.values()), flush=True)


def draws(y, site, n=5000):
    rng = np.random.default_rng(76085+site)

    def one(size):
        return np.vstack([np.ones(size), rng.multinomial(size, np.full(size, 1./size), size=n)])/size
    return one(y.sum()), one((~y).sum())


def metrics(pred, y, weights):
    """Stratify by study and class. Average metrics, not margins, over panels."""
    y = np.asarray(y, bool)
    require(y.any() and (~y).any() and pred.shape[-1] == len(y), "outcome support")
    x = pred.reshape(-1, len(y))
    p, q = x[:, y, None], x[:, None, ~y]
    wins = (p > q) + .5*(p == q)
    u, v = weights
    hit, false = (x[:, y] >= 0), (x[:, ~y] >= 0)
    tpr, fpr = u @ hit.mean(0), v @ false.mean(0)
    boot = np.column_stack((((u @ wins.mean(0))*v).sum(1),
                            y.mean()*tpr+(1-y.mean())*(1-fpr),
                            .5*(tpr+1-fpr), y.mean()*tpr+(1-y.mean())*fpr))
    roster = np.column_stack((wins.mean((1, 2)), ((x >= 0) == y).mean(1)))
    require(np.isfinite(boot).all(), "nonfinite metrics")
    np.testing.assert_allclose(boot[0, :2], roster.mean(axis=0), rtol=0, atol=1.e-12)
    return boot, roster.reshape(pred.shape[0], -1, 2).mean(1)


def describe(samples):
    lo, hi = np.quantile(samples[1:], (.025, .975), axis=0)
    return dict(zip(("auc", "acc", "ba", "positive"), np.stack((samples[0], lo, hi)).T.tolist()))


def summarize(roster, labels_all, pred):
    table = {}
    folds, estimates = {}, {}
    methods = tuple([*TRUE, *SWAPS, "train", "test"])
    for j, site in enumerate((*STUDIES, "seven")):
        if site != "seven":
            q = roster.groups[j]
            y = labels_all[q].astype(bool)
            uv = draws(y, j)
            for arm in TRUE+SWAPS:
                for b in BUDGETS:
                    z = pred[arm, b][..., q]
                    estimates[j, arm, b], folds[j, arm, b] = metrics(z, y, uv)
            for d in (estimates, folds):
                for b in BUDGETS:
                    for side in ("train", "test"):
                        d[j, side, b] = np.mean([d[j, side+str(r), b] for r in range(3)], axis=0)
        else:
            for d in (estimates, folds):
                for arm in methods:
                    for b in BUDGETS:
                        d[j, arm, b] = np.average([d[p, arm, b] for p in range(7)],
                                                  weights=COUNTS[:7], axis=0)
        table[site] = {}
        for b in BUDGETS:
            rows = {arm: describe(estimates[j, arm, b]) for arm in methods}
            for arm, ref in (("fm", "raw"), ("fm", "e0"), ("fm_raw", "raw"), ("fm_raw", "e0"),
                             ("fm_gate", "a0"), ("fm", "train"), ("fm", "test"),
                             ("fm_raw", "fm"), ("fm", "a0")):
                d = describe(estimates[j, arm, b] - estimates[j, ref, b])
                sections = range(7) if site == "seven" else (j,)
                hits = [np.all(folds[s, arm, b]-folds[s, ref, b] > 1.e-12, axis=1)
                        for s in sections]
                d["stable"] = int(np.all(hits, axis=1).sum())
                d["wins"] = int(np.sum(hits))
                rows[arm+"-"+ref] = d
            table[site][str(b)] = rows
    return table


def evaluate(base, out, roster):
    sealed = json.loads((out/"predictions.json").read_bytes())
    pred = {}
    with np.load(pin(out/"margins.npz", sealed["margins"]), allow_pickle=False) as scores:
        for arm in TRUE+SWAPS:
            for b in BUDGETS:
                pred[arm, b] = scores[f"{arm}_{b}"]
    target = labels(base, roster, np.arange(693))
    target.update(labels(base, roster, np.arange(693, 794), hz=True))
    data = summarize(roster, np.asarray([target[i] for i in range(794)]), pred)
    archived = "m2_lockin_v1/stats/results/means.csv"
    checked = 0
    with pin(base/archived, HISTORICAL[archived]).open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            for b, tail in BUDGETS.items():
                for method, prefix in (("a0", "a0_"), ("raw", "full_int_")):
                    if record["method"] != prefix+tail:
                        continue
                    row = data[record["group"]][str(b)][method]
                    for key, src in (("auc", "auc"), ("acc", "acc"),
                                     ("ba", "balanced_acc"), ("positive", "positive_rate")):
                        old = [float(record[src+suffix]) for suffix in ("", "_low", "_high")]
                        np.testing.assert_allclose(row[key], old, rtol=0, atol=1.e-10)
                    checked += 1
    require(checked == 54, "control count")
    (out/"aggregate.json").write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    print("Checked 54 locked controls including bootstrap limits, aggregate", digest(out/"aggregate.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "predict", "evaluate"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "export":
        export(BASE, OUT)
    elif args.action == "predict":
        predict(BASE, OUT, load_roster(BASE), args.workers)
    else:
        evaluate(BASE, OUT, load_roster(BASE))


if __name__ == "__main__":
    main()
