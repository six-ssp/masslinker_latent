"""Same-study diagnostic only. No previously fitted head or threshold is used."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import source_cut
from .readout_v2 import source_fit

METHODS = ("raw", "pathway", "intensity", "fusion")
SEED = 20261227


def require(ok, message):
    if not ok:
        raise ValueError(message)


def split(y, groups, n_splits, seed):
    """Split unique groups first, never individual members of a repeated group."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    require(y.ndim == 1 and np.isin(y, [0, 1]).all(), "binary labels")
    require(y.shape == groups.shape and groups.dtype.kind in "iuU", "group keys")
    require(np.all(np.char.strip(groups.astype(str)) != ""), "empty key")
    keys, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    labs = y[first].astype(int)
    require(np.array_equal(labs[inv], y), "conflicting labels within a group")
    require(np.bincount(labs, minlength=2).min() >= n_splits, "insufficient groups per class")
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in folds.split(keys, labs):
        train = np.flatnonzero(np.isin(inv, tr))
        query = np.flatnonzero(np.isin(inv, te))
        require(not set(groups[train]).intersection(groups[query]), "split overlap")
        yield train, query


def _predict(train, query, labels):
    sites = np.zeros(len(labels), dtype=int)
    readout = source_fit((train,), labels, sites, len(sites), alpha=1.)
    return readout.predict((query,))


def predict_fold(train, labels, groups, query, held_keys, seed):
    """Input is one outer fold. This function cannot access any holdout label."""
    require(not set(groups).intersection(held_keys), "shared outer group")
    require(len(train) == len(query) == 3, "three aligned representations required")
    inner = list(split(labels, groups, 3, seed))
    out = []
    for x, t in zip(train, query):
        require(len(x) == len(labels) and len(t) == len(held_keys), "inconsistent fold rows")
        folds = [(_predict(x[f], x[v], labels[f]), labels[v]) for f, v in inner]
        cut = source_cut(folds)
        scale = np.std(np.concatenate([u for u, _ in folds]), ddof=0)
        require(np.isfinite(scale) and scale > 1.e-12, "degenerate inner margin")
        out.append((_predict(x, t, labels) - cut) / scale)
    out.append((out[1] + out[2]) * .5)
    return np.column_stack(out)


def out_of_fold(blocks, y, groups, seed=SEED):
    groups, y = np.asarray(groups), np.asarray(y)
    scores = np.full((len(y), len(METHODS)), np.nan)
    sizes = []
    for j, (tr, te) in enumerate(split(y, groups, 5, seed)):
        require(np.isnan(scores[te]).all(), "duplicate query")
        scores[te] = predict_fold([x[tr] for x in blocks], y[tr], groups[tr],
                                  [x[te] for x in blocks], groups[te], seed + 101 + j)
        sizes.append(len(te))
    require(np.isfinite(scores).all(), "unscored query")
    return scores, sizes


def weights(groups, draws, rng):
    """One row for the estimate, followed by group-bootstrap multiplicities."""
    unique, inv = np.unique(groups, return_inverse=True)
    n = len(unique)
    w = np.zeros((draws + 1, n))
    w[0] = 1.
    np.add.at(w[1:], (np.arange(draws)[:, None], rng.integers(n, size=(draws, n))), 1.)
    return w[:, inv]


def statistics(y, groups, scores, seed=SEED, draws=5000):
    """Keep every method paired by sharing the draws within study and class."""
    y, groups = np.asarray(y).astype(bool), np.asarray(groups)
    require(scores.shape == (len(y), len(METHODS)) and np.isfinite(scores).all(), "scores")
    require(groups.shape == y.shape and y.any() and (~y).any(), "strata")
    require(not set(groups[y]).intersection(groups[~y]), "conflicting groups")
    rng = np.random.default_rng(seed)
    wp, wn = weights(groups[y], draws, rng), weights(groups[~y], draws, rng)
    np_, nn = wp.sum(1), wn.sum(1)
    estimates, confusion = [], []
    for score in scores.T:
        p, n = score[y], score[~y]
        comp = (p[:, None] > n) + .5*(p[:, None] == n)
        auc = ((wp @ comp)*wn).sum(1)/(np_*nn)
        tp, tn = wp @ (p >= 0), wn @ (n < 0)
        acc = (tp + tn)/(np_ + nn)
        ba = .5*(tp/np_ + tn/nn)
        estimates.append(np.column_stack((auc, acc, ba)))
        confusion.append([tp[0], nn[0]-tn[0], np_[0]-tp[0], tn[0]])
    return np.stack(estimates), np.array(confusion, dtype=int)


def combine(results):
    """Study-size weighted AUC/ACC/BA, counts added. No pooled cross-study scores."""
    matrices, counts = zip(*results)
    n = [c[0].sum() for c in counts]
    return np.average(matrices, axis=0, weights=n), np.sum(counts, axis=0)


def summary(result):
    estimates, confusion = result
    out = {}
    for method, values, cm in zip(METHODS, estimates, confusion):
        stats = np.vstack((values[0], np.quantile(values[1:], [.025, .975], axis=0)))
        row = dict(zip(("auc", "acc", "ba"), stats.T.tolist()))
        row.update(zip(("tp", "fp", "fn", "tn"), cm.tolist()))
        row["n"] = int(cm.sum())
        require(abs((row["tp"]+row["tn"])/row["n"] - row["acc"][0]) < 1e-12, "count mismatch")
        out[method] = row
    return out
