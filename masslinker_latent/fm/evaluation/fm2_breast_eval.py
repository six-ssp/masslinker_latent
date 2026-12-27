"""Fixed 4-study leave-one-study-out benchmark for no-RT MS1 intensity.

The extraction and QC manifest must be locked before opening the source
labels. Only predict_fold fits models. It takes no target labels, acquisition
dates, or study-derived covariates. All reference panels exclude the query.
"""
from dataclasses import dataclass

import numpy as np

from . import source_cut
from .lung_release import intensity
from .readout_v2 import source_fit
from .spectrum_controls import swap_values

STUDIES = ("MTBLS8920", "ST003936", "ST004098", "MSV000097229")
SIZES = (57, 71, 65, 155)
TRACKS = ("single", "ref5", "ref10", "panel0_ref5", "panel0_ref10",
          "avgscore_ref5", "avgscore_ref10")
SIDES = ("train", "test")
TRIALS = range(3)
METRICS = ("auc", "acc", "balanced_acc", "positive_rate")


def reference_panels(ids, index):
    """20 permutations, each with a nested 5-of-10 panel per query."""
    ids = np.asarray(ids)
    if (ids.ndim != 1 or ids.dtype.kind != "U" or (np.char.strip(ids) == "").any()
            or len(np.unique(ids)) != len(ids) or len(ids) < 11):
        raise ValueError("need at least 11 unique, nonempty source keys")
    order = np.argsort(ids)
    rng = np.random.default_rng([962261, index, 0])
    refs = np.empty((20, len(ids), 10), dtype=int)
    for panel in refs:
        chosen = order[rng.permutation(len(ids))][:11]
        for i in range(len(ids)):
            panel[i] = chosen[chosen != i][:10]
    return refs


@dataclass(frozen=True)
class Study:
    """A complete study is an indivisible unit in both inner and outer folds."""
    name: str
    ids: np.ndarray
    real: np.ndarray
    swaps: tuple
    changed: tuple
    movable: int


def make_study(name, ids, area):
    """Do not share donors across studies, including in inner validation."""
    ids, a = np.asarray(ids), np.asarray(area)
    if name not in STUDIES or ids.shape != (len(a),):
        raise ValueError("study or roster alignment")
    reference_panels(ids, STUDIES.index(name))
    real = intensity(a)
    seen = a > 0
    movable = int(seen[:, seen.sum(axis=0) > 1].sum())
    interventions, changed = [], []
    for j in TRIALS:
        # The shared API also permutes RT. A dummy zero array carries no RT.
        alt, _ = swap_values(a, np.zeros_like(a), np.full(len(a), name), seed=12270700 + j)
        if not np.array_equal(alt > 0, seen):
            raise ValueError("intervention changed occupancy")
        changed.append(int(np.count_nonzero(a != alt)))
        interventions.append(intensity(alt))
    return Study(name, ids, real, tuple(interventions), tuple(changed), movable)


def _fit(sources, source_y, swap_index):
    views = [s.real if swap_index is None else s.swaps[swap_index] for s in sources]
    x = np.vstack(views)
    y = np.concatenate([source_y[s.name] for s in sources])
    studies = np.concatenate([np.full(len(s.ids), s.name) for s in sources])
    return source_fit((x,), y, studies, len(x), alpha=1.)


def _margins(head, query, refs, cut):
    result = {"single": head.predict((query,)) - cut}
    for n in (5, 10):
        # Every panel excludes the query. Cache only identical means within
        # a draw. There are at most n+1 distinct panels after self-exclusion.
        scores = []
        x = query.astype(np.float64, copy=False)
        for draw in refs:
            distinct, inverse = np.unique(draw[:, :n], axis=0, return_inverse=True)
            centers = x[distinct].mean(axis=1)
            q = x - centers[inverse.ravel()] + head.means[0]
            scores.append(head.predict((q,)))
        scores = np.asarray(scores)
        check = head.qc_scores((x[:2],), (x,), refs[:2, :2, :n])
        np.testing.assert_allclose(scores[:2, :2], check, atol=1.e-10, rtol=0.)
        # Seven-study protocol: each draw is evaluated separately. For the
        # previously published external protocol, average scores before
        # metrics. Only that latter arm aggregates references at inference.
        result[f"ref{n}"] = scores.T - cut
        result[f"panel0_ref{n}"] = scores[0] - cut
        result[f"avgscore_ref{n}"] = scores.mean(axis=0) - cut
    return result


def predict_fold(sources, source_y, target):
    """Three source-only inner fits for the cut, then a three-study refit.

    For training interventions only fit spectra are modified. For prediction
    interventions, use the real head and cut, swapping the complete target
    study (including unlabeled references) with the same reference indices.
    """
    names = {s.name for s in sources}
    if (len(sources) != 3 or target.name not in STUDIES
            or names != set(STUDIES) - {target.name} or names != set(source_y)):
        raise ValueError("require three complete sources and a disjoint target")
    ids = np.concatenate([s.ids for s in (*sources, target)])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("source keys repeat across rows")
    for s in sources:
        if np.shape(source_y[s.name]) != (len(s.ids),):
            raise ValueError("source label alignment")
    refs = reference_panels(target.ids, STUDIES.index(target.name))
    scores, cuts = {}, {}
    for j in (None, *TRIALS):
        side = "real" if j is None else f"train{j}"
        folds = []
        for val in sources:
            fit = [s for s in sources if s.name != val.name]
            h = _fit(fit, source_y, j)
            folds.append((h.predict((val.real,)), source_y[val.name]))
        cuts[side] = source_cut(folds)
        head = _fit(sources, source_y, j)
        scores[side] = _margins(head, target.real, refs, cuts[side])
        if j is None:
            for k in TRIALS:
                scores[f"test{k}"] = _margins(head, target.swaps[k], refs, cuts[side])
    return {f"{arm}_{track}": x for arm, row in scores.items() for track, x in row.items()}, cuts


def _weights(n, draws, rng):
    indices = rng.integers(n, size=(draws, n))
    weights = np.zeros((draws + 1, n))
    weights[0] = 1.
    np.add.at(weights[1:], (np.arange(draws)[:, None], indices), 1.)
    return weights


def resample(y, scores, index, *, days=None, draws=5000):
    """Shared study/class-stratified paired bootstrap, observed row first.

    Optional day-specific AUC uses only pairs with the required time relation.
    The resampling unit remains a blood sample, never an individual pair.
    """
    labels = np.asarray(y)
    if labels.ndim != 1 or set(labels.tolist()) != {0, 1}:
        raise ValueError("both classes required")
    pos = labels == 1
    rng = np.random.default_rng(76085 + index)
    p, q = int(pos.sum()), int((~pos).sum())
    a, b = _weights(p, draws, rng), _weights(q, draws, rng)
    masks = {}
    if days is not None:
        d = np.asarray(days)
        if d.shape != pos.shape:
            raise ValueError("day alignment")
        same = d[pos, None] == d[~pos]
        if not same.any() or same.all():
            raise ValueError("need both same-day and other-day pairs")
        masks = {"same_day": same, "other_day": ~same}
    def metrics(x):
        case, control = x[pos], x[~pos]
        credit = (case[:, None] > control) + .5 * (case[:, None] == control)
        tp, tn = a @ (case >= 0.), b @ (control < 0.)
        stats = [((a @ credit) * b).sum(axis=1) / (p*q),
                 (tp + tn) / (p+q), .5 * (tp/p + tn/q), (tp+q-tn) / (p+q)]
        for mask in masks.values():
            den = ((a @ mask) * b).sum(axis=1)
            num = ((a @ (credit * mask)) * b).sum(axis=1)
            stats.append(np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0))
        return np.column_stack(stats)

    result = {}
    for name, x in scores.items():
        x = np.asarray(x)
        if x.shape not in (pos.shape, (len(pos), 20)) or not np.isfinite(x).all():
            raise ValueError("invalid margins")
        if x.ndim == 1:
            result[name] = metrics(x)
        else:
            result[name] = np.mean([metrics(panel) for panel in x.T], axis=0)
    # Average the three metrics, not predictions, within each paired resample.
    for side in SIDES:
        for track in TRACKS:
            names = [f"{side}{j}_{track}" for j in TRIALS]
            if all(key in result for key in names):
                result[f"{side}_{track}"] = np.mean([result[key] for key in names], axis=0)
    return result
