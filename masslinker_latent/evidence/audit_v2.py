"""Post-lock descriptive audits. Never use the scoring functions for card creation."""
from collections import Counter
from itertools import combinations

import numpy as np


def _auc(y, scores):
    # Probability of correct ordering, with half credit for ties.
    ctrl = np.sort(scores[~y])
    pos = scores[y]
    lo = np.searchsorted(ctrl, pos, side="left")
    hi = np.searchsorted(ctrl, pos, side="right")
    return float((lo + hi).mean() / (2 * len(ctrl)))


def selective_audit(truth, study, gate, bins):
    """Evaluate sealed scores within each study, roster and reference draw.

    Inputs: truth and study [N], gate [rosters,N], bins [rosters,N] for
    cards or [rosters,draws,N] for the original draw-by-draw estimand.
    Return retained-mass-weighted metrics. AUC/BA exclude one-class cells,
    whose observations still count for coverage and accuracy.
    """
    truth, study, gate, bins = map(np.asarray, (truth, study, gate, bins))
    if bins.ndim == 2:
        bins = bins[:, None, :]
    n = truth.size
    if (not n or truth.shape != (n,) or not np.isin(truth, [0, 1]).all()
            or study.shape != (n,) or not gate.size or bins.ndim != 3 or not bins.size
            or gate.shape != (bins.shape[0], n) or bins.shape[2] != n
            or not np.isfinite(gate).all() or not np.isfinite(bins).all()):
        raise ValueError("unaligned inputs or missing values")
    y = truth.astype(bool)
    concordant = (gate[:, None, :] >= 0) == (bins >= 0)
    score = .5 * (gate[:, None, :] + bins)
    a = np.abs(score)
    keep = {"all": np.ones_like(concordant), "agree": concordant, "conflict": ~concordant,
            "low": a < .25, "middle": (.25 <= a) & (a < .5), "high": a >= .5,
            "ge25": a >= .25, "agree25": concordant & (a >= .25),
            "agree50": concordant & (a >= .5)}
    groups = [np.flatnonzero(study == s) for s in np.unique(study)]
    if sum(map(len, groups)) != n:
        raise ValueError("missing study")
    result = {}
    for name, mask in keep.items():
        used = int(mask.sum())
        correct = int((mask & ((score >= 0) == y)).sum())
        valid = 0
        auc = ba = 0.
        for group in groups:
            for r, d in np.ndindex(score.shape[:2]):
                idx = group[mask[r, d, group]]
                target = y[idx]
                if not target.any() or target.all():
                    continue
                val = score[r, d, idx]
                valid += len(idx)
                auc += len(idx) * _auc(target, val)
                ba += len(idx) * .5 * ((val[target] >= 0).mean() + (val[~target] < 0).mean())
        result[name] = dict(
            calls=used, total=int(mask.size), valid=valid, coverage=used / mask.size,
            acc=correct / used if used else None,
            ba=float(ba / valid) if valid else None, auc=auc / valid if valid else None)
    return result


def stability(families):
    """One family per specimen, five {item: signed effect} dictionaries each.

    Jaccard averages over nonempty unions. Sign denominators use common
    entries only. A zero contribution is not a same-sign effect.
    """
    counts = Counter()
    jaccard = 0.
    for family in families:
        if len(family) != 5:
            raise ValueError("five rosters required")
        for f in family:
            if not all(np.isfinite(v) for v in f.values()):
                raise ValueError("nonfinite effect")
        counts["specimens"] += 1
        common = set.intersection(*(set(f) for f in family))
        same = sum(all(f[k] > 0 for f in family) or all(f[k] < 0 for f in family)
                   for k in common)
        counts["all5_items"] += len(common)
        counts["all5_signed"] += same
        counts["any5"] += bool(common)
        counts["any5_signed"] += bool(same)
        for x, y in combinations(family, 2):
            inter, union = x.keys() & y.keys(), x.keys() | y.keys()
            counts["pairs"] += 1
            counts["slots"] += min(len(x), len(y))
            counts["shared"] += len(inter)
            counts["same_sign"] += sum(bool((x[k] > 0 and y[k] > 0)
                                            or (x[k] < 0 and y[k] < 0)) for k in inter)
            if union:
                counts["nonempty_pairs"] += 1
                jaccard += len(inter) / len(union)

    def ratio(num, den):
        return num / counts[den] if counts[den] else None

    return dict(counts, overlap=ratio(counts["shared"], "slots"),
                jaccard=ratio(jaccard, "nonempty_pairs"),
                signed=ratio(counts["same_sign"], "shared"),
                signed5=ratio(counts["all5_signed"], "all5_items"))
