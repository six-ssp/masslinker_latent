"""Post-release summary. No scoring data are read by generation or fitting."""
import numpy as np
from .response_audit import DEFER


def _row(y, call, score, keep):
    present = keep & np.isfinite(call)
    scored = keep & np.isfinite(score)
    hit = present & (call == y)
    pairable = all(np.any(present & (y == k)) for k in (0, 1))
    both = all(np.any(scored & (y == k)) for k in (0, 1))
    if both:
        c = np.sort(score[scored & (y == 0)])
        p = score[scored & (y == 1)]
        auc = float((np.searchsorted(c, p, "left") + np.searchsorted(c, p, "right")).mean()
                    / (2 * len(c)))
    else:
        auc = None
    return dict(selected=int(keep.sum()), calls=int(present.sum()), correct=int(hit.sum()),
                scored=int(scored.sum()), auc=auc, ba=(
                    float(np.mean([hit[present & (y == k)].mean() for k in (0, 1)]))
                    if pairable else None))


def _weighted(items, metric, n):
    amount = sum(d[n] for d in items if d[metric] is not None)
    return (sum(d[n] * d[metric] for d in items if d[metric] is not None) / amount
            if amount else None), amount


def clinical_summary(studies, outcomes, records, expected):
    """Weight within-study estimates by retained size. No prediction imputation.

    Use the recipient's outcome even when supplied with a donor's evidence.
    'eligible' uses the presented rule, 'accepted' the parsed model decision.
    'numeric' is a separate check on reproduced scores, never a fallback.
    """
    studies, y = np.asarray(studies), np.asarray(outcomes)
    n = len(records)
    if (not n or n != len(expected) or studies.shape != (n,) or y.shape != (n,)
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("invalid scoring panel")
    call = np.asarray([r["call"] for r in records], dtype=float)
    score = np.asarray([r["score"] for r in records], dtype=float)
    if (not np.isin(call[np.isfinite(call)], [0, 1]).all() or np.isinf(score).any()
            or np.isinf(call).any()):
        raise ValueError("invalid parsed score")
    accepted = np.asarray([r["accepted"] for r in records], dtype=bool)
    agree = np.asarray([q["track_agreement"] != "discordant" for q in expected])
    eligible = agree & np.asarray([q["margin_band"] != "low" for q in expected])
    defer = np.asarray([r["tier"] == DEFER for r in records])
    all_rows = np.ones(n, dtype=bool)
    signed = np.where(np.isfinite(score), (score >= 0).astype(float), np.nan)
    selections = {"all": all_rows, "agree": agree, "eligible": eligible,
                  "accepted": accepted, "accepted_eligible": accepted & eligible,
                  "numeric": all_rows}
    result = {}
    for name, mask in selections.items():
        calls = signed if name == "numeric" else call
        pieces = [_row(y, calls, score, mask & (studies == s)) for s in np.unique(studies)]
        ct = {k: sum(x[k] for x in pieces) for k in ("selected", "calls", "correct", "scored")}
        if ct["selected"] != int(mask.sum()):
            raise ValueError("missing study")
        ba, n_ba = _weighted(pieces, "ba", "calls")
        auc, n_auc = _weighted(pieces, "auc", "scored")
        result[name] = dict(**ct, acc=ct["correct"]/ct["calls"] if ct["calls"] else None,
                            coverage=ct["selected"]/n, call_coverage=ct["calls"]/n,
                            correct_fraction=ct["correct"]/n, ba=ba, auc=auc,
                            ba_n=n_ba, auc_n=n_auc)
    result["decisions"] = dict(n=n, deferred=int(defer.sum()),
                               improperly_accepted=int((accepted & ~eligible).sum()),
                               requested_but_not_accepted=int((eligible & ~accepted).sum()))
    return result


def chance_envelope(studies, outcomes, records, *, seed=76085, draws=5000):
    """Descriptive chance range, conditional on each site's readable predictions.

    Shuffle outcome assignments *only in post-lock scoring*. Keep each
    site's score/call missingness and class counts, never mix sites.
    These are reference quantiles, not new model calls or a confidence
    interval for performance on a new cohort.
    """
    rng = np.random.default_rng(seed)
    studies, y = np.asarray(studies), np.asarray(outcomes)
    if (studies.shape != (len(records),) or y.shape != studies.shape
            or not np.isin(y, [0, 1]).all() or draws <= 0):
        raise ValueError("invalid permutation inputs")
    dist = {k: np.zeros(draws) for k in ("acc", "ba", "auc")}
    weights = dict.fromkeys(dist, 0)
    for field in ("call", "score"):
        observed = np.asarray([r[field] for r in records], dtype=float)
        for group in np.unique(studies):
            idx = np.flatnonzero((studies == group) & np.isfinite(observed))
            n = len(idx)
            if not n:
                continue
            x = observed[idx]
            p = int(y[idx].sum())
            c = n - p
            labels = rng.permuted(np.broadcast_to(y[idx], (draws, n)), axis=1)
            if field == "call":
                if not np.isin(x, [0, 1]).all():
                    raise ValueError("invalid class")
                tp = labels @ x
                tn = c - x.sum() + tp
                dist["acc"] += tp + tn
                weights["acc"] += n
                if p and c:
                    dist["ba"] += .5 * n * (tp/p + tn/c)
                    weights["ba"] += n
            elif p and c:
                ordered = np.sort(x)
                ranks = (1 + np.searchsorted(ordered, x, "left")
                         + np.searchsorted(ordered, x, "right")) * .5
                dist["auc"] += n * ((labels @ ranks) - p*(p+1)/2) / (p*c)
                weights["auc"] += n
    return {key: np.quantile(v / weights[key], [.025, .5, .975]).tolist()
            if weights[key] else None for key, v in dist.items()}
