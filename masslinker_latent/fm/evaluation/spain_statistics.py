"""Post-seal summaries for the three independent MSV000092213 panels.

Call only after both prediction receipts have been verified. No file access,
training, prediction, reordering or output of row-level data. All metrics are
conditional on the locked scores, reference lists, swaps and release decisions.
"""
import numpy as np
from scipy.stats import mannwhitneyu

from ...llm.protocol import ARMS

SEED = 76085
DRAWS = 5000
BUDGETS = ("ref10", "ref5", "single")
MAIN = "a0_ref10"
METRICS = ("auc", "acc", "ba", "positive_rate")
COUNTS = ("n", "scored", "calls", "correct")


def _ratio(num, den):
    return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)


def _summary(series):
    """Entry 0 is the observed estimate, entries 1..5000 are bootstrap draws."""
    row = {"ci": {}, "valid_draws": {}}
    for k, v in series.items():
        if k in COUNTS:
            row[k] = int(v[0]) if float(v[0]).is_integer() else float(v[0])
            continue
        row[k] = float(v[0]) if np.isfinite(v[0]) else None
        usable = v[1:][np.isfinite(v[1:])]
        row["valid_draws"][k] = len(usable)
        row["ci"][k] = (np.quantile(usable, [.025, .975]).tolist()
                        if len(usable) else [None, None])
    return row


def _difference(left, right):
    return _summary({k: left[k] - right[k] for k in METRICS})


class _Resamples:
    """Generate a single set of stratified row multiplicities per panel."""

    def __init__(self, y):
        y = np.asarray(y)
        if (y.ndim != 1 or y.dtype.kind not in "iufb" or not np.isin(y, [0, 1]).all()
                or not np.any(y == 1) or not np.any(y == 0)):
            raise ValueError("baseline needs both classes and one binary label per key")
        self.pre = y.astype(bool)
        rng = np.random.default_rng(SEED)
        self.weights = np.ones((DRAWS + 1, len(y)))
        for group in (self.pre, ~self.pre):
            n = int(group.sum())
            self.weights[1:, group] = rng.multinomial(n, np.full(n, 1/n), DRAWS)

    def series(self, scores, keep=None, calls=None):
        # Only threshold baseline quantitative models. Qwen callers must supply
        # their actual directional calls independently of the reproduced numbers.
        if calls is None:
            calls = (scores >= 0).astype(float)
        if keep is None:
            keep = np.ones_like(self.pre)
        called = keep & np.isfinite(calls)
        scored = keep & np.isfinite(scores)
        w = self.weights
        n = w @ keep
        p, c = scored & self.pre, scored & ~self.pre
        # Each evaluated positive-negative pair has weight w_i * w_j.
        # Counting ties explicitly keeps all-equal scores at 0.5.
        a, b = scores[p, None], scores[c]
        kernel = (a > b) + .5 * (a == b)
        pw, cw = w[:, p], w[:, c]
        pairs = pw.sum(1) * cw.sum(1)
        auc = _ratio(((pw @ kernel) * cw).sum(1), pairs)
        hit = called & (calls == self.pre)
        tp = w @ (hit & self.pre)
        tn = w @ (hit & ~self.pre)
        cp = w @ (called & self.pre)
        cc = w @ (called & ~self.pre)
        total = len(self.pre)
        return dict(n=n, scored=w @ scored, calls=cp+cc, correct=tp+tn,
                    coverage=n/total, score_coverage=(w @ scored)/total,
                    call_coverage=(cp+cc)/total, auc=auc, acc=_ratio(tp+tn, cp+cc),
                    ba=.5*(_ratio(tp, cp) + _ratio(tn, cc)),
                    positive_rate=_ratio(w @ (called & (calls == 1)), cp+cc))


def _margins(arrays, prefix, n, *, with_ml=True):
    names = ["a0_"+k for k in BUDGETS] + ["z_g"] + ["z_b_"+k for k in BUDGETS]
    if with_ml:
        names.extend(("ml_single", "ml_batch"))
    values = {k: np.asarray(arrays[prefix+k], dtype=float) for k in names}
    if any(v.shape != (n,) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("margins must be aligned and finite")
    for budget in BUDGETS:
        expected = .5 * (values["z_g"] + values["z_b_"+budget])
        if not np.allclose(expected, values["a0_"+budget], rtol=1e-12, atol=1e-12):
            raise ValueError("frozen Rule A0 identity mismatch")
    return values


def _selective(rs, models):
    score = models[MAIN]
    agree = (models["z_g"] >= 0) == (models["z_b_ref10"] >= 0)
    a = abs(score)
    subsets = dict(agree=agree, conflict=~agree, low=a < .25, middle=(a >= .25) & (a < .5),
                   high=a >= .5, ge25=a >= .25, agree25=agree & (a >= .25),
                   agree50=agree & (a >= .5))
    return {k: _summary(rs.series(score, mask)) for k, mask in subsets.items()}


def _swaps(rs, models, arrays, main):
    # Single-branch controls use the same three replacements as the joint arm.
    groups = {"both": [], "gate_only": [], "bins_only": []}
    for i in range(3):
        s = _margins(arrays, f"swap{i}_", len(rs.pre), with_ml=False)
        groups["both"].append(rs.series(s[MAIN]))
        groups["gate_only"].append(rs.series(.5 * (s["z_g"] + models["z_b_ref10"])))
        groups["bins_only"].append(rs.series(.5 * (models["z_g"] + s["z_b_ref10"])))

    def compare(series):
        return dict(metrics=_summary(series), drop=_difference(main, series))

    result = {}
    for name, runs in groups.items():
        # Average metrics *within* every bootstrap replicate. Do not average
        # prediction vectors and do not treat three runs as three cohorts.
        mean = {k: np.mean([run[k] for run in runs], axis=0) for k in main}
        result[name] = {str(i): compare(run) for i, run in enumerate(runs)}
        result[name]["mean"] = compare(mean)
    return result


def _time_control(rs, acquisition):
    n = len(rs.pre)
    values = np.full(n, np.nan) if acquisition is None else np.asarray(acquisition, dtype=float)
    if values.shape != (n,) or np.isinf(values).any():
        raise ValueError("expected numeric acquisition times or missing values")
    available = np.isfinite(values)
    # Later acquisition is positive. Never choose the better orientation.
    m = _summary({"auc": rs.series(values, available)["auc"]})
    reason = None
    if not available.any():
        reason = "no_trusted_header_time_or_order"
    elif m["auc"] is None:
        reason = "only_one_class_with_time"
    elif not available.all():
        reason = "incomplete_time_coverage"
    return dict(available=int(available.sum()), auc=m["auc"], ci=m["ci"]["auc"],
                valid_draws=m["valid_draws"]["auc"], reason=reason)


def _longitudinal(rs, models, post):
    """Exploratory unpaired comparison, conditional on independent groups.

    Unknown repeat participation might violate this assumption. Neither the
    intervals nor the two-sided U test identify a within-person effect.
    """
    n, m = int(rs.pre.sum()), len(post[MAIN])
    if not m:
        return {}
    rng = np.random.default_rng(SEED)
    pre_draws = rng.integers(n, size=(DRAWS, n))
    post_draws = rng.integers(m, size=(DRAWS, m))
    result = {}
    for name, margin in models.items():
        x, z = margin[rs.pre], post[name]
        shifts, centers = {}, {}
        for stat in (np.mean, np.median):
            u, v = float(stat(x)), float(stat(z))
            centers[stat.__name__+"_pre"] = u
            centers[stat.__name__+"_post"] = v
            delta = stat(z[post_draws], axis=1) - stat(x[pre_draws], axis=1)
            shifts[stat.__name__+"_shift"] = np.r_[v-u, delta]
        test = mannwhitneyu(z, x, alternative="two-sided", method="asymptotic")
        result[name] = dict(n_pre=n, n_post=m, mw_p=float(test.pvalue),
                            **centers, **_summary(shifts))
    return result


def _responses(rs, qwen, keys):
    """Always score against recipients. A valid deferral need not be a release."""
    if qwen is None or set(qwen) != set(ARMS):
        raise ValueError("five complete arms required")
    by_arm = {}
    responses = {}
    for arm in ARMS:
        rows = qwen[arm]
        if len(rows) != len(rs.pre):
            raise ValueError("unaligned response count")
        if any(row.get("arm", arm) != arm or row.get("key", key) != key
               for key, row in zip(keys, rows)):
            raise ValueError("wrong response arm or recipient order")
        score = np.asarray([r["score"] for r in rows], dtype=float)
        call = np.asarray([r["call"] for r in rows], dtype=float)
        verified = np.asarray([r["verified"] for r in rows])
        accepted = np.asarray([r["accepted"] for r in rows])
        if (score.shape != rs.pre.shape or call.shape != rs.pre.shape
                or np.isinf(score).any() or np.isinf(call).any()
                or not np.isin(call[np.isfinite(call)], [0., 1.]).all()
                or any(a.dtype.kind != "b" or a.shape != rs.pre.shape
                       for a in (verified, accepted))):
            raise ValueError("invalid decision or flag")
        masks = dict(raw=np.ones_like(rs.pre), guarded=verified, released=verified & accepted)
        responses[arm] = (score, call, masks)
        by_arm[arm] = {k: rs.series(score, mask, call) for k, mask in masks.items()}

    real, swap = by_arm["real_card"], by_arm["full_swap"]
    drop = {k: _difference(real[k], swap[k]) for k in real}
    # When rejection or deferral differs, also report a like-for-like comparison
    # on common recipients with both a number and a directional call in each arm.
    common = {}
    a, b, keep = responses["real_card"]
    c, d, other = responses["full_swap"]
    for k in keep:
        same = keep[k] & other[k] & np.isfinite([a, b, c, d]).all(0)
        one, two = rs.series(a, same, b), rs.series(c, same, d)
        common[k] = dict(n=int(same.sum()), drop=_difference(one, two))
    metrics = {arm: {k: _summary(v) for k, v in rows.items()} for arm, rows in by_arm.items()}
    return dict(qwen=metrics, full_swap_drop=drop, full_swap_common=common)


def score_panel(panel, y, arrays, *, qwen=None, acquisition=None):
    """Score in-memory baseline arrays, PRE=1 vs CONTROL=0, no cross-panel pooling.

    Arrays use the sealed baseline order, plus independent post_* arrays. A0
    uses the mean of the 20 frozen reference draws, with a fixed >=0 cut.
    For POLAR supply arm -> recipient-ordered records (score, call, verified,
    accepted). Missing scores/calls remain undefined. Optional acquisition is a
    trusted numeric timestamp/order vector. Never use filenames as a proxy.
    All differences are left minus right, shifts are POST minus PRE. Intervals
    are percentile limits across valid paired draws with no multiplicity correction.
    """
    if panel not in ("POLAR", "APOLAR", "HILIC"):
        raise ValueError("unknown panel")
    rs = _Resamples(y)
    n = len(rs.pre)
    keys, post_keys = np.asarray(arrays["keys"]), np.asarray(arrays["post_keys"])
    if (keys.shape != (n,) or post_keys.ndim != 1
            or len(np.unique(np.concatenate([keys, post_keys]))) != n + len(post_keys)):
        raise ValueError("keys must be unique within the panel")
    models = _margins(arrays, "", n)
    post = _margins(arrays, "post_", len(post_keys))
    series = {name: rs.series(score) for name, score in models.items()}
    main = series[MAIN]
    result = dict(panel=panel, seed=SEED, draws=DRAWS,
                  counts=dict(baseline=n, pre=int(rs.pre.sum()), control=int((~rs.pre).sum()),
                              post=len(post_keys)),
                  models={k: _summary(v) for k, v in series.items()},
                  main_minus={k: _difference(main, v) for k, v in series.items() if k != MAIN},
                  selective=_selective(rs, models), time=_time_control(rs, acquisition),
                  longitudinal=_longitudinal(rs, models, post))
    if panel == "POLAR":
        result["swaps"] = _swaps(rs, models, arrays, main)
        result.update(_responses(rs, qwen, keys))
    elif qwen is not None:
        raise ValueError("language model evaluated only on POLAR")
    return result
