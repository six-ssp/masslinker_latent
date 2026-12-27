"""Synthetic margins only. No files, trained models, or real outcomes."""
import json

import numpy as np
import pytest
from scipy.stats import rankdata

from masslinker_latent.fm.evaluation.spain_statistics import (
    ARMS, DRAWS, MAIN, SEED, _Resamples, score_panel,
)


def _fixture():
    y = np.array([0, 1]*10)
    keys = [f"mock-{i}" for i in range(len(y))]
    arrays = {"keys": keys, "post_keys": ["post-a", "post-b", "post-c"]}

    def add(prefix, g, b):
        arrays[prefix+"z_g"] = g
        for name in ("single", "ref5", "ref10"):
            arrays[prefix+"z_b_"+name] = b
            arrays[prefix+"a0_"+name] = .5 * (g+b)
        arrays[prefix+"ml_single"] = -g
        arrays[prefix+"ml_batch"] = g

    x = (2*y-1).astype(float)
    add("", x, x)
    add("post_", np.full(3, -2.), np.full(3, -2.))
    add("swap0_", -x, -x)
    add("swap1_", np.zeros_like(x), np.zeros_like(x))
    add("swap2_", -x, -x)
    qwen = {}
    for arm in ARMS:
        scores = -x if arm == "full_swap" else x
        if arm == "zeroed_card":
            scores = np.zeros_like(x)
        qwen[arm] = [dict(key=k, arm=arm, score=s, call=int(s > 0) if s else None,
                          accepted=bool(s), verified=True) for k, s in zip(keys, scores)]
    return y, arrays, qwen


def test_stratified_resampling_ties_and_constant_margins():
    y, arrays, qwen = _fixture()
    out = score_panel("POLAR", y, arrays, qwen=qwen)
    assert out["draws"] == DRAWS == 5000 and out["seed"] == SEED == 76085
    model = out["models"][MAIN]
    assert model["auc"] == model["acc"] == model["ba"] == 1.
    assert model["ci"]["auc"] == [1., 1.]
    assert out["main_minus"]["ml_batch"]["ci"]["ba"] == [0., 0.]
    assert out["main_minus"]["ml_single"]["ci"]["acc"] == [1., 1.]
    assert out["swaps"]["both"]["1"]["metrics"]["auc"] == .5
    assert out["swaps"]["both"]["1"]["metrics"]["positive_rate"] == 1.
    assert out["swaps"]["gate_only"]["0"]["drop"]["acc"] == .5
    # Mean metric is distinct from the metric of mean margins.
    assert out["swaps"]["both"]["mean"]["metrics"]["auc"] == pytest.approx(1/6)
    assert out["swaps"]["both"]["mean"]["drop"]["ci"]["auc"] == pytest.approx([5/6, 5/6])
    assert out["full_swap_drop"]["raw"]["ci"]["acc"] == [1., 1.]
    assert out["full_swap_common"]["guarded"]["n"] == len(y)
    zero = out["qwen"]["zeroed_card"]["guarded"]
    assert zero["n"] == len(y) and zero["calls"] == 0
    assert zero["auc"] == .5 and zero["ba"] is None and zero["acc"] is None
    assert zero["valid_draws"]["acc"] == 0 and zero["ci"]["acc"] == [None, None]
    assert out["qwen"]["zeroed_card"]["released"]["coverage"] == 0.
    assert out["time"]["available"] == 0 and out["time"]["auc"] is None
    post = out["longitudinal"][MAIN]
    assert post["n_pre"] == 10 and post["n_post"] == 3
    assert post["ci"]["median_shift"] == [-3., -3.]
    assert post["mean_shift"] == -3. and 0. <= post["mw_p"] <= 1.
    public = json.dumps(out, allow_nan=False)
    assert "mock-" not in public and "post-a" not in public


def test_qwen_missing_direction_and_rejected_rows_keep_distinct_denominators():
    y, arrays, qwen = _fixture()
    arm = qwen["real_card"]
    arm[0].update(verified=False, score=None)
    arm[1].update(verified=False, accepted=False, call=None)
    arm[2].update(accepted=False)
    arm[3].update(call=0, verified=False)
    out = score_panel("POLAR", y, arrays, qwen=qwen)
    response = out["qwen"]["real_card"]
    raw = response["raw"]
    assert raw["n"] == 20 and raw["scored"] == 19 and raw["calls"] == 19
    assert raw["auc"] == 1. and raw["acc"] == 18/19
    assert raw["ba"] == pytest.approx((1. + 8/9)/2)
    assert response["guarded"]["n"] == 17
    assert response["released"]["n"] == 16
    assert out["full_swap_common"]["raw"]["n"] == 18
    assert out["full_swap_common"]["released"]["n"] == 16


def test_selective_boundaries_and_temporal_direction():
    y, arrays, _ = _fixture()
    gate = arrays["z_g"].copy()
    gate[:4] = [0., .25, -.5, .25]
    arrays["z_g"] = gate
    for k in ("single", "ref5", "ref10"):
        bins = gate.copy()
        bins[3] = -.75
        arrays["z_b_"+k] = bins
        arrays["a0_"+k] = .5*(gate+bins)
    out = score_panel("HILIC", y, arrays, acquisition=-y)
    subset = out["selective"]
    assert subset["low"]["n"] == 1 and subset["low"]["acc"] == 0.
    assert subset["middle"]["n"] == 2 and subset["high"]["n"] == 17
    assert subset["agree25"]["n"] == 18 and subset["agree50"]["n"] == 17
    conflict = subset["conflict"]
    assert conflict["n"] == 1 and conflict["coverage"] == .05
    assert conflict["auc"] is None and conflict["ba"] is None
    assert conflict["acc"] == 0. and 0 < conflict["valid_draws"]["acc"] < DRAWS
    assert out["time"]["auc"] == 0. and out["time"]["ci"] == [0., 0.]
    assert "qwen" not in out and "swaps" not in out


def test_weights_agree_with_explicit_repeated_rows():
    y = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    x = np.array([-.1, -.1, .5, 0, -.1, -.4, .2, 0])
    rs = _Resamples(y)
    np.testing.assert_equal(rs.weights, _Resamples(y).weights)
    values = rs.series(x)
    for k in (0, 1, 2, 100, DRAWS):
        indices = np.repeat(np.arange(len(y)), rs.weights[k].astype(int))
        z, score = y[indices].astype(bool), x[indices]
        p, c = int(z.sum()), int((~z).sum())
        assert p == 3 and c == 5
        correct = (score >= 0) == z
        auc = (rankdata(score)[z].sum() - p*(p+1)/2)/(p*c)
        assert values["auc"][k] == auc
        assert values["acc"][k] == correct.mean()
        assert values["ba"][k] == .5*(correct[z].mean() + correct[~z].mean())


def test_missing_time_stays_missing_and_no_direction_search():
    y, arrays, _ = _fixture()
    time = np.where(y, np.nan, 0.)
    out = score_panel("APOLAR", y, arrays, acquisition=time)
    assert out["time"]["available"] == 10
    assert out["time"]["auc"] is None
    assert out["time"]["reason"] == "only_one_class_with_time"


def test_alignment_and_protocol_errors():
    y, arrays, qwen = _fixture()
    with pytest.raises(ValueError):
        score_panel("POLAR", y, arrays, qwen={})
    qwen["full_swap"].reverse()
    with pytest.raises(ValueError, match="recipient"):
        score_panel("POLAR", y, arrays, qwen=qwen)
    with pytest.raises(ValueError):
        score_panel("POOLED", y, arrays)
    with pytest.raises(ValueError):
        score_panel("APOLAR", y, {**arrays, "keys": arrays["keys"][::-2]})
    with pytest.raises(ValueError):
        score_panel("APOLAR", np.ones_like(y), arrays)
    with pytest.raises(ValueError):
        score_panel("APOLAR", y, {**arrays, MAIN: -arrays[MAIN]})
    with pytest.raises(ValueError):
        score_panel("APOLAR", y, {**arrays, "post_keys": arrays["keys"][:3]})
