import numpy as np
import pytest

from masslinker_latent.fm.evaluation.paired_recovery import paired_errors


def test_offset_and_shape_are_different():
    y = np.array([[[[2.], [6.], [np.nan]], [[1.], [1.], [np.nan]]]])
    x = np.array([[[[3.], [3.], [np.nan]], [[0.], [0.], [np.nan]]]])
    r = paired_errors(x, y, np.isfinite(y[..., 0]))
    assert r["delta_power"].item() == 13
    assert r["delta_error"].item() == 4
    assert r["centered_power"].item() == r["centered_error"].item() == 4
    assert r["swap"].item() - r["real"].item() == 9


def test_pool_before_forming_ratios():
    gen = np.random.default_rng(33)
    y = gen.normal(size=(4, 2, 13, 2))
    m = np.zeros(y.shape[:-1], bool)
    for i in range(4):
        m[i, :, :i + 1] = True
    for x, expected in [(y, 1.), (y * 0, 0.), (y[:, ::-1], -3.)]:
        r = paired_errors(x, y, m)
        for k in ("delta", "centered"):
            assert 1 - r[k + "_error"].mean() / r[k + "_power"].mean() == pytest.approx(expected)
        assert r["centered_power"][0].sum() == 0


def test_invalid_masks_and_nonfinite_errors():
    x = np.ones((3, 2, 4, 2))
    m = np.ones(x.shape[:-1], bool)
    for bad in [m[:, 0], m.astype(int), ~m]:
        with pytest.raises(ValueError):
            paired_errors(x, x, bad)
    m[0, 0, 0] = False
    with pytest.raises(ValueError):
        paired_errors(x, x, m)
    m[0, 0, 0] = True
    x[1, 1, 2] = np.nan
    with pytest.raises(ValueError):
        paired_errors(x, x, m)
