"""Synthetic tests for predeclared C transformations. No local data required."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_audit_t235.src.rt import reverse
from reports.phase0_baseline_20261226.fm2_audit_t235.src.rt_centers import centers, correlation


def test_rt_reversal_empty_and_legitimate_zero_center():
    x = np.zeros((2, 3, 60), np.float32)
    x[:, 0, 0] = -7.
    x[:, 0, 20:40] = np.linspace(0, 1800, 20)
    x[:, 0, 40:] = 17.
    before = x.copy()
    a = reverse(x, 'all_C')
    b = reverse(x, 'valid_C')
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    assert np.all(a[:, 1:, 20:40] == 1800)
    assert not b[:, 1:].any()
    assert (b[:, 0, 20] == 1800).all() and (b[:, 0, 39] == 0).all()
    for mode in ['original', 'valid_C', 'all_C']:
        y = reverse(x, mode)
        assert y.dtype == x.dtype and y.shape == x.shape and not np.shares_memory(x, y)
        np.testing.assert_array_equal(y[..., :20], x[..., :20])
        np.testing.assert_array_equal(y[..., 40:], x[..., 40:])
        np.testing.assert_allclose(reverse(y, mode), x, atol=1.3e-4)


def test_center_reversal_reflects_rbf_w_not_resorted():
    row = np.zeros((1, 60))
    row[:, :2] = [1.5, -2.3]
    row[:, 20:22] = [280., 921.]
    row[:, 40:] = 13.
    def curve(arr, u):
        w, c, b = np.split(arr, 3, axis=-1)
        return (w * np.exp(-.5 * ((u[:, None]-c)/b)**2)).sum(1)
    t = np.linspace(0., 1800., 1801)
    np.testing.assert_allclose(curve(row, 1800-t), curve(reverse(row, 'valid_C'), t))


def test_rt_rejects_unknown_arms_and_reduced_channels():
    with pytest.raises(ValueError):
        reverse(np.zeros((3, 60)), 'data_driven')
    with pytest.raises(ValueError):
        reverse(np.zeros((3, 4)), 'all_C')


def test_centers_exclude_unfit_windows_not_zero_values():
    x = np.zeros((3, 4, 60))
    x[0, :3, 0] = 1.
    x[1, 2, 0] = 1.
    x[0, :3, 20:40] = np.array([0., 3., 9.])[:, None]
    x[1, 2, 20:40] = 7.
    c, f = centers(x)
    after, _ = centers(reverse(x, 'all_C'))
    np.testing.assert_equal(f, [1/3, 1/3, 2/3, 0.])
    np.testing.assert_equal(c, [0., 3., 8., np.nan])
    np.testing.assert_equal(after, [1800., 1797., 1792., np.nan])
    assert correlation(c, after, f > 0) == -1.
    assert correlation(c, after, f > .5) is None
