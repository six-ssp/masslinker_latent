import numpy as np
import pytest

from masslinker_latent.fm.evaluation.retention import cap_support


@pytest.mark.parametrize("shared", [False, True])
def test_subset_reproducible_and_matched(shared):
    x = np.random.default_rng(818).random((50, 80)) < .4
    x[0] = False
    x[1, 6:] = False
    orig = x.copy()
    y = cap_support(x, 13, seed=83, shared=shared)
    np.testing.assert_array_equal(orig, x)
    assert not (y & ~x).any()
    np.testing.assert_array_equal(y.sum(axis=1), np.minimum(13, x.sum(axis=1)))
    np.testing.assert_array_equal(y, cap_support(x, 13, seed=83, shared=shared))
    np.testing.assert_array_equal(x, cap_support(x, 80, seed=83, shared=shared))


def test_shared_priority_uses_one_order():
    x = np.ones((5, 80), dtype=bool)
    x[-1, :10] = False
    y = cap_support(x, 15, seed=29, shared=True)
    assert (y[:4] == y[0]).all()
    assert not (y[0] & x[-1] & ~y[-1]).any()
    np.testing.assert_array_equal(y[::-1], cap_support(x[::-1], 15, seed=29, shared=True))
    z = cap_support(x, 15, seed=29)
    assert not (z[:4] == z[0]).all()


def test_bad_support_and_limits():
    x = np.ones((2, 8), dtype=bool)
    for bad in (x[0], x.astype(float), x[:, :0]):
        with pytest.raises(ValueError):
            cap_support(bad, 2, seed=0)
    for bad in (0, -1, 9, True, 1.5):
        with pytest.raises(ValueError):
            cap_support(x, bad, seed=0)
    for bad in (None, -2, True, 2.5):
        with pytest.raises(ValueError):
            cap_support(x, 2, seed=bad)
