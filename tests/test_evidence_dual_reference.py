import numpy as np
import pytest

from masslinker_latent.evidence.dual_reference import stable_effects


def test_reference_roster_and_rank_must_all_agree():
    x = np.zeros((5, 2, 256))
    x[:, 0, :6] = [6, -5, 4, 3, 2, 1]
    y = x.copy()
    y[3, 0, 1] *= -1
    y[0, 0, 5] = 6
    x[4, 0, 2] = 0
    x[:, 1, 5] = y[:, 1, 5] = -1
    x[:, 1, 0] = y[:, 1, 0] = 1e-11
    expected = np.zeros((2, 256), dtype=np.int8)
    expected[0, [0, 3]] = 1
    expected[1, 5] = -1
    np.testing.assert_array_equal(stable_effects(x, y), expected)
    np.testing.assert_array_equal(stable_effects(-y, -x), -expected)


def test_tie_order_and_invalid_inputs():
    x = np.ones((5, 1, 256))
    assert np.array_equal(stable_effects(x, x).nonzero()[1], np.arange(5))
    assert not stable_effects(x * 0, x * 0).any()
    for invalid in [x[:4], x[..., :2], x[:, :0], x[0], x.astype(int), x * np.nan]:
        with pytest.raises(ValueError):
            stable_effects(invalid, invalid)
    with pytest.raises(ValueError):
        stable_effects(x, x.repeat(2, 1))
