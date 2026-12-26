import numpy as np
import pytest

from masslinker_latent.fm.evaluation.pair_match import match_differences


def test_assignment_matches_direct_inner_products_and_reverses():
    rng = np.random.default_rng(149)
    a, b, c, d = rng.normal(size=(4, 25, 9, 5))
    cosine, score = match_differences(a, b, c, d)
    direct = (a*c + b*d - a*d - b*c).sum(axis=(1, 2))
    np.testing.assert_array_equal(score, direct > 0)
    for args, sign in [((b, a, c, d), -1), ((a, b, d, c), -1), ((b, a, d, c), 1)]:
        actual, credit = match_differences(*args)
        np.testing.assert_allclose(actual, cosine * sign)
        np.testing.assert_array_equal(credit, score if sign > 0 else 1 - score)
    shifted = match_differences(a + 3, b + 3, c * 1e-200, d * 1e-200)
    np.testing.assert_allclose(shifted[0], cosine, atol=1e-14)


def test_identical_masks_and_orthogonal_changes_tie():
    m = np.array([[True, False], [False, True]])
    v, score = match_differences(m, m, ~m, ~m)
    np.testing.assert_array_equal(v, [0., 0.])
    np.testing.assert_array_equal(score, [.5, .5])
    x = np.array([[1., 0.]] * 3)
    zero = np.zeros_like(x)
    y = np.array([[0., 1.], [1e-11, 1.], [2e-10, 1.]])
    _, score = match_differences(x, zero, y, zero)
    np.testing.assert_array_equal(score, [.5, .5, 1.])


def test_rejects_broadcast_nonfinite_and_nonreal_inputs():
    z = np.zeros((3, 2))
    for arg in (z[0], z[:1], z.T, z + np.inf, z + np.nan, z + 1j):
        with pytest.raises(ValueError):
            match_differences(z, z, z, arg)
