"""Brute force pair exclusion and manipulation checks using synthetic spectra."""

import numpy as np
import pytest

from masslinker_latent.fm.evaluation.background import background_pairs


def test_pair_background():
    rng = np.random.default_rng(213)
    x = rng.normal(size=(14, 66, 5)).astype("f4")
    x[:, :, 0] = 3.
    x[:, :, 1] *= .001
    m = rng.random(x.shape[:2]) < .56
    m[:, :2] = False
    m[:4, 0] = True
    m[:5, 1] = True
    x[~m] = np.nan
    a, b, joint, count = background_pairs(x, m)
    floors = np.array([.025, .01, .01, .01, .01])
    for i, j in zip(*np.triu_indices(len(m), 1)):
        peers = m.copy()
        peers[[i, j]] = False
        eligible = m[i] & m[j] & (peers.sum(0) >= 3)
        assert count[i, j] == eligible.sum()
        assert joint[i, j] == (m[i] & m[j]).sum()
        bg = np.array([x[peers[:, t], t].astype("f8").mean(0) for t in np.flatnonzero(eligible)])
        for base, actual in ((0, a), (bg, b)):
            y = x[[i, j]][:, eligible].astype("f8") - base
            y -= y.mean(axis=1, keepdims=True)
            y /= np.maximum(np.sqrt((y*y).mean(axis=1, keepdims=True)), floors)
            np.testing.assert_allclose((y[0] * y[1]).mean(), actual[i, j], atol=1.e-7)
    x[~m] = 1.e20
    for old, new in zip((a, b, joint, count), background_pairs(x, m)):
        np.testing.assert_array_equal(old, new)


def test_minimum_peers_and_window_offsets():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(6, 10, 5))
    m = np.ones(x.shape[:2], bool)
    m[4:, 7:] = False
    a, b, joint, count = background_pairs(x, m)
    assert joint[0, 1] == 10 and count[0, 1] == 7
    m[4, 7] = True
    assert background_pairs(x, m)[3][0, 1] == 8
    m[4, 7] = False
    a2, b2, _, _ = background_pairs(x + rng.normal(size=(10, 5)), m)
    np.testing.assert_allclose(b, b2, atol=1.e-7)
    assert not np.allclose(a, a2)
    x[1, 1, 2] = np.nan
    with pytest.raises(ValueError):
        background_pairs(x, m)
