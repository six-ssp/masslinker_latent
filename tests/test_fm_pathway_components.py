import numpy as np
import pytest

from masslinker_latent.fm.evaluation.pathway_components import pathway_components


def test_decomposition_matches_full_score_and_cancels_offsets():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(37, 4, 256, 8))
    x[0, 0] = x[0, 1]
    r = pathway_components(x)
    np.testing.assert_allclose(r["shared_term"] + r["residual_term"],
                               r["full_cosine"], atol=1e-13)
    assert r["full_accuracy"][0] == .5 and r["positive_share"][0] == 0
    for side in ("positive", "negative"):
        assert np.all((r[side + "_share"] >= 0) & (r[side + "_share"] <= 1))
    offsets = rng.normal(size=(37, 4, 1, 8))
    np.testing.assert_allclose(pathway_components(x + offsets)["residual_cosine"][1:],
                               r["residual_cosine"][1:], atol=1e-13)
    np.testing.assert_allclose(pathway_components(x[:, :, ::-1])["shared_term"],
                               r["shared_term"], atol=1e-13)
    for y in (x[:0], x[:, :3], x[:, :, :32], x * np.nan):
        with pytest.raises(ValueError):
            pathway_components(y)


def test_scores_can_reverse_when_global_term_is_dropped():
    x = np.zeros((1, 4, 256, 1))
    x[:, 0] = 2
    x[:, 2] = 2
    x[:, 0, ::2] += 1
    x[:, 0, 1::2] -= 1
    x[:, 2, ::2] -= 1
    x[:, 2, 1::2] += 1
    r = pathway_components(x)
    assert r["shared_accuracy"] == r["full_accuracy"] == 1
    assert r["residual_accuracy"] == 0
    np.testing.assert_allclose(r["shared_term"], .8)
    np.testing.assert_allclose(r["residual_term"], -.2)
    np.testing.assert_allclose(r["full_cosine"], .6)
