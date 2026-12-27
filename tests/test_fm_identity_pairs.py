import numpy as np
import pytest
import torch

from masslinker_latent.fm.members.identity_pairs import compare_views, draw_comparisons


def test_pairs_are_in_stratum_and_different():
    site = np.array(["a", "b", "c", "a", "c", "c"])
    z = draw_comparisons(site, 512, np.random.default_rng(20))
    np.testing.assert_array_equal(z, draw_comparisons(site, 512, np.random.default_rng(20)))
    assert not (z[:, 0] == z[:, 1]).any()
    assert (site[z[:, 0]] == site[z[:, 1]]).all()
    assert set(z.ravel()) == {0, 2, 3, 4, 5}
    with pytest.raises(ValueError):
        draw_comparisons(np.arange(3), 2, np.random.default_rng(20))


def test_comparisons_match_swap_and_tie():
    x = torch.zeros(3, 2, 2, 256, 2)
    x[:, 0, :, 0, 0] = 2
    x[1, :, 1] = x[1, :, 1].flip(0)
    x[:, 1, 1, 1, :] = 1e3
    support = torch.ones(x.shape[:-1], dtype=torch.bool)
    support[:, 0, 0, 1] = False
    support[2] = False
    x.requires_grad_()
    loss, stats = compare_views(x, support)
    assert loss.item() == 1
    assert stats["accuracy"].item() == .5
    assert stats["empty"].item() == 1
    assert stats["degenerate"].item() == 1
    assert compare_views(x[:1], support[:1])[0].item() == 0
    assert compare_views(x[1:2], support[1:2])[0].item() == 2
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[..., 1, :].count_nonzero() == 0
    with pytest.raises(ValueError):
        compare_views(x, support.float())
