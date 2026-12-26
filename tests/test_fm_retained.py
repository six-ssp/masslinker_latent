import numpy as np
import pytest
import torch

from masslinker_latent.fm.evaluation import frozen_scores
from masslinker_latent.fm.evaluation.profile_channels import profile_channels
from masslinker_latent.fm.evaluation.retained import RetainedProfiles, branch_scale
from masslinker_latent.fm.members.profiles import ProfileFM


def sample():
    torch.manual_seed(114)
    graph = torch.eye(256, dtype=torch.bool)
    graph[1:8, 0] = True
    graph[:16, 107] = True
    net = ProfileFM([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    values = torch.randn(20, 256, 5)
    keep = torch.rand(20, 256) > .25
    keep[:, 0] = True
    return net, values, keep, torch.arange(20) % 2


def test_fixed_weight_and_freezing():
    net, x, m, p = sample()
    model = RetainedProfiles(net)
    with pytest.raises(ValueError):
        model(x, m, p)
    net.eval()
    with pytest.raises(ValueError):
        model(x, m, p)
    assert branch_scale(1828, 128) == np.sqrt(3656 / 32768)
    with pytest.raises(ValueError):
        branch_scale(0, 16)


def test_whole_member_mask_and_independent_query():
    net, x, m, p = sample()
    model = RetainedProfiles(net.eval().requires_grad_(False))
    hidden = torch.zeros_like(m)
    hidden[:, 0] = True
    before = model(x, m, p, hidden)
    full, flags = profile_channels(net.members, x, m, "two", hidden=hidden)
    assert not flags[:, :8, 0].any()
    assert torch.equal(full, before[..., :-16])
    assert torch.equal(before[..., -16:], net(x, m, p, hidden) * model.scale)
    x[:, 0] = torch.nan
    x[1:] = 42
    torch.testing.assert_close(model(x[:1], m[:1], p[:1], hidden[:1]), before[:1])
    torch.testing.assert_close(model(x, m, p, hidden)[:1], before[:1])


def test_compact_and_expanded_scores():
    net, x, m, p = sample()
    model = RetainedProfiles(net.eval().requires_grad_(False))
    full = model(x, m, p).double()
    short = model(x, m, p, compact=True).double()
    assert full.shape == (20, 256, 2 * net.members.slots + 16)
    assert short.shape == (20, 256 * 18)
    gram = lambda t: t.flatten(1) @ t.flatten(1).T
    torch.testing.assert_close(gram(full), gram(short), atol=1e-5, rtol=1e-6)

    def readout(data):
        return frozen_scores(data[:16].numpy(), data[16:].numpy(), np.arange(16) % 2,
                             np.arange(16) // 8, 16, train_groups=np.arange(16),
                             query_groups=np.arange(16, 20))

    np.testing.assert_allclose(readout(full), readout(short.reshape(20, 256, 18)), atol=1e-6)
