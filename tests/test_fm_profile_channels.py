import numpy as np
import pytest
import torch

from masslinker_latent.fm.evaluation import frozen_scores
from masslinker_latent.fm.evaluation.profile_channels import profile_channels
from masslinker_latent.fm.members import PathwayMembers
from masslinker_latent.fm.members.profiles import scale_profiles


def example():
    graph = torch.eye(256, dtype=torch.bool)
    graph[1:5, 0] = True
    graph[5, 10:13] = True
    members = PathwayMembers([f"hsa{i:05d}" for i in range(256)], graph)
    g = torch.Generator().manual_seed(145)
    x = torch.randn(20, 256, 5, dtype=torch.float64, generator=g)
    m = torch.rand(20, 256, generator=g) > .25
    m[:, 0] = True
    return members, x, m


@pytest.mark.parametrize("mode,key", [
    ("area", slice(1)), ("two", slice(2)), ("shape", slice(1, None)), ("five", slice(5))
])
def test_preserve_inner_products_and_frozen_readout(mode, key):
    members, x, m = example()
    compact = scale_profiles(x, m)[..., key].contiguous()
    full, flags = profile_channels(members, x, m, mode)
    assert members.slots == 4
    assert flags.shape == (20, 256, members.slots)
    assert full.shape == (20, 256, members.slots * compact.shape[-1])
    a, b = (t.flatten(1) for t in (full, compact))
    torch.testing.assert_close(a @ a.T, b @ b.T, rtol=1.e-12, atol=1.e-11)

    def predict(data):
        rows = data.numpy()
        return frozen_scores(rows[:16], rows[16:], np.arange(16) % 2,
                             np.arange(16) // 8, 16, train_groups=np.arange(16),
                             query_groups=np.arange(16, 20))

    np.testing.assert_allclose(predict(full), predict(compact), atol=1.e-12, rtol=1.e-12)


def test_global_mask_removes_aliases_before_scaling():
    members, x, m = example()
    hidden = torch.zeros_like(m)
    hidden[:, 0] = True
    a, kept = profile_channels(members, x, m, "area", hidden=hidden)
    x[:, 0] = float("nan")
    b, _ = profile_channels(members, x, m, "area", hidden=hidden)
    assert torch.equal(a, b)
    assert not kept[:, :5, 0].any()
    with pytest.raises(ValueError):
        profile_channels(members, x, m, "other")
