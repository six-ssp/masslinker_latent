import pytest
import torch

from masslinker_latent.fm.members.differences import (
    common_masks, difference_error, paired_step, pair_indices,
)
from masslinker_latent.fm.members.geometry import geometry_step
from masslinker_latent.fm.members.profiles import ProfilePretraining
from masslinker_latent.fm.flow.observations import ObservationHead


def test_disjoint_groups_partitions_and_assay():
    rows = torch.arange(11)
    bank = dict(train=rows < 10, source=rows.clone(), assay=rows // 5,
                excl=torch.tensor([1, 1, 1, 2, 3, 5, 5, 5, 5, 6, 8]))
    with pytest.raises(ValueError, match="partition"):
        pair_indices(bank, rows, True, 0)
    with pytest.raises(ValueError):
        pair_indices(bank, rows * 0, True, 0)
    for seed in range(12):
        ij = pair_indices(bank, rows[:10], True, seed)
        assert len(ij) == 3
        assert len(ij.unique()) == 6
        assert (bank["assay"][ij[:, 0]] == bank["assay"][ij[:, 1]]).all()
        assert (bank["excl"][ij[:, 0]] != bank["excl"][ij[:, 1]]).all()
        assert torch.equal(ij, pair_indices(bank, rows[:10], True, seed))


def test_mask_counts_and_absent_values():
    support = torch.arange(20)[None, :] < torch.tensor([20, 8, 9, 10, 20, 20])[:, None]
    ix = torch.arange(6).view(3, 2)
    pairs, common, keep = common_masks(support, ix, 13)
    assert torch.equal(pairs, ix[1:])
    assert torch.equal(common, support[pairs].all(1))
    assert keep.sum(1).tolist() == [8, 14]
    assert not (keep & ~common).any()
    empty = common_masks(support, ix[:0], 13)
    assert all(len(t) == 0 for t in empty)
    with pytest.raises(ValueError):
        common_masks(support, ix * 0, 13)


def test_error_normalization_nonoverlap_and_offset():
    x = torch.tensor([3., 1., 8., 4.])[:, None, None].repeat(1, 3, 2)
    y = torch.zeros_like(x)
    keep = torch.tensor([[True, False, False], [True, True, True]]).repeat_interleave(2, 0)
    x[~keep] = float("nan")
    assert difference_error(x, y, keep) == 5
    assert difference_error(x + 100., y, keep) == 5
    keep[0, 1] = True
    with pytest.raises(ValueError):
        difference_error(x, y, keep)


@pytest.mark.parametrize("mode", ["point", "delta", "visible"])
def test_gradient_and_hidden_values_never_enter_paired_encoder(mode):
    torch.manual_seed(25)
    g = torch.eye(256, dtype=torch.bool)
    net = ProfilePretraining([f"hsa{i:05d}" for i in range(256)], g, 16, 1)
    head = ObservationHead(g, 16)
    m = torch.rand(8, 256) > .1
    bank = dict(values=torch.randn(8, 256, 5), x=torch.rand(8, 256, 9),
                z=torch.rand(8, 256, 9), y=torch.ones(8, 6), measured=m,
                keep=m & (torch.rand(8, 256) > .25), train=torch.arange(8) < 6,
                assay=torch.zeros(8, dtype=torch.long), source=torch.arange(8), excl=torch.arange(8))
    u = torch.arange(6)
    args = (bank, u, u, torch.arange(256), 111)
    core = geometry_step(net, *args)[0]
    capture = []
    with net.encoder.register_forward_pre_hook(lambda _, data: capture.append(data)):
        value, tab = paired_step(net, head, *args, mode=mode)
    assert len(capture) == 1
    x, k, _ = capture[0]
    assert not x[~k].any() and torch.equal(k[::2], k[1::2])
    assert tab["eligible"] == 6 and tab["windows"] > 0
    secondary = {"point": "recovery", "delta": "difference", "visible": "retention"}[mode]
    torch.testing.assert_close(value, core + .05 * (tab["recovery"] + tab[secondary]))
    grad, = torch.autograd.grad(value - core, [net.encoder.project.weight])
    assert torch.isfinite(grad).all() and grad.norm() > 0
    bank["values"][~m] = float("nan")
    torch.testing.assert_close(paired_step(net, head, *args, mode=mode)[0], value)
    bank["excl"].zero_()
    val, empty = paired_step(net, head, *args, mode=mode)
    assert empty["eligible"] == 0 and val == empty["core"]
    net.eval()
    with pytest.raises(ValueError, match="partition"):
        paired_step(net, head, *args, mode=mode)
