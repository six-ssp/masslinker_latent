import pytest
import torch

from masslinker_latent.fm.members.angle import angle_step, pathway_angle_loss
from masslinker_latent.fm.members.profiles import ProfileFM, scale_profiles


def test_signed_target_weighting_and_no_overlap():
    x = torch.zeros(2, 4, 256, 1)
    x[0, 0, :2, 0] = torch.tensor([1., 2.])
    x[0, 2, :2, 0] = torch.tensor([1., -3.])
    x[1, 0, 1], x[1, 2, 2] = 1., 2.
    p = x.clone()
    p[0, 2, 1] = 1.
    result, stats = pathway_angle_loss(x, p)
    assert result.item() == pytest.approx(4 * 6 / 7 / 2)
    assert stats["angle_mae"].item() == pytest.approx(2 * 6 / 7 / 2)
    assert stats["angle_zero"] == 1 and stats["angle_paths"] == 2
    assert stats["angle_collapsed"] == 0
    assert pathway_angle_loss(x, x)[0].item() == 0
    p.zero_().requires_grad_()
    result, stats = pathway_angle_loss(x, p)
    assert stats["angle_collapsed"] == 2 and result == .5
    result.backward()
    assert not p.grad.any()


def test_untouched_teacher_and_polarity_symmetry():
    torch.manual_seed(394)
    x, h = [torch.randn(2, 4, 256, n, dtype=torch.double, requires_grad=True)
            for n in (11, 7)]
    with torch.no_grad():
        x[:, :, 40:] = 0
    loss, _ = pathway_angle_loss(x, h)
    loss.backward()
    assert x.grad is None and h.grad.norm() > 0 and torch.isfinite(h.grad).all()
    assert not h.grad[:, :, 40:].any()
    torch.testing.assert_close(h.grad[:, 0], -h.grad[:, 1])
    for ix in ([0, 1, 3, 2], [1, 0, 3, 2], [2, 3, 0, 1]):
        torch.testing.assert_close(pathway_angle_loss(x[:, ix], h[:, ix])[0], loss)
    for bad in (h[:0], h[:, :2], h[:, :, :1], h[..., :0], h.long(), h * torch.inf):
        with pytest.raises(ValueError):
            pathway_angle_loss(x, bad)


def test_single_forward_final_layer_and_split_checks():
    torch.manual_seed(133)
    graph = torch.eye(256, dtype=torch.bool)
    graph[3:20, 0] = True
    graph[9:14, 1:7] = True
    encoder = ProfileFM([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    q = torch.arange(4).reshape(1, 4)
    pol = torch.tensor([1, 1, 0, 0])
    mask = torch.rand(4, 256) > .2
    common = (mask[::2] & mask[1::2]).repeat_interleave(2, 0)
    keys = torch.tensor([0, 1, 0, 1])
    x = torch.randn(4, 256, 5)
    x[~common] = torch.nan
    bank = dict(train=torch.ones(4, dtype=torch.bool), source=keys, excl=keys,
                assay=pol, measured=mask, values=x)
    packed, _ = encoder.members(scale_profiles(x, common), common)
    states = encoder(x, common, pol)
    expected, _ = pathway_angle_loss(packed[..., :2].flatten(2)[None], states[None])
    calls = []
    with encoder.register_forward_hook(lambda *args: calls.append(True)):
        loss, stats = angle_step(encoder, bank, q)
    assert calls == [True] and stats["quads"] == 1
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for v in (encoder.project.weight, encoder.router, encoder.experts, encoder.path,
              encoder.norm.weight, next(encoder.blocks[0].parameters())):
        assert v.grad.norm() > 0 and torch.isfinite(v.grad).all()
    bank["train"][0] = False
    with pytest.raises(ValueError):
        angle_step(encoder, bank, q)
    assert not encoder.project._forward_pre_hooks and not encoder._forward_hooks
