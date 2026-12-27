import pytest
import torch

from masslinker_latent.fm.members.metric import metric_step, pathway_distance_loss
from masslinker_latent.fm.members.profiles import ProfileFM, scale_profiles


def test_distribution_handles_empty_paths_and_degenerate_sides():
    a, p = torch.zeros(6, 256, 2), torch.zeros(6, 256, 3)
    a[0, 0, 0] = 3
    a[0, 1, 1] = 4
    p[0, 1, 2] = 1
    p[2, 0, 1] = 1
    a[4, 0, 0] = 1
    a.requires_grad_()
    p.requires_grad_()
    loss, errors, count = pathway_distance_loss(a, p)
    torch.testing.assert_close(errors, torch.tensor([.2, 1., 1.]))
    torch.testing.assert_close(loss, errors.mean())
    assert count == 2
    loss.backward()
    assert a.grad is None and not p.grad.any() and torch.isfinite(p.grad).all()


def test_distribution_invariance_and_gradients():
    torch.manual_seed(711)
    a = torch.randn(8, 256, 4, dtype=torch.float64, requires_grad=True)
    p = torch.randn(8, 256, 3, dtype=torch.float64, requires_grad=True)
    loss, before, n = pathway_distance_loss(a, p)
    assert n == 0 and 0 < loss < 1
    # A sign flip, scaling and coordinate permutation preserve row lengths up to scale.
    _, after, _ = pathway_distance_loss(a, -4 * p.flip(-1))
    torch.testing.assert_close(before, after)
    z, _, _ = pathway_distance_loss(a, 2 * a)
    torch.testing.assert_close(z, z.new_zeros(()))
    loss.backward()
    assert a.grad is None and p.grad.norm() > 0
    assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(p.grad[::2], -p.grad[1::2])
    for x in (p[1:], p[:0], p[:, :255], p.long(), p * torch.nan):
        with pytest.raises(ValueError):
            pathway_distance_loss(a, x)


def test_common_support_degree_weights_gains_and_training_only():
    torch.manual_seed(61)
    graph = torch.eye(256, dtype=torch.bool)
    graph[1:15, 0] = True
    graph[17, 5:10] = True
    encoder = ProfileFM([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    q = torch.arange(4).view(1, 4)
    measured = torch.zeros(4, 256, dtype=torch.bool)
    measured[:2, :50] = True
    measured[2:, 32:80] = True
    measured[0, 100] = True
    keys = torch.tensor([0, 1, 0, 1])
    x = torch.randn(4, 256, 5)
    bank = dict(train=torch.ones(4, dtype=torch.bool), source=keys, excl=keys,
                assay=torch.tensor([1, 1, 0, 0]), measured=measured, values=x)
    common = (measured[::2] & measured[1::2]).repeat_interleave(2, dim=0)
    x[~common] = float("nan")
    packed, _ = encoder.members(scale_profiles(x, common), common)
    pred = encoder.project(packed.flatten(2)) * (1 + encoder.router.softmax(-1) @ encoder.experts)
    ref = packed[..., :2].flatten(2)
    r = (ref[::2] - ref[1::2]).norm(dim=-1)
    s = (pred[::2] - pred[1::2]).norm(dim=-1)
    expected = 1 - torch.nn.functional.cosine_similarity(r, s)
    value, metrics = metric_step(encoder, bank, q)
    torch.testing.assert_close(value, expected.mean())
    torch.testing.assert_close(metrics["positive_error"], expected[0])
    torch.testing.assert_close(metrics["negative_error"], expected[1])
    value.backward()
    for name, param in encoder.named_parameters():
        if name in {"project.weight", "router", "experts"}:
            assert param.grad.norm() > 0 and torch.isfinite(param.grad).all()
        else:
            assert param.grad is None
    bank["train"][1] = False
    with pytest.raises(ValueError):
        metric_step(encoder, bank, q)
    assert not encoder.project._forward_hooks
