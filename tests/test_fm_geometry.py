"""Numerical checks on synthetic independent and related specimens."""
import pytest
import torch
from torch.nn.functional import normalize

from masslinker_latent.fm.members.geometry import geometry_loss, geometry_step
from masslinker_latent.fm.members.profiles import ProfilePretraining
from masslinker_latent.fm.members.objective import member_step


def test_group_reference_and_gradients():
    torch.manual_seed(341)
    x = torch.randn(12, 10, requires_grad=True)
    z = torch.randn(12, 256, 3, requires_grad=True)
    groups = torch.arange(12) // 6
    related = torch.arange(12)
    related[1] = 0
    value = geometry_loss(x, z, groups, related)
    expected = []
    for group in (0, 1):
        loc = groups == group
        ids = related[loc]
        good = (ids[:, None] != ids[None, :]).triu(1)
        vec = []
        for arr in (x, z):
            rows = arr[loc].flatten(1)
            scaled = normalize(rows - rows.mean(0))
            vec.append((scaled @ scaled.T)[good])
        expected.extend([1 - torch.corrcoef(torch.stack(vec))[0, 1]] * int(good.sum()))
    torch.testing.assert_close(value, torch.stack(expected).mean())
    value.backward()
    assert x.grad is None and z.grad.abs().sum() > 0
    assert torch.isfinite(z.grad).all()


def test_permutation_scale_and_constant_reference():
    torch.manual_seed(18)
    z = torch.randn(10, 256, 2)
    g = torch.zeros(10, dtype=torch.long)
    ids = torch.arange(10)
    x = z.flatten(1)
    assert geometry_loss(x, z * 2 + 3, g, ids) < 1e-5
    assert geometry_loss(x, z.roll(1, 0), g, ids) > .1
    assert geometry_loss(x, z, g, ids % 3) == 0
    assert geometry_loss(x[:1].expand_as(x), z, g, ids) == 0
    b = torch.zeros_like(z, requires_grad=True)
    geometry_loss(x, b, g, ids).backward()
    assert torch.isfinite(b.grad).all()
    with pytest.raises(ValueError):
        geometry_loss(x, z[:, :200], g, ids)


def test_geometry_is_an_auxiliary_term_only():
    torch.manual_seed(94)
    graph = torch.eye(256, dtype=torch.bool)
    graph[4, 0] = True
    model = ProfilePretraining([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    m = torch.rand(8, 256) > .25
    bank = dict(values=torch.randn(8, 256, 5), x=torch.rand(8, 256, 9),
                z=torch.rand(8, 256, 9), y=torch.ones(8, 6), measured=m,
                keep=m & (torch.rand(8, 256) > .25), train=torch.arange(8) < 7,
                assay=torch.zeros(8, dtype=torch.long), source=torch.arange(8), excl=torch.arange(8))
    u = torch.arange(7)
    args = model, bank, u, u, torch.arange(256), 9
    base, ref = member_step(*args)
    total, metrics = geometry_step(*args)
    assert metrics["geometry"] > 0
    torch.testing.assert_close(total, base + .15 * metrics["geometry"])
    for key in ("invariance", "deviation", "physiology", "zero"):
        torch.testing.assert_close(metrics[key], ref[key])
    total.backward()
    assert model.encoder.project.weight.grad.abs().sum() > 0
    assert not model._forward_hooks
    bank["values"][~m] = float("nan")
    torch.testing.assert_close(geometry_step(*args)[0], total)
    with pytest.raises(ValueError):
        geometry_step(model, bank, u, u + 1, torch.arange(256), 9)
    assert not model._forward_hooks
