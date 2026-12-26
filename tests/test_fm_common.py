"""Synthetic controls for matching curve values on pairwise intersections."""
import pytest
import torch
from torch.nn.functional import normalize

from masslinker_latent.fm.members.common import common_reference, common_loss, common_step
from masslinker_latent.fm.members.profiles import ProfilePretraining
from masslinker_latent.fm.members.objective import member_step


def test_intersections():
    torch.manual_seed(22)
    x = torch.randn(13, 70, 5, dtype=torch.double)
    x[:, :, 0] *= .002
    x[:, :, 1] = .25
    mask = torch.rand(13, 70) > .35
    mask[-1] = False
    x[~mask] = float("nan")
    x[0, mask[0] & mask[1]] *= 0
    ref, counts = common_reference(x, mask)
    floor = x.new_tensor([.025, .01, .01, .01, .01])
    for i in range(len(x)):
        for j in range(i + 1):
            common = mask[i] & mask[j]
            assert counts[i, j] == common.sum()
            if not counts[i, j]:
                assert ref[i, j] == 0
                continue
            y = x[[i, j]][:, common]
            centered = y - y.mean(1, keepdim=True)
            scaled = centered / torch.maximum(y.std(1, correction=0, keepdim=True), floor)
            torch.testing.assert_close(ref[i, j], scaled.prod(0).mean().float())
    x[1, mask[1] & ~mask[2]] = 100
    torch.testing.assert_close(common_reference(x, mask)[0][1, 2], ref[1, 2])
    with pytest.raises(ValueError):
        common_reference(x, torch.ones_like(mask))


def test_pair_eligibility_and_weighting():
    torch.manual_seed(2026)
    x = torch.randn(16, 35, 5, requires_grad=True)
    mask = torch.rand(16, 35) > .48
    mask[0] = False
    mask[0, :7] = True
    states = torch.randn(16, 256, 2, requires_grad=True)
    strata = torch.arange(16) // 8
    groups = torch.arange(16)
    groups[1] = groups[2]
    ref, count = common_reference(x, mask)
    loss = common_loss(x, mask, states, strata, groups)
    expected = []
    for k in range(2):
        loc = strata == k
        ids = groups[loc]
        pairs = (ids[:, None] != ids[None, :]) & (count[loc][:, loc] >= 8)
        y = states[loc].flatten(1)
        z = normalize(y - y[pairs.any(1)].mean(0))
        a = ref[loc][:, loc][pairs]
        b = (z @ z.T)[pairs]
        expected.extend([1 - torch.corrcoef(torch.stack([a, b]))[0, 1]] * len(a))
    torch.testing.assert_close(loss, torch.stack(expected).mean())
    loss.backward()
    assert x.grad is None and states.grad[0].abs().sum() == 0
    assert torch.isfinite(states.grad).all() and states.grad.abs().sum() > 0
    assert common_loss(x, mask, states, strata, groups % 3) == 0
    assert common_loss(x * 0, mask, states, strata, groups) == 0
    mask.zero_()
    empty = common_loss(x, mask, states, strata, groups)
    assert empty == 0
    empty.backward()
    assert torch.isfinite(states.grad).all()


def test_common_is_an_auxiliary_term_only():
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
    total, metrics = common_step(*args)
    assert metrics["geometry"] > 0
    torch.testing.assert_close(total, base + .15 * metrics["geometry"])
    for key in ("invariance", "deviation", "physiology", "zero"):
        torch.testing.assert_close(metrics[key], ref[key])
    total.backward()
    assert model.encoder.project.weight.grad.abs().sum() > 0
    assert not model._forward_hooks
    bank["values"][~m] = float("nan")
    torch.testing.assert_close(common_step(*args)[0], total)
    with pytest.raises(ValueError):
        common_step(model, bank, u, u + 1, torch.arange(256), 9)
    assert not model._forward_hooks
