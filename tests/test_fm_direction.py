import numpy as np
import pytest
import torch

from masslinker_latent.fm.evaluation.pair_match import match_differences
from masslinker_latent.fm.members.direction import (
    direction_batches, direction_loss, direction_step,
)
from masslinker_latent.fm.members.profiles import ProfileFM


def test_direction_reference_and_gradients():
    gen = torch.Generator().manual_seed(18)
    x = torch.randn(6, 4, 256, 3, generator=gen, dtype=torch.double)
    x[0, 0] = x[0, 1]
    x.requires_grad_(True)
    loss, stats = direction_loss(x)
    cosine, accuracy = match_differences(*x.detach().numpy().transpose(1, 0, 2, 3))
    np.testing.assert_allclose(loss.item(), 1 - cosine.mean())
    np.testing.assert_allclose(stats["accuracy"].item(), accuracy.mean())
    assert stats["degenerate"] == stats["ties"] == 1
    loss.backward()
    assert torch.isfinite(x.grad).all() and not x.grad[0].any()
    assert (x.grad[1:].flatten(2).norm(dim=2) > 0).all()
    torch.testing.assert_close(x.grad[:, ::2], -x.grad[:, 1::2])
    torch.testing.assert_close(direction_loss(x[:, [1, 0, 3, 2]])[0], loss)
    torch.testing.assert_close(direction_loss(x[:, [0, 1, 3, 2]])[0], 2 - loss)
    torch.testing.assert_close(direction_loss(x + x[:, ::2].repeat_interleave(2, 1))[0], loss)
    for bad in [x[:, :3], x[:, :, :32], x[:0], x * torch.nan]:
        with pytest.raises(ValueError):
            direction_loss(bad)


def bank_example():
    n = 18
    source = torch.arange(n) // 2
    source[12:16] = torch.tensor([2, 6, 7, 8])
    excl = source.clone()
    excl[13:16] = 5
    measured = torch.zeros(n, 256, dtype=torch.bool)
    measured[::2, :20] = True
    measured[1::2, 24:44] = True
    return dict(train=torch.arange(n) < 16, assay=1 - torch.arange(n) % 2,
                source=source, excl=excl, measured=measured,
                values=torch.randn(n, 256, 5, generator=torch.Generator().manual_seed(3)))


def test_training_only_schedule_removes_ambiguous_and_repeat_sources():
    bank = bank_example()
    q = torch.cat(direction_batches(bank, 1, 2))
    src = bank["source"][q]
    assert torch.equal(src[:, :2], src[:, 2:])
    assert src.unique().numel() == 4 and (src < 5).all()
    assert torch.equal(bank["assay"][q], torch.tensor([[1, 1, 0, 0]] * 2))
    strict = torch.cat(direction_batches(bank, 1, 2, strict=True))
    assert bank["source"][strict].unique().tolist() == [0, 1, 3, 4]
    for key in ("assay", "excl", "source"):
        bank[key][16:] = -1
    bank["measured"][16:] = False
    torch.testing.assert_close(torch.cat(direction_batches(bank, 1, 2)), q)
    with pytest.raises(ValueError):
        direction_batches(bank, 1, 3)
    bank["assay"][0] = 5
    with pytest.raises(ValueError):
        direction_batches(bank, 1, 1)


def test_disjoint_support_and_hidden_value_isolation():
    torch.manual_seed(33)
    graph = torch.eye(256, dtype=torch.bool)
    net = ProfileFM([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    bank = bank_example()
    q = torch.tensor([[0, 2, 1, 3], [4, 6, 5, 7]])
    bank["measured"][0, 100] = True
    loss, stats = direction_step(net, bank, q)
    assert stats["quads"] == stats["no_cross"] == 2
    assert stats["positive_windows"] == stats["negative_windows"] == 40
    bank["values"][~bank["measured"]] = torch.nan
    bank["values"][0, 100] = torch.nan
    bank["values"][16:] = torch.nan
    actual, _ = direction_step(net, bank, q)
    torch.testing.assert_close(actual, loss)
    expected = torch.autograd.grad(loss, net.project.weight)[0]
    assert expected.norm() > 0
    torch.testing.assert_close(torch.autograd.grad(actual, net.project.weight)[0], expected)
    for bad in [q[:, [0, 1, 3, 2]], q.flip(1), q[:1] + 14, q[[0, 0]], -q]:
        with pytest.raises(ValueError):
            direction_step(net, bank, bad)
    bank["measured"][1, 31:44] = False
    with pytest.raises(ValueError):
        direction_step(net, bank, q)
    net.eval()
    with pytest.raises(ValueError):
        direction_step(net, bank, q)
