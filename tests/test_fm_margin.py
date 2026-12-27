import pytest
import torch

from masslinker_latent.fm.members.direction import direction_loss, direction_step
from masslinker_latent.fm.members.margin import margin_loss, margin_step
from masslinker_latent.fm.members.profiles import ProfileFM


def quads_with_cosines():
    # Unit norm differences with exactly representable target scores.
    x = torch.zeros(4, 4, 256, 2, dtype=torch.double)
    x[:, 0, 0, 0] = 1
    x[:, 2, 0] = torch.tensor([[.8, .6], [-.8, .6], [0., 1.], [1., 0.]],
                              dtype=x.dtype)
    return x.requires_grad_()


def test_full_denominator_saturation_and_gradients():
    x = quads_with_cosines()
    old, _ = direction_loss(x)
    new, info = margin_loss(x, .5)
    assert new.item() == pytest.approx((1.3 + .5) / 4)
    assert info["active"] == .5
    assert info["negative_mass"] == .2
    assert info["cosine"] == pytest.approx(1 - old.item())
    a = torch.autograd.grad(old, x)[0]
    b = torch.autograd.grad(new, x)[0]
    torch.testing.assert_close(a[1:3], b[1:3])
    assert a[0].norm() > 0 and not b[[0, 3]].any()
    at, _ = margin_loss(x, .8)
    assert not torch.autograd.grad(at, x)[0][0].any()
    flat, info = margin_loss(x[[0, 3]], .1)
    assert flat == info["active"] == 0 and not torch.autograd.grad(flat, x)[0].any()
    reverse, _ = margin_loss(x[:, [1, 0, 3, 2]], .5)
    torch.testing.assert_close(new, reverse)


def test_degenerate_and_invalid_data():
    x = torch.zeros(1, 4, 256, 16, requires_grad=True)
    loss, info = margin_loss(x, .25)
    assert loss == .25 and info["active"] == 1
    assert not torch.autograd.grad(loss, x)[0].any()
    for m in [True, -1, 0, 1.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            margin_loss(x, m)
    for v in [x[:0], x[:, :3], x[:, :, :32], x.long(), x * torch.nan]:
        with pytest.raises(ValueError):
            margin_loss(v, .1)


def test_margin_forward_uses_one_training_pass_and_no_extra_inputs():
    torch.manual_seed(97)
    encoder = ProfileFM([f"hsa{i:05d}" for i in range(256)],
                        torch.eye(256, dtype=torch.bool), 16, 1)
    keys = torch.tensor([0, 1, 0, 1])
    q = torch.arange(4).reshape(1, 4)
    observed = torch.zeros(4, 256, dtype=torch.bool)
    observed[:2, :32] = True
    observed[2:, 32:64] = True
    observed[0, 90] = True
    bank = dict(train=torch.ones(4, dtype=torch.bool), source=keys, excl=keys,
                assay=torch.tensor([1, 1, 0, 0]), measured=observed,
                values=torch.randn(4, 256, 5))
    origin, old = direction_step(encoder, bank, q)
    bank["values"][~observed] = torch.nan
    bank["values"][0, 90] = torch.nan
    seen = []
    with encoder.register_forward_hook(lambda *args: seen.append(True)):
        result, info = margin_step(encoder, bank, q, 1.)
    assert seen == [True]
    torch.testing.assert_close(result, origin)
    for k in old:
        torch.testing.assert_close(info[k], old[k])
    param = encoder.project.weight
    torch.testing.assert_close(torch.autograd.grad(result, param)[0],
                               torch.autograd.grad(origin, param)[0])
    bank["train"][0] = False
    with pytest.raises(ValueError):
        margin_step(encoder, bank, q, .02)
    assert not encoder._forward_hooks
