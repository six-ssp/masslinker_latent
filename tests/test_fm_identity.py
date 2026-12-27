import pytest
import torch

from masslinker_latent.fm.members.identity import IdentityFM


def inputs():
    support = torch.rand(4, 256) < .35
    support[0] = False
    support[1] = False
    support[1, 19] = True
    x = torch.rand(4, 256, 2).masked_fill(~support[..., None], 0.)
    x[1, 19] = 0.  # A genuine zero contrast still has valid neighbors.
    return x, support


def test_identity_and_first_step_gradient():
    torch.manual_seed(29)
    model = IdentityFM()
    assert model.gamma.shape == () and model.gamma.requires_grad and model.gamma.item() == 0.
    assert model.block.norm_first and model.block.self_attn.num_heads == 4
    assert model.block.dropout.p == 0
    x, support = inputs()
    y, delta = model(x, support, return_delta=True)
    assert torch.equal(y, x) and not delta.any()
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    y[2, support[2], 0].sum().backward()
    assert torch.isfinite(model.gamma.grad) and model.gamma.grad.abs() > 0
    for p in model.parameters():
        if p is not model.gamma:
            assert p.grad is not None and not p.grad.any()
    opt.step()
    opt.zero_grad(set_to_none=True)
    z, d = model(x, support, return_delta=True)
    assert model.gamma.item() != 0. and torch.equal(z, x + d)
    assert d.abs().max() <= model.gamma.abs() and d[support].abs().sum() > 0
    assert d[1, 19].abs().sum() > 0 and not d[~support].any()
    z.square().sum().backward()
    for p in (model.project.weight, model.position, model.block.self_attn.in_proj_weight,
              model.output.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_no_batch_dependency_and_no_leakage_from_padding():
    torch.manual_seed(31)
    model = IdentityFM().eval()
    x, support = inputs()
    support[:, 0] = False
    x[:, 0] = 0.
    with torch.no_grad():
        model.gamma.fill_(.45)
        y = model(x, support)
        assert not y[~support].any()
        for i in range(len(x)):
            one = model(x[i:i+1], support[i:i+1])
            torch.testing.assert_close(y[i:i+1], one, atol=1.e-6, rtol=1.e-5)
        model.position[0].fill_(10.)
        torch.testing.assert_close(model(x, support), y, atol=0., rtol=0.)
    x.requires_grad_()
    model(x, support)[2].sum().backward()
    assert not x.grad[[0, 1, 3]].any()
    assert not x.grad[~support].any()
    assert not model.position.grad[0].any()


def test_all_missing_has_no_effect_or_gradient():
    model = IdentityFM().double()
    with torch.no_grad():
        model.gamma.fill_(-.3)
    x = torch.zeros(2, 256, 2, dtype=torch.float64, requires_grad=True)
    support = torch.zeros(2, 256, dtype=torch.bool)
    y, delta = model(x, support, return_delta=True)
    assert torch.equal(y, x) and torch.equal(delta, x)
    y.sum().backward()
    assert not x.grad.any()
    assert all(p.grad is not None and not p.grad.any() for p in model.parameters())
    assert model(x[:0], support[:0]).shape == (0, 256, 2)


def test_mask_shape_type_and_finiteness_are_strict():
    model = IdentityFM()
    x, support = inputs()
    for bad, mask in [
        (x.long(), support), (x[..., :1], support), (x, support.float()),
        (x, support[:, :1]), (x[:, :-1], support[:, :-1]),
        (x.masked_fill(~support[..., None], 1.), support),
        (x.masked_fill(~support[..., None], torch.nan), support),
        (x.masked_fill(support[..., None], torch.inf), support),
    ]:
        with pytest.raises(ValueError):
            model(bad, mask)
