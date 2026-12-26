import pytest
import torch

from masslinker_latent.fm.members.encoder import MemberFM, within_spectrum
from masslinker_latent.fm.members.objective import MemberPretraining, member_step

HSA = [f"hsa{i:05d}" for i in range(256)]


def schema():
    graph = torch.eye(256, dtype=torch.bool)
    graph[1, 0] = True
    graph[0, 2] = True
    return graph


def test_scaling_and_nulls():
    x = torch.tensor([[[2., 3.], [8., 3.], [float("nan"), 8.]]])
    keep = torch.tensor([[True, True, False]])
    assert torch.equal(within_spectrum(x, keep), torch.tensor([[[-1., 0.], [1., 0.], [0., 0.]]]))
    assert not within_spectrum(x, ~torch.ones_like(keep)).any()
    with pytest.raises(ValueError):
        within_spectrum(x, torch.ones_like(keep))


def test_hidden_shared_values_and_independent_forward():
    torch.manual_seed(5)
    model = MemberFM(HSA, schema(), 16, 1).eval()
    x = torch.randn(3, 256, 2, requires_grad=True)
    keep = torch.ones(3, 256, dtype=torch.bool)
    pole = torch.tensor([0, 1, 0])
    mask = torch.zeros_like(keep)
    mask[:, 0] = True
    h, _, obs = model.encode(x, keep, pole, mask)
    assert h.shape == (3, 256, 16)
    assert not obs[:, [0, 2]].any() and obs[:, 1].all()
    y = x.detach().clone()
    y[:, [0, 2]] = float("nan")
    torch.testing.assert_close(h, model(y, keep, pole, mask), rtol=0, atol=0)
    torch.testing.assert_close(h[:1], model(y[:1], keep[:1], pole[:1], mask[:1]), atol=2e-6, rtol=1e-5)
    h[..., 3].sum().backward()
    assert not x.grad[:, [0, 2]].any() and x.grad[:, 1].abs().sum() > 0
    h, observed = model.memory(x, torch.zeros_like(keep), pole)
    assert torch.isfinite(h).all() and not observed.any()
    with pytest.raises(ValueError):
        MemberFM(HSA, schema().T, 16, 1).load_state_dict(model.state_dict())


def test_only_supported_training_pairs():
    torch.manual_seed(4)
    model = MemberPretraining(HSA, schema(), 16, 1)
    x = torch.rand(6, 256, 9)
    z = torch.rand_like(x)
    bank = dict(x=x, values=torch.randn(6, 256, 2), measured=torch.ones(6, 256, dtype=torch.bool),
                keep=torch.rand(6, 256) > 0.4, source=torch.arange(6), excl=torch.arange(6),
                assay=torch.zeros(6, dtype=torch.long), train=torch.tensor([True] * 5 + [False]),
                y=torch.ones(6, 6), z=z)
    u = torch.arange(5)
    def step(v):
        return member_step(model, bank, u, v, torch.arange(256), 70)
    loss, metrics = step(u)
    loss.backward()
    assert torch.isfinite(loss) and metrics["masked_targets"] > 0
    for param in [model.encoder.project.weight, model.encoder.router, model.deviation.weight]:
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    bank["x"][..., :8] = float("nan")
    assert step(u)[0].item() == loss.item()
    for v in (u.roll(1), u + 1):
        with pytest.raises(ValueError):
            step(v)
    bank["keep"][0, 1] = True
    bank["measured"][0, 1] = False
    with pytest.raises(ValueError):
        step(u)
