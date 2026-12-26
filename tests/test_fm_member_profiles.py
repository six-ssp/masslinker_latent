import pytest
import torch

from masslinker_latent.fm.members.objective import MemberPretraining, member_step
from masslinker_latent.fm.members.profiles import ProfileFM, ProfilePretraining, scale_profiles


HSA = [f"hsa{i:05d}" for i in range(256)]


def membership():
    graph = torch.eye(256, dtype=torch.bool)
    graph[1, 0] = graph[0, 2] = True
    return graph


def test_visible_only_scaling_with_floors():
    x = torch.tensor([[[1., .2, .1, .5, .998], [3., .3, .2, .5, 1.], [float("nan")] * 5]])
    mask = torch.tensor([[True, True, False]])
    y = scale_profiles(x, mask)
    torch.testing.assert_close(y[0, 0], torch.tensor([-1., -1., -1., 0., -.1]))
    torch.testing.assert_close(y[0, 0], -y[0, 1])
    assert not y[0, 2].any()
    assert not scale_profiles(x, torch.zeros_like(mask)).any()
    with pytest.raises(ValueError):
        scale_profiles(x, ~mask)
    with pytest.raises(ValueError):
        scale_profiles(x[..., :2], mask)


def test_identical_backbone_and_heads_except_project():
    graph = membership()
    torch.manual_seed(11)
    prior = MemberPretraining(HSA, graph, 16, 1)
    prior.encoder.state.weight.requires_grad_(False).zero_()
    torch.manual_seed(11)
    model = ProfilePretraining(HSA, graph, 16, 1)
    assert not model.encoder.state.weight.requires_grad
    for key, parameter in model.named_parameters():
        if key == "encoder.project.weight":
            assert parameter.shape == (16, 10)
        else:
            assert torch.equal(parameter, prior.get_parameter(key)), key


def test_global_removal_before_normalization_and_single_inference():
    torch.manual_seed(33)
    net = ProfileFM(HSA, membership(), 16, 1).eval()
    x = torch.rand(3, 256, 5, requires_grad=True)
    p = torch.tensor([0, 1, 1])
    m = torch.ones(3, 256, dtype=torch.bool)
    mask = torch.zeros_like(m)
    mask[:, 0] = True
    h, qc, obs = net.encode(x, m, p, mask)
    assert h.shape == (3, 256, 16) and qc.shape == (3, 4, 16)
    assert not obs[:, [0, 2]].any() and obs[:, 1].all()
    y = x.detach().clone()
    y[:, [0, 2]] = float("nan")
    torch.testing.assert_close(net(y, m, p, mask), h, atol=0, rtol=0)
    torch.testing.assert_close(net(y[:1], m[:1], p[:1], mask[:1]), h[:1], atol=3e-6, rtol=1e-5)
    h[..., 3].sum().backward()
    assert not x.grad[:, [0, 2]].any() and (x.grad.abs().sum((0, 1)) > 0).all()
    a, b = net.memory(y, torch.zeros_like(m), p)
    assert torch.isfinite(a).all() and not b.any()
    with pytest.raises(ValueError):
        net(x, m, p + 1)


def test_three_losses_use_training_rows_only():
    torch.manual_seed(28)
    net = ProfilePretraining(HSA, membership(), 16, 1)
    bank = dict(values=torch.rand(5, 256, 5), x=torch.rand(5, 256, 9), z=torch.rand(5, 256, 9),
                y=torch.ones(5, 6), measured=torch.ones(5, 256, dtype=torch.bool),
                keep=torch.rand(5, 256) > .25, train=torch.arange(5) < 4,
                assay=torch.zeros(5, dtype=torch.long), source=torch.arange(5), excl=torch.arange(5))
    u = torch.arange(4)
    loss, stats = member_step(net, bank, u, u, torch.arange(256), 11)
    assert all(stats[k] > 0 for k in ("invariance", "deviation", "physiology"))
    loss.backward()
    assert net.encoder.state.weight.grad is None
    assert net.encoder.project.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        member_step(net, bank, u, u + 1, torch.arange(256), 11)
