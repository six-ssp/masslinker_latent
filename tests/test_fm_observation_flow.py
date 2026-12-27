import pytest
import torch

from masslinker_latent.fm.flow.observations import (
    ObservationHead, hidden_endpoints, observation_error, observation_loss, observation_step,
)
from masslinker_latent.fm.members.geometry import geometry_step
from masslinker_latent.fm.members.profiles import ProfilePretraining


def test_targets_visible_only_and_no_unknown_supervision():
    values = torch.randn(2, 13, 5)
    measured = torch.ones(2, 13, dtype=torch.bool)
    measured[:, 11:] = False
    keep = measured.clone()
    keep[:, 8:] = False
    keep[1, 7] = False
    values[:, 11:] = torch.nan
    y, ok = hidden_endpoints(values, measured, keep)
    assert ok.sum() == 3 and ok[0, 8:11].all() and not ok[1].any()
    assert torch.isfinite(y).all() and not y[~ok].any()
    ref = values[0, :8, :2].double()
    expected = (values[0, 8:11, :2] - ref.mean(0)) / ref.std(0, unbiased=False).clamp_min(
        torch.tensor([.025, .01], dtype=torch.float64))
    torch.testing.assert_close(y[ok], expected.clamp(-5, 5).float())
    values[0, 8] += 50
    altered, _ = hidden_endpoints(values, measured, keep)
    assert torch.equal(altered[:, 9:], y[:, 9:])
    keep[0, 11] = True
    with pytest.raises(ValueError):
        hidden_endpoints(values, measured, keep)


def test_empty_targets_and_equal_row_weight():
    ok = torch.tensor([[True, False], [True, True], [False, False]])
    x = torch.tensor([[3., 10.], [1., 1.], [999., 999.]])[:, :, None].repeat(1, 1, 2)
    assert observation_error(x, torch.zeros_like(x), ok) == 5
    assert observation_error(x, torch.zeros_like(x), ~torch.ones_like(ok)) == 0


@pytest.mark.parametrize("mode", ["regression", "iid", "ot"])
def test_only_hidden_measured_windows_impact_the_field(mode):
    torch.manual_seed(113)
    head = ObservationHead(torch.eye(256, dtype=torch.bool), 16)
    active = torch.rand(8, 256) < .23
    active[5] = False
    target = torch.randn(8, 256, 2)
    strata = torch.arange(8) // 4
    condition = head.condition(torch.randn(8, 256, 16), strata)
    value, ix = observation_loss(head, condition, target, active, strata, mode=mode, seed=4)
    assert ix[5] == 5 and torch.equal(strata[ix], strata)
    target[~active] = float("nan")
    repeat, _ = observation_loss(head, condition, target, active, strata, mode=mode, seed=4)
    torch.testing.assert_close(value, repeat)
    zero = torch.zeros_like(target)
    t = torch.zeros(8)
    ref = head(zero, t, condition)
    zero[:, 5] = -5
    torch.testing.assert_close(ref[:, 6:], head(zero, t, condition)[:, 6:])
    assert torch.isfinite(head.estimate(condition, mode=mode)).all()


def test_auxiliary_gradient_partition_and_matching():
    torch.manual_seed(25)
    g = torch.eye(256, dtype=torch.bool)
    g[12, 0] = True
    g[1, 14] = True
    net = ProfilePretraining([f"hsa{i:05d}" for i in range(256)], g, 16, 1)
    head = ObservationHead(g, 16)
    m = torch.rand(12, 256) > .1
    bank = dict(values=torch.randn(12, 256, 5), x=torch.rand(12, 256, 9),
                z=torch.rand(12, 256, 9), y=torch.ones(12, 6), measured=m,
                keep=m & (torch.rand(12, 256) > .25), train=torch.arange(12) < 6,
                assay=torch.zeros(12, dtype=torch.long), source=torch.arange(12), excl=torch.arange(12))
    u = torch.arange(6)
    args = (bank, u, u, torch.arange(256), 111)
    base = geometry_step(net, *args)[0]
    value, tab = observation_step(net, head, *args, mode="ot")
    torch.testing.assert_close(value, base + .10 * tab["auxiliary"])
    grad, = torch.autograd.grad(value - base, [net.encoder.project.weight])
    assert torch.isfinite(grad).all() and grad.norm() > 0
    assert tab["eligible"] == 12 and tab["windows"] > 0
    bank["values"][~m] = float("nan")
    torch.testing.assert_close(observation_step(net, head, *args, mode="ot")[0], value)
    net.eval()
    with pytest.raises(ValueError, match="partition"):
        observation_step(net, head, *args, mode="ot")
    assert not net._forward_hooks
    v = u + 6
    with torch.inference_mode():
        _, val = observation_step(net, head, bank, v, v, torch.arange(256), 111, mode="iid")
    assert val["paired_rows"] == 12 and val["moved"] == 0
    assert all(torch.isfinite(t) for t in val.values())
