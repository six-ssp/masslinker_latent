"""Check initialization, trainability and masking without clinical examples."""

import numpy as np
import torch

from masslinker_latent.fm.members.geometry import geometry_step
from masslinker_latent.fm.members.local_profiles import LocalProfilePretraining
from masslinker_latent.fm.members.profiles import ProfilePretraining


def fixture():
    hsa = [f"hsa{i:05d}" for i in range(256)]
    graph = torch.eye(256, dtype=torch.bool)
    graph[1, 0] = True
    mz = np.arange(256) + 100.
    bounds = np.stack((mz - .01, mz + .01), axis=1)
    torch.manual_seed(228)
    baseline = ProfilePretraining(hsa, graph, 16, 1)
    torch.manual_seed(228)
    local = LocalProfilePretraining(hsa, graph, bounds, 16, 1)
    x = torch.rand(8, 256, 5)
    m = torch.rand(8, 256) > .2
    m[:, 0] = True
    return baseline, local, x, m


def test_identical_start_and_trainable_projection():
    base, model, x, m = fixture()
    net = model.encoder
    for k, v in base.named_parameters():
        assert torch.equal(v, model.get_parameter(k))
    assert not net.contrast.weight.any()
    assert not net.state.weight.requires_grad
    u = torch.arange(8)
    bank = dict(values=x, measured=m, x=torch.rand(8, 256, 9), z=torch.rand(8, 256, 9),
                y=torch.ones(8, 6), train=torch.ones(8, dtype=torch.bool), source=u,
                assay=torch.zeros_like(u), excl=u, keep=m & (torch.rand_like(m.float()) > .25))
    args = bank, u, u, torch.arange(256), 231
    old, a = geometry_step(base, *args)
    loss, b = geometry_step(model, *args)
    assert torch.equal(old, loss)
    for k in a:
        assert torch.equal(a[k], b[k])
    loss.backward()
    grad = net.contrast.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_no_hidden_member_or_neighbor_and_single_spectrum_invariance():
    _, model, x, m = fixture()
    net = model.encoder.eval()
    pol = torch.arange(len(x)) % 2
    mask = torch.zeros_like(m)
    mask[:, 0] = True
    with torch.no_grad():
        start = net(x, m, pol, mask)
        net.contrast.weight.normal_(std=.2)
        reference = net(x, m, pol, mask)
        assert not torch.equal(reference, start)
        x[:, 0, :] = float("nan")
        x[~m] = float("nan")
        assert torch.equal(reference, net(x, m, pol, mask))
        torch.testing.assert_close(net(x[:1], m[:1], pol[:1], mask[:1]), reference[:1])
        assert torch.isfinite(net(x, m, pol, torch.ones_like(mask))).all()
