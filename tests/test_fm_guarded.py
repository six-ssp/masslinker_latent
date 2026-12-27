import pytest
import torch
from masslinker_latent.fm.flow.guarded import (
    GuardedFlow, coverage_of, guarded_loss, restore_spectrum,
)
from masslinker_latent.fm.members.profiles import ProfileFM


def model_inputs():
    torch.manual_seed(19027)
    graph = torch.eye(256, dtype=torch.bool)
    graph[0, :4] = True
    encoder = ProfileFM([f"hsa{i:05d}" for i in range(256)], graph, 16, 1).eval()
    flow = GuardedFlow(16, 12).eval()
    with torch.no_grad():
        flow.velocity[-1].bias.fill_(1.)
    x = torch.randn(4, 256, 5)
    m = torch.ones(4, 256, dtype=torch.bool)
    m[0, 2] = False
    pole = torch.tensor([0, 1, 0, 1])
    return encoder, flow, x, m, pole


def test_partial_coverage_polarity_and_single_spectrum():
    enc, flow, x, m, p = model_inputs()
    coverage = coverage_of(enc, m)
    assert coverage[0, 0] == .75 and coverage[0, 2] == 0
    assert coverage[1:].eq(1).all()
    base = enc(x, m, p)
    out = restore_spectrum(flow, enc, x, m, p)
    assert out.shape == (4, 256, 16) and not out.requires_grad
    assert torch.equal(out[1:], base[1:])
    torch.testing.assert_close(out, base + (1 - coverage[..., None]))
    torch.testing.assert_close(flow.restore(base, coverage, p, 1-p), base + 1.)
    x[~m] = torch.nan
    torch.testing.assert_close(restore_spectrum(flow, enc, x[:1], m[:1], p[:1]), out[:1])
    with pytest.raises(ValueError):
        restore_spectrum(flow, enc.train(), x, m, p)


@pytest.mark.parametrize("optimal", [False, True])
def test_guarded_loss_matches_analytic_constant_field(optimal):
    enc, flow, x, m, p = model_inputs()
    z = enc(x, m, p).detach()
    coverage = coverage_of(enc, m)
    cov = coverage.clone()
    cov[2:] = .5
    assay = torch.tensor([2, 3, 2, 3])
    loss, diag = guarded_loss(flow, z, z+3, z, cov, coverage, assay, p,
                              torch.zeros_like(z), torch.arange(4)/4, optimal=optimal)
    torch.testing.assert_close(diag["fit"], 4 * ((1 - cov)**2).mean())
    torch.testing.assert_close(diag["identity"], ((1 - coverage)**2).mean())
    loss.backward()
    assert flow.velocity[-1].bias.grad.norm() > 0
    assert all(v.grad is None for v in enc.parameters())


def test_ot_only_reorders_noise_within_stratum(monkeypatch):
    import masslinker_latent.fm.flow.guarded as g
    enc, flow, x, m, p = model_inputs()
    a = torch.tensor([0, 0, 0, 2])
    t = torch.tensor([0, 0, 1, 0])
    z = torch.zeros(4, 256, 16)
    delta = torch.arange(4.)[:, None, None].expand_as(z)
    noise = (1 - delta).clone()
    recorded = []
    def check(n, d, strata):
        ordered = original(n, d, strata)
        recorded.append(ordered)
        return ordered
    original = g.couple_noise
    monkeypatch.setattr(g, "couple_noise", check)
    cov = z[..., 0]
    guarded_loss(flow, z, delta, z, cov, cov, a, t, noise, torch.rand(4))
    assert torch.equal(recorded[0], noise[[1, 0, 2, 3]])
    guarded_loss(flow, z, delta, z, cov, cov, a, t, noise, torch.rand(4), optimal=False)
    assert len(recorded) == 1


def test_rejects_invalid_inputs():
    enc, flow, x, m, p = model_inputs()
    z = enc(x, m, p).detach()
    cov = coverage_of(enc, m)
    for bad in (cov + 2, cov[:, :-1], cov * torch.nan):
        with pytest.raises(ValueError):
            flow.restore(z, bad, p)
    with pytest.raises(ValueError):
        flow.restore(z, cov, p, steps=0)
    with pytest.raises(ValueError):
        flow.restore(z, cov, p + 2)
    with pytest.raises(ValueError):
        guarded_loss(flow, z, z.clone().requires_grad_(), z, cov, cov, p, p, z, torch.rand(4))
