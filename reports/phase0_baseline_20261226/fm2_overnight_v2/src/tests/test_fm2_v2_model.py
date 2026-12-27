"""CPU-only synthetic checks of the compact encoder and masked objectives."""
import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import dual, v2_model


def graph():
    # Binary pairs of identical pathways with one shared and one private peak.
    edges = np.zeros((2, 256, 8192), bool)
    edges[:, :, 0] = True
    edges[:, np.arange(256), 1 + np.arange(256) // 2] = True
    return edges


def test_mild_masks_are_exclusive_complete_and_reproducible():
    m = v2_model.Model(graph(), depth=1, d=32)
    sign = torch.arange(32) % 2
    def masks():
        return m.masks(sign, torch.Generator().manual_seed(123))
    hide, paths = masks()
    assert all(torch.equal(a, b) for a, b in zip((hide, paths), masks()))
    assert torch.equal(paths[:, ::2], paths[:, 1::2])
    p = paths.any(1)
    assert p.any() and (~p).any()
    assert hide[p, 0].all() and not hide[p, 129:].any()
    assert torch.equal(hide[p, 1:129], paths[p, ::2])
    bands = hide[~p].view(-1, 128, 64)
    assert torch.equal(bands.all(-1), bands.any(-1))
    assert (bands.all(-1).sum(1) == 19).all()


def test_centered_loss_only_uses_paired_masked_rows_in_same_group():
    group = torch.tensor([0, 0, 0, 1, 1])
    same = (group[:, None] == group).float()
    x = torch.tensor([2., 4., 1.e5, 6., 6.]).reshape(5, 1, 1)
    valid = torch.tensor([1, 1, 0, 1, 1]).bool().view(-1, 1)
    def main_term(v):
        total = v2_model.centered_loss(v, torch.zeros_like(v), valid, same)
        return total - .05 * v.flatten()[valid.flatten()].square().sum() / 5
    assert main_term(x).item() == pytest.approx(.4)
    assert main_term(x + (2 * group - 1).view(-1, 1, 1)).item() == pytest.approx(.4)
    valid[1] = False
    assert main_term(x).item() == pytest.approx(0., abs=1.e-6)
    valid.fill_(False)
    assert main_term(x).item() == 0.


def test_smooth_augmentation_keeps_strong_high_mass_and_cannot_wrap():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        x = torch.zeros(192, 2048)
        x[:, 0], x[:, 1780] = 1., 8.
        result = v2_model.sym_augment(x)
    assert not result[:, -1].any()
    strong = result[:, 1779:1782].amax(1)
    assert (strong > 6).all()
    assert (strong < 8).any() and (strong > 8).any()
    assert (result[:, 1779] > 0).any() and (result[:, 1781] > 0).any()


@pytest.mark.parametrize('fine,fix', [(False, False), (False, True), (True, True)])
def test_compact_forward_decoders_and_gradients(fine, fix):
    m = v2_model.Model(graph(), d=32, depth=1, fine=fine, fix_mim=fix)
    assert (m.gamma == .1).all()
    sign = torch.arange(4) % 2
    raw = torch.rand(4, 8192)
    x = dual.columns(raw)
    dev = x[:, :, :2] - x[:, :, :2].mean(0)
    hide, paths = m.masks(sign, torch.Generator().manual_seed(9))
    masked = raw.masked_fill(hide, 0)
    z = m(masked, sign)
    assert z.shape == (4, 512 if fine else 384, 32)
    assert m.project(z).shape == (4, 256)
    pred, pp = m.decode(z)
    assert pred.shape == (4, 8192, 2) and pp.shape == (4, 256, 2)
    value = m.loss(z, x, dev, sign, sign, hide, paths)
    if not fix:
        ref = m.errors(z, dev, raw > 0, sign, hide, paths)
        torch.testing.assert_close(value, ref[:, 0].mean())
    (value + m.project(z).square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(masked, sign), m(masked, sign))
