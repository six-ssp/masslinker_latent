"""Synthetic unit tests. No spectra or task labels."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from masslinker_latent.fm2.unlabelled import nce
from reports.phase0_baseline_20261226.fm2_triplet_v22.src.model import Encoder, _mine, contrast


def _graph():
    edges = np.zeros((2, 256, 8192), bool)
    edges[:, :, :3] = True
    return edges


@pytest.mark.parametrize('k', [2, 4])
def test_compressed_coordinates_follow_token_positions(k):
    model = Encoder(_graph(), k=k)
    z = torch.randn(2, 512, 128)
    head = model.project(z)
    assert head.shape == (2, 512*k)
    assert model.coarse(z).shape == (2, 512, 2)
    assert model.decode(z)[0].shape == (2, 8192, 2)
    torch.testing.assert_close(model.project(z.roll(2, 1)), head.roll(k*2, 1))
    assert not any(p.requires_grad for p in model.reconstruct.parameters())


def test_mim_only_complete_nonempty_pathways_and_bands():
    model = Encoder(_graph())
    x = torch.zeros(3, 8192, 3)
    x[:, 0] = torch.tensor([1., 2., 1.])
    x[:, 2] = torch.tensor([3., 6., 1.])
    x[:, 34] = torch.tensor([5., 7., 1.])
    sign = torch.zeros(3, dtype=torch.long)
    paths = torch.zeros(3, 256, dtype=torch.bool)
    paths[:2, 0] = True
    hide = torch.zeros(3, 8192, dtype=torch.bool)
    hide[0, :3], hide[1, :2], hide[2, 32:96] = True, True, True
    target, valid = model.targets(x, sign, hide, paths)
    assert valid.nonzero().tolist() == [[0, 0], [2, 257]]
    torch.testing.assert_close(target[0, 0], torch.tensor([2., 4.]))
    torch.testing.assert_close(target[2, 257], torch.tensor([5., 7.]))
    z = torch.randn(3, 512, 128, requires_grad=True)
    model.mim(z, x, sign, sign, hide, paths).backward()
    assert torch.equal(z.grad.abs().sum(2) > 0, valid)
    assert all(p.grad is None for p in model.reconstruct.parameters())


def test_top_three_union_semihard_not_duplicated_or_padded():
    d = torch.tensor([[.5, .4, .12, .13, .6, .72]]).expand(6, -1)
    allowed = ~torch.eye(6, dtype=torch.bool)
    assert _mine(d, allowed, .25)[0].tolist() == [False, True, True, True, True, False]
    allowed[0, 2] = False
    assert _mine(d, allowed, .25)[0].tolist() == [False, True, False, True, True, False]


@pytest.mark.parametrize('kind', ['hinge', 'soft', 'nce'])
def test_inactive_and_duplicate_subjects_do_not_create_negatives(kind):
    u, v = torch.randn(2, 8, 5, requires_grad=True).unbind()
    group = torch.tensor([0, 0, 0, 0, 1, 1, 2, 0])
    donor = torch.tensor([1, 2, 3, 4, 5, 5, 6, 7])
    valid = torch.arange(8) < 7
    loss, n = contrast(u, v, group, donor, kind=kind, valid=valid)
    assert n == 4
    ref, _ = contrast(v[:4], u[:4], group[:4], donor[:4], kind=kind)
    torch.testing.assert_close(loss, ref)
    if kind == 'nce':
        original, _ = nce(u[:4], v[:4], group[:4], donor[:4], temperature=.15)
        torch.testing.assert_close(loss, original)
    du, dv = torch.autograd.grad(loss, (u, v))
    for delta in (du, dv):
        assert torch.isfinite(delta).all() and not delta[4:].any()
    empty, n = contrast(u, v, group, donor, kind=kind, valid=~valid)
    assert n == 0 and empty == 0


@pytest.mark.parametrize('kind', ['hinge', 'soft'])
def test_pair_geometry_matches_squared_distance_formula(kind):
    u = torch.tensor([[2., 3.], [4., 3.]])
    # Centering makes positive pairs antipodal, while negatives coincide.
    loss, n = contrast(u, -u, torch.zeros(2), torch.arange(2), kind=kind)
    delta = torch.tensor(4.25)
    expected = F.softplus(delta, beta=6.) if kind == 'soft' else delta
    assert n == 2
    torch.testing.assert_close(loss, expected)
