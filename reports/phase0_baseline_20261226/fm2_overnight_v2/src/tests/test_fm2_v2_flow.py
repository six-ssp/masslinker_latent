"""CPU-only synthetic checks for the projected latent transport."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.v2_flow import Flow, _wrong, evaluate


class Translation(Flow):
    """Deterministic vector field with exactly solvable ODE."""

    def forward(self, z, t, kind):
        return torch.ones_like(z) * kind[:, None]


def paired(n=6):
    x = torch.eye(n, 256)
    pool = SimpleNamespace(
        group=np.repeat([0, 1], n), person=np.tile(np.arange(n), 2),
        study=np.zeros(2*n), retrieval=[np.arange(2*n).reshape(2, n).T],
        assay=[], n=2*n,
    )
    return pool, torch.cat((x, x+1))


def test_velocity_loss_and_ineligible_pairs():
    u = torch.randn(4, 256, requires_grad=True)
    v = (u.detach()+torch.tensor([2., -3., 50., 200.])[:, None]).requires_grad_()
    kind = torch.tensor([1, 2, 0, 2])
    valid = torch.tensor([True, True, True, False])
    assert Translation().loss(u, v, kind, valid).item() == pytest.approx((1+25)/2)
    model = Flow(d=16)
    loss = model.loss(u, v, kind, valid)
    loss.backward()
    for x in (u, v):
        assert torch.isfinite(x.grad).all()
        assert x.grad[:2].abs().sum() > 0
        assert x.grad[2:].abs().sum() == 0
    assert model.kind.weight.grad[1:].abs().sum() > 0
    assert model.loss(u, v, kind, torch.zeros_like(valid)).item() == 0


def test_forward_reverse_and_centering():
    pool, p = paired()
    result = evaluate(Translation(), pool, p)
    json.dumps(result, allow_nan=False)
    assert result['metab_to_lipid'] is result['lipid_to_metab'] is None
    for direction in ('pos_to_neg', 'neg_to_pos'):
        assert result[direction]['n'] == 6
        traj = result[direction]['trajectory']
        assert len(traj) == 9 and traj[0]['t'] == 0 and traj[-1]['t'] == 1
        assert traj[0]['r2'] < 0 and traj[0]['centered_r2'] == 1
        assert traj[-1]['r2'] == traj[-1]['mrr'] == 1
        assert traj[-1]['r2_wrong'] < 0 and traj[-1]['mrr_wrong'] <= .5


def test_source_only_and_cross_assay_condition():
    pool, p = paired()
    pool.assay = list(map(tuple, pool.retrieval.pop()))
    p[6:] += 1.
    model = Translation()
    result = evaluate(model, pool, p)
    assert result['pos_to_neg'] is None
    assert result['metab_to_lipid']['trajectory'][-1]['r2'] == 1
    assert result['lipid_to_metab']['trajectory'][-1]['r2'] == 1
    p[6:] += 4.
    second = evaluate(model, pool, p)
    assert second['metab_to_lipid']['trajectory'][-1]['r2'] < 0


def test_study_weighting_and_midrank_ties():
    pool, p = paired()
    pool.retrieval = np.split(pool.retrieval[0], [2])
    pool.study[2:6] = pool.study[8:] = 1
    pool.group[2:6] = 2
    pool.group[8:] = 3
    p[2:6] = 0
    p[2:6, 32:36] = torch.eye(4)  # orthogonal to target, four tied candidates
    out = evaluate(Translation(), pool, p)['pos_to_neg']
    assert [g['n'] for g in out['groups']] == [2, 4]
    assert out['trajectory'][0]['mrr'] == pytest.approx((2+4/2.5)/6)


def test_donor_control_and_registry_guards():
    ids = np.repeat(np.arange(4), 2)
    ix = _wrong(ids)
    assert np.array_equal(ix, _wrong(ids))
    assert sorted(ix) == list(range(len(ids)))
    assert (ids[ix] != ids).all()
    with pytest.raises(ValueError, match='donor control'):
        _wrong(np.zeros(3))
    pool, p = paired()
    pool.person[0] += 2
    with pytest.raises(ValueError, match='unpaired'):
        evaluate(Translation(), pool, p)
    pool.study[0] += 1
    with pytest.raises(ValueError, match='cross-study'):
        evaluate(Translation(), pool, p)
