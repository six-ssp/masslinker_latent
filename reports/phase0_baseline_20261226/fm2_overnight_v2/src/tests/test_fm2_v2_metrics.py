"""Synthetic spectra only. No corpus, downstream reader, or device reservation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from masslinker_latent.fm2.dual import Dual
from masslinker_latent.fm2.pretrain import validation
from masslinker_latent.fm2.unlabelled import Pool, ranks
from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.v2_metrics import _centered_checks, _interval, _rr, embed, evaluate


def _toy():
    data = np.random.default_rng(6).uniform(.2, 5., size=(12, 8192)).astype(np.float32)
    metadata = [dict(study='site', polarity=['positive', 'negative'][i % 2],
                     omics='metabolomics', specimen_key=f'synthetic-{i//2}') for i in range(12)]
    pool = Pool(data, metadata)
    pool.prepare('cpu')
    graphs = np.zeros((2, 256, 8192), bool)
    graphs[:, :, 128:133] = True
    return pool, graphs


def test_v2_legacy_masks_projection_and_reconstruction_match():
    pool, graphs = _toy()
    torch.manual_seed(4)
    old = Dual(graphs, d=16, depth=1, heads=2)
    expected, _, _ = validation(old, pool, 0, 'cpu', lambda *a, **kw: None)
    actual, proj = evaluate(old, pool, return_proj=True)
    assert actual['r2_legacy'] == pytest.approx(expected['r2'], abs=1.e-6)
    assert actual['r2_legacy_mismatch'] == pytest.approx(expected['shuffled'], abs=1.e-6)
    assert actual['mrr_head'] == pytest.approx(expected['mrr'])
    assert len(actual['r2_by_study']) == 1
    assert 0 < actual['effective_rank'] <= pool.n
    json.dumps(actual, allow_nan=False)
    z, head = embed(old, pool)
    assert z.shape == (pool.n, 384, 16)
    torch.testing.assert_close(proj, head)

    class Decoder(Dual):
        def masks(self, sign, generator=None):
            raise AssertionError('Training masks used to validate')

        def decode(self, z):
            return self.reconstruct(z[:, 256:]).reshape(-1, 8192, 2), self.path_reconstruct(z[:, :256])

    new = Decoder(graphs, d=16, depth=1, heads=2)
    new.load_state_dict(old.state_dict())
    replay = evaluate(new, pool)
    assert replay == {k: v for k, v in actual.items() if not k.startswith('r2_legacy')}


def test_v2_group_intercepts_lipid_split_and_sparse_controls():
    study = np.repeat([0, 1], 6)
    vals = torch.tensor([-2., -1., -.5, .5, 1., 2.]).repeat(2)
    y = vals[:, None, None].expand(-1, 1301, 2)
    intercept = torch.tensor(study*3+1)[:, None, None]
    pool = SimpleNamespace(dev=y, study=study, person=np.arange(len(study)), groups=np.split(np.arange(12), 2))
    mask = torch.ones(y.shape[:2], dtype=torch.bool)
    p = _centered_checks(pool, y+intercept, -y+intercept, mask)
    assert p['r2_raw'] < 0
    assert p['r2_true'] == p['r2_low'] == p['r2_high'] == p['r2_support5'] == 1.
    assert p['r2_mismatch'] == -3.
    assert p['r2_gap_ci'] == [4., 4.]
    assert p['r2_by_study'] == [1., 1.]
    mask[1:, 1300] = False
    pred = y+intercept
    pred[1:, 1300] = 9000.
    p = _centered_checks(pool, pred, -y+intercept, mask)
    assert p['singleton_cells'] == 1
    assert p['r2_high'] == p['r2_high_mismatch'] == 0.
    assert p['r2_support5'] == 1.
    assert p['support5_fraction'] == pytest.approx(15600/15601)


def test_v2_bidirectional_ties_and_paired_bootstrap_units():
    values = np.array([[1., 0.], [1., 0.], [0., 1.]]*2)
    pairs = np.arange(6).reshape(2, -1).T
    rr = _rr(torch.tensor(values[:3]), torch.tensor(values[3:]))
    np.testing.assert_allclose(rr.numpy(), ranks(pairs, values))
    # Two visits of each person cancel exactly only when the whole person stays together.
    study = np.repeat([0, 1], 4)
    people = np.tile([0, 0, 1, 1], 2)
    diff = np.tile([1., -1., 2., -2.], 2)
    assert _interval(diff, np.ones(8), study, people) == [0., 0.]
