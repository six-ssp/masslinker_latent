"""Generated arrays only. No validation data or external artifacts are needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import (
    dual, unlabelled, v2_metrics, v2_model,
)
from reports.phase0_baseline_20261226.fm2_triplet_v22.src.metrics import (
    _coarse_scores, _targets, evaluate,
)


def test_v22_coarse_requires_complete_masks_and_respects_polarity():
    x = torch.zeros(2, 8192)
    x[:, [1296, 1300, 1499]] = torch.tensor([1., 3., 5.])
    bins = torch.tensor([1296, 1299, 1300])
    edges = torch.zeros(2, 256, 3)
    edges[:, :, 2] = 1
    edges[0, 0] = 1
    model = SimpleNamespace(edges=edges, bins=bins)
    hide = torch.zeros_like(x, dtype=torch.bool)
    hide[:, 1280:1312] = True
    hide[:, 1299] = False  # unmeasured but inside the band and negative pathway
    target, present, complete = _targets(model, x, torch.tensor([0, 1]), hide)
    assert not complete[:, 256+40].any()
    assert complete[:, 0].tolist() == [False, True]
    assert present[:, :, 0].all()
    cols = dual.columns(x)
    torch.testing.assert_close(target[0, 0, 0], cols[0, [1296, 1300], :2].mean(0))
    torch.testing.assert_close(target[1, 0, 0], cols[1, 1300, :2])
    torch.testing.assert_close(target[:, 1, 0], cols[:, 1300, :2])
    torch.testing.assert_close(target[:, 1, 256+40], cols[:, 1300, :2])
    assert not present[:, :, 256].any()
    hide[:, 1299] = True
    _, _, complete = _targets(model, x, torch.tensor([0, 1]), hide)
    assert complete[:, [0, 256+40]].all()


def test_v22_coarse_intercepts_and_high_subset_use_identical_predictions():
    groups = np.split(np.arange(12), 2)
    d = torch.tensor([-2., -1., -.5, .5, 1., 2.]).repeat(2)[:, None, None].expand(-1, 512, 2)
    offset = torch.arange(2).repeat_interleave(6)[:, None, None]*4.
    target = torch.stack((d+offset, -d+offset), 1)
    present = torch.ones(12, 2, 512, dtype=torch.bool)
    complete = torch.ones(12, 512, dtype=torch.bool)
    present[:, 1, 0] = False
    complete[:, 260] = False
    stats = _coarse_scores(groups, target, present, complete, d+offset, -d+offset)
    for key in ('r2_band', 'r2_path'):
        assert stats[key] == stats[key+'_high_mismatch'] == 1.
        assert stats[key+'_mismatch'] == stats[key+'_high'] == -3.
    assert stats['n_path_high'] == stats['n_band_high'] == stats['n_band'] == 12*255
    assert stats['n_path'] == 12*256
    present[:, 1] = False
    stats = _coarse_scores(groups, target, present, complete, d+offset, -d+offset)
    assert stats['r2_path_high'] is None and stats['r2_band_high_mismatch'] is None


@pytest.mark.parametrize('k', [2, 4])
def test_v22_fixed_fine_protocol_matches_legacy_and_uses_one_forward(k):
    class Model(v2_model.Model):
        calls = 0

        def forward(self, x, sign):
            self.calls += 1
            return super().forward(x, sign)

        def project(self, z):
            return z[:, :, :k].flatten(1)

        def coarse(self, z):
            return z[:, :, :2]

    records = [dict(study='synthetic', specimen_key=f'pair-{i//2}', omics='metabolomics',
                    polarity=['negative', 'positive'][i % 2]) for i in range(12)]
    rng = np.random.default_rng(88)
    pool = unlabelled.Pool(rng.uniform(.5, 3., (12, 8192)).astype(np.float32), records)
    pool.prepare('cpu')
    graphs = np.zeros((2, 256, 8192), bool)
    graphs[:, np.arange(256), np.arange(256)+1280] = True
    torch.manual_seed(143)
    model = Model(graphs, d=32, depth=1, fine=True)
    stats, proj = evaluate(model, pool, return_proj=True)
    assert model.calls == 1
    assert proj.shape == (12, 512*k)
    json.dumps(stats, allow_nan=False)
    old, old_proj = v2_metrics.evaluate(model, pool, return_proj=True)
    assert {key: stats[key] for key in old} == old
    torch.testing.assert_close(proj, old_proj)
    for kind in ('band', 'band_high', 'path', 'path_high'):
        assert stats['n_'+kind] > 0
        assert np.isfinite([stats['r2_'+kind], stats['r2_'+kind+'_mismatch']]).all()
