"""Nested study selection and terminal EMA retention, in memory on CPU."""
from dataclasses import asdict
import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import (
    v2_scale as scale,
)


def _pool():
    rows = []
    for i in range(16):
        for j in range(i+5):
            for p in ('positive', 'negative'):
                rows.append(dict(study=i, omics='metabolomics', polarity=p, specimen_key=j))
            if i == 15:
                rows.append(dict(study=i, omics='lipidomics', polarity='positive', specimen_key=j))
    x = np.arange(4*len(rows), dtype=np.float32).reshape(-1, 4)
    return scale.Pool(x, rows)


def test_nested_complete_studies_and_replay():
    train = _pool()
    design = scale.nested(train)
    assert design == scale.nested(train)
    assert set(design[4]) < set(design[8]) < set(design[16])
    assert design[16] == list(range(16))
    for n, sites in design.items():
        assert len(sites) == n and 15 in sites
        assert (np.bincount(np.array(sites)//4) == n//4).all()
        data = scale.subset(train, sites)
        ix = np.flatnonzero(np.isin(train.study, sites))
        assert torch.equal(data.log, train.log[ix])
        assert np.array_equal(ix[data.mismatch], train.mismatch[ix])
        assert np.array_equal(data.group[data.mismatch], data.group)
        assert len(data.cross) == sum(i+5 for i in sites)
        assert len(data.assay) == 20
        for a, b in data.cross + data.assay:
            assert data.person[a] == data.person[b] and data.study[a] == data.study[b]
        plan, active = scale.ssl.prepare(data, 30)
        assert plan.shape[0] == 30
        assert active == [len(data.cross), len(data.assay)]
        if n == 16:
            assert torch.equal(plan, scale.ssl.prepare(train, 30)[0])


def test_exposure_ignores_amplitude():
    data = _pool()
    design = scale.nested(data)
    data.log.fill_(float('nan'))
    assert design == scale.nested(data)


def test_reject_missing_modalities_and_broken_links():
    data = _pool()
    with pytest.raises(ValueError, match='16 training'):
        scale.nested(scale.subset(data, [0, 1, 2]))
    data.assay = data.assay[:1]
    with pytest.raises(ValueError, match='viable'):
        scale.nested(data)
    data.cross.append((0, data.n-1))
    with pytest.raises(ValueError, match='nonlocal'):
        scale.subset(data, [0])
    with pytest.raises(ValueError, match='missing study'):
        scale.subset(data, [0, 20])


class _Node:
    def __init__(self, files, name=''):
        self.files, self.name = files, name

    def __truediv__(self, name):
        return _Node(self.files, (self.name+'/'+name).lstrip('/'))

    def mkdir(self, exist_ok):
        assert exist_ok

    def exists(self):
        return self.name in self.files

    def read_text(self):
        return json.dumps(self.files[self.name])

    def chmod(self, mode):
        assert mode == 0o400


def test_seals_final_instead_of_peak(monkeypatch):
    hist = [dict(epoch=i, score=-i) for i in range(3)]
    r = dict(config={'epochs': 2}, history_sha='history')
    ema = {'w': torch.tensor(3.)}
    files = {'resume.pt': dict(record=r, history=hist, ema=ema), 'epochs.json': hist}
    folder = _Node(files)
    monkeypatch.setattr(scale, 'check', Mock())
    monkeypatch.setattr(scale, 'sha', lambda p: 'final_digest')
    monkeypatch.setattr(scale, 'save', lambda path, state: files.update({path.name: state}))
    monkeypatch.setattr(torch, 'load', lambda p, **kwargs: files[p.name])
    assert scale._final(folder, r) == (hist[-1], 'final_digest')
    assert files['final.pt'] == ema
    files['final.pt'] = {'w': torch.tensor(7.)}
    with pytest.raises(ValueError, match='last EMA'):
        scale._final(folder, r)
    files['resume.pt']['history'] = hist[:-1]
    with pytest.raises(ValueError, match='last epoch'):
        scale._final(folder, r)


def test_three_distinct_retrains_with_sealed_design(monkeypatch):
    cfg = scale.Config('synthetic', gamma=.06, epochs=40)
    top = dict(scaling_design=asdict(cfg), results={cfg.name: 'sha0'})
    orig = dict(config=asdict(cfg), corpus=scale.RECEIPT, pins={})
    files = {'top.json': top, 'synthetic/result.json': orig}
    monkeypatch.setattr(scale.ssl, 'PRIVATE', _Node(files))
    monkeypatch.setattr(scale.ssl, 'BASE', _Node(files))
    monkeypatch.setattr(scale.ssl, 'pins', lambda: {})
    monkeypatch.setattr(scale.ssl, 'lock_json', lambda p, d: 'lock')
    monkeypatch.setattr(scale, 'check', Mock())
    monkeypatch.setattr(scale, 'sha', lambda p: 'digest')
    monkeypatch.setattr(scale, 'load', lambda: (_pool(), 'validation', 'graphs'))
    monkeypatch.setattr(scale.Pool, 'prepare', lambda self, device: None)
    monkeypatch.setattr(scale.dual, 'columns', lambda x: x)
    monkeypatch.setattr(scale, '_final', lambda folder, record: (
        dict(epoch=40, mrr_full=.1, r2_true=.2), 'sha1'))

    def train(root, design, pool, val, graphs):
        assert root.name == 'scale' and val == 'validation' and graphs == 'graphs'
        assert asdict(design) == dict(asdict(cfg), name=design.name)
        return dict(injections=pool.n, studies=len(set(pool.study)), initial={}, best={},
                    peak={}, best_sha='sha', unique_pairs=[1, 1], steps_per_epoch=3)

    run = Mock(side_effect=train)
    monkeypatch.setattr(scale.ssl, 'train_one', run)
    result = scale.scale()
    assert run.call_count == 3
    assert [r['name'] for r in result['rows']] == ['scale_04', 'scale_08', 'scale_16']
    assert all(r['steps'] == 120 for r in result['rows'])
    top['scaling_design']['gamma'] += .1
    with pytest.raises(ValueError, match='design drift'):
        scale.scale()
    assert run.call_count == 3
