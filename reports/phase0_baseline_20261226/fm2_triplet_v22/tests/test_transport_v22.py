"""All spectra are synthetic. The training smoke test uses an in-memory directory."""
from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_triplet_v22.src import transport as tr


def _data(sizes=(4, 6)):
    groups, person, sign, study, pairs = [], [], [], [], []
    for site, n in enumerate(sizes):
        base = len(person)
        pairs.append(np.arange(base, base+2*n).reshape(2, n).T)
        for p in (1, 0):
            sign += [p]*n
            person.extend(range(base, base+n))
            study += [site]*n
            groups += [site*2+p]*n
    pool = SimpleNamespace(group=np.array(groups), study=np.array(study),
                           person=np.array(person), pol=np.array(sign),
                           n=len(person), retrieval=pairs)
    z = torch.eye(len(person), tr.DIM)[person]
    z += torch.tensor(groups).float()[:, None]*.25
    return pool, z


def test_centers_are_separate_and_frozen():
    pool, p = _data()
    x = tr._standardize(pool, p.requires_grad_())
    assert not x.requires_grad
    torch.testing.assert_close(x.norm(dim=1), torch.ones(len(p)))
    altered = p.detach().clone()
    altered[pool.pol == 0] += torch.randn_like(altered[pool.pol == 0])
    y = tr._standardize(pool, altered)
    assert torch.equal(x[pool.pol == 1], y[pool.pol == 1])
    assert not torch.equal(x, y)
    pool.group[0] = pool.group[-1]
    with pytest.raises(ValueError, match='mixed protocol'):
        tr._standardize(pool, p)


def test_no_cross_study_or_unpaired_matches():
    pool, _ = _data((1, 5))
    assert len(tr._blocks(pool, training=True)) == 1
    pool.person[-1] += 1
    with pytest.raises(ValueError, match='registry'):
        tr._blocks(pool, training=True)
    pool, _ = _data()
    pool.study[0] += 1
    with pytest.raises(ValueError, match='registry'):
        tr._blocks(pool, training=False)


class Zero(torch.nn.Module):
    def forward(self, x, t, direction):
        return torch.zeros_like(x)


def test_exact_identity_flow_and_fixed_gallery_intervals():
    pool, p = _data()
    trace, info = tr._validate(Zero(), pool, tr._standardize(pool, p), p, intervals=True)
    assert len(trace) == 9 and trace[0]['t'] == 0 and trace[-1]['t'] == 1
    assert info['n'] == 10 and [item['n'] for item in info['sites']] == [4, 6]
    for group in [info, *info['sites']]:
        for direction in tr.DIRECTIONS:
            assert group['raw_mrr'][direction] == pytest.approx(1)
            assert group['final'][direction]['mrr_wrong'] <= .5
            for key in ('r2', 'mrr', 'centered_r2'):
                assert group['final'][direction][key] == pytest.approx(1)
                assert group['delta'][direction][key+'_ci'] == [0., 0.]
                assert group['vs_wrong'][direction][key+'_ci'][0] > 0
    json.dumps(info, allow_nan=False)


def test_translation_has_cost_before_recentering():
    y = torch.eye(4, 8)
    pred = (y+1)[None]
    result = tr._values(pred, y, [1, 2, 3, 0])
    assert result[0, :, 1].mean() < 0
    assert np.array_equal(result[0, :, 2], result[0, :, 6])
    # Four tied candidates have rank 2.5.
    assert torch.allclose(tr._rank(torch.ones(4, 4)), torch.full((4,), .4).double())


def test_subject_bootstrap_is_paired():
    ids = np.array([1, 2, 2, 3, 4, 5])
    w = tr._weights(ids, np.random.default_rng(tr.SEED))
    assert w.shape == (5001, len(ids))
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_array_equal(w[:, 1], w[:, 2])
    np.testing.assert_array_equal(w, tr._weights(ids, np.random.default_rng(tr.SEED)))


class Memory:
    def __init__(self, files, name=''):
        self.files, self.name = files, name

    def __truediv__(self, name):
        return Memory(self.files, name)

    def iterdir(self):
        return iter(self.files)

    def open(self, mode):
        assert mode == 'x' and self.name not in self.files
        f = StringIO()
        f.close = lambda: None
        self.files[self.name] = f
        return f

    def chmod(self, mode):
        assert mode == 0o400

    def read_bytes(self):
        value = self.files[self.name]
        return value if isinstance(value, bytes) else value.getvalue().encode()


def test_training_never_depends_on_validation_targets(monkeypatch):
    train, p = _data((4,))
    val, q = _data((5,))
    tiny = tr.Velocity
    monkeypatch.setattr(tr, 'Velocity', lambda: tiny(width=8))

    def save(state, path):
        path.files[path.name] = b''.join(v.cpu().numpy().tobytes() for v in state.values())

    monkeypatch.setattr(torch, 'save', save)
    files = {}
    with torch.inference_mode():
        summary = tr.run(train, val, p, q, Memory(files))
    assert summary['epochs'] == summary['steps'] == 40
    assert summary['train_pairs'] == 4
    assert len(files['epochs.jsonl'].getvalue().splitlines()) == 40
    assert len(files['steps.jsonl'].getvalue().splitlines()) == 40
    assert summary == json.loads(files['summary.json'].getvalue())
    with pytest.raises(FileExistsError):
        tr.run(train, val, p, q, Memory(files))
    q[val.pol == 0] = q[val.pol == 0].roll(1, 0)
    second = tr.run(train, val, p, q, Memory({}))
    assert summary['steps_sha'] == second['steps_sha']
    assert summary['weights_sha'] == second['weights_sha']
    assert summary['epochs_sha'] != second['epochs_sha']
