"""CPU-only protocol checks with generated tensors and in-memory receipts."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import (
    v2_plan as plan, v2_pretrain as train, v2_stage0 as stage0,
)


def _stats(**values):
    m = dict(epoch=2, mrr_full=.15, mrr_full_12058=.21, mrr_full_2319=.1,
             r2_true=.1, r2_mismatch=.05, r2_high=.03, r2_by_study=[.03]*4)
    m.update(values)
    return m


def _run(cfg, **values):
    return dict(config=asdict(cfg), best=_stats(**values), peak=_stats(**values))


@pytest.mark.parametrize('changes,passes', [
    ({}, True),  # gap exactly .05
    ({'mrr_full': .1163}, False),
    ({'mrr_full_2319': .085}, True),
    ({'mrr_full_2319': .084999}, False),
    ({'r2_true': .05, 'r2_mismatch': -.1}, False),
    ({'r2_mismatch': .050001}, False),
    ({'r2_by_study': [.1]*3}, False),
    ({'r2_by_study': [.1, .1, .1, 0.]}, False),
    ({'r2_high': 0.}, False),
])
def test_v2_protocol_hard_gates(changes, passes):
    assert plan.eligible(_stats(**changes)) is passes


def test_v2_score_and_untrained_exclusion():
    m = _stats(r2_mismatch=-.5)
    expected = .15-.1163 + .5*(.1-.0899) + .5*.1 + .25*.03
    assert plan.score(m) == pytest.approx(expected)
    assert plan.score(_stats(r2_mismatch=0.)) == pytest.approx(expected)
    assert plan.score(_stats()) == pytest.approx(expected-.025)
    with pytest.raises(ValueError, match='untrained'):
        plan.priority(_stats(epoch=0))
    assert plan.priority(_stats(epoch=2)) > plan.priority(_stats(epoch=3))
    # Neither an inflated cached score nor nominal MRR can override the gates.
    failed = _stats(mrr_full=.8, r2_high=0., score=999.)
    collapsed = _stats(mrr_full=.9, mrr_full_2319=.07)
    assert plan.priority(m) > plan.priority(failed) > plan.priority(collapsed)


def test_v2_shortlist_prefers_families_and_only_one_control():
    a = plan.first()
    first, second = _run(a[0], mrr_full=.35), _run(a[1], mrr_full=.31)
    fine = _run(a[8], mrr_full=.19)
    weak = _run(a[3], mrr_full=.08)
    other = _run(plan.refine([a[3], a[6]])[0], mrr_full=.09)
    weak['peak'] = _stats(epoch=9, mrr_full=.07, r2_true=.23)
    result = plan.shortlist([other, second, weak, fine, first])
    assert result == [(first, 'best', 'qualified'), (fine, 'best', 'qualified'),
                      (weak, 'peak', 'mim_control_only')]
    # Once the pure family qualifies, a failed control cannot displace it.
    other['best'] = _stats()
    assert plan.shortlist([other, weak, first, second, fine])[-1] == (other, 'best', 'qualified')
    assert len(plan.shortlist([first, second, fine])) == 3
    assert plan.shortlist([_run(a[9], r2_true=.01)]) == []
    assert plan.shortlist([_run(a[3], r2_true=.01)]) == []


def test_v2_locked_waves_preserve_disabled_objectives():
    a = plan.first()
    assert len(a) == 10 and all(c.epochs == 30 and c.ema == .995 for c in a)
    assert [(c.fix_mim, c.symmetric) for c in a[:3]] == [(False, False), (False, True), (True, False)]
    assert (a[6].pair, a[6].aug, a[6].mim) == (.15, .05, 1.)
    assert (a[7].d, a[7].depth, a[7].drop_path) == (192, 6, .12)
    assert a[8].fine and not a[8].flow and a[9].flow > 0
    with pytest.raises(ValueError, match='two parents'):
        plan.refine([a[0]])
    for parents in ([a[3], a[4]], [a[5], a[9]]):
        b = plan.refine(parents)
        assert len(set(c.name for c in a+b)) == 16
        assert [c.epochs for c in b] == [40, 60, 60]*2
        for i, child in enumerate(b):
            parent = parents[i//3]
            assert child.family() == parent.family()
            for key in ('mim', 'aug', 'pair', 'flow'):
                assert bool(getattr(child, key)) == bool(getattr(parent, key))


def _paired_data():
    # Exactly one complete 96-injection minibatch. The last positive pair of
    # the first site has its own protocol, so it cannot enter the pair loss.
    group = np.repeat([0, 1], 48)*2 + np.arange(96) % 2
    group[46] = 7
    pairs = [(i, i+1) for i in range(0, 96, 2)]
    return SimpleNamespace(n=96, study=np.repeat([0, 1], 48), person=np.arange(96)//2,
                           cross=pairs[:24], assay=pairs[24:], group=group, log=torch.zeros(96, 1))


def test_v2_sampler_reproducibility_and_missing_coverage(monkeypatch):
    pool = _paired_data()
    rows, support = train.prepare(pool, 3)
    assert support == [23, 24]
    assert tuple(rows.shape) == (3, 1, 48, 3)
    assert torch.equal(rows, train.prepare(pool, 3)[0])
    assert torch.equal(rows[..., :2].reshape(3, -1).sort(1).values, torch.arange(96).expand(3, -1))
    bad = rows.numpy().copy()
    monkeypatch.setattr(train, 'schedules', lambda *a, **k: bad)
    bad[..., 2] = 0
    with pytest.raises(ValueError, match='pair queue'):
        train.prepare(pool, 3)
    bad[..., 0] = bad[..., 1]
    with pytest.raises(ValueError, match='coverage'):
        train.prepare(pool, 3)


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([.9, .8, 1.1, .7]))
        self.calls = []

    def masks(self, sign):
        self.calls.append('mask')
        return (torch.arange(4)[None, :] == 0).expand(len(sign), -1), None

    def forward(self, x, sign):
        assert len(x) == len(sign)
        self.views = x
        return x*self.scale

    def project(self, z):
        self.calls.append('project')
        return z

    def loss(self, z, targets, dev, sign, group, hide, paths):
        self.calls.append('mim')
        assert torch.equal(z[hide], torch.zeros_like(z[hide]))
        return (z-targets).square().mean()


@pytest.mark.parametrize('index', range(10))
def test_v2_objective_only_requests_enabled_views(index, monkeypatch):
    cfg = plan.first()[index]
    x = torch.rand((16, 4), generator=torch.Generator().manual_seed(88)) + .2
    group = torch.tensor([0, 0, 0, 0, 0, 3, 0, 0, 1, 1, 1, 2, 2, 4, 1, 1])
    pool = SimpleNamespace(log=x, targets=x, dev=x, sign=group % 2, strata=group,
                           donor=torch.arange(8).repeat(2))
    task = torch.tensor([1, 1, 1, 2, 2, 1, 0, 0])
    batch = torch.stack((torch.arange(8), torch.arange(8)+8, task), 1)
    enc = _Encoder()
    net = {'encoder': enc}
    if cfg.flow:
        def flow(u, v, kind, valid):
            assert torch.equal(kind, task)
            assert valid.tolist() == [True]*5 + [False]*3
            enc.calls.append('flow')
            return (v[valid]-u[valid]).square().mean()
        net['flow'] = SimpleNamespace(loss=flow)
    old, sym = Mock(return_value=x+.1), Mock(return_value=x-.1)
    monkeypatch.setattr(train.dual, 'augment', old)
    monkeypatch.setattr(train, 'sym_augment', sym)
    loss, stats = train.objective(net, pool, batch, cfg)
    assert old.call_count == int(bool(cfg.aug) and not cfg.symmetric)
    assert sym.call_count == int(bool(cfg.aug) and cfg.symmetric)
    assert enc.calls.count('project') == int(bool(cfg.aug or cfg.pair)) + int(bool(cfg.aug))
    assert enc.calls.count('mask') == enc.calls.count('mim') == int(bool(cfg.mim))
    assert enc.calls.count('flow') == int(bool(cfg.flow))
    assert len(enc.views) == len(x)*(bool(cfg.aug or cfg.pair)+bool(cfg.aug)+bool(cfg.mim))
    weights = torch.tensor([cfg.mim, cfg.pair, cfg.aug, cfg.flow])
    assert torch.equal(stats[1:5][weights == 0], torch.zeros_like(stats[1:5][weights == 0]))
    assert stats[5:].tolist() == ([3., 2.] if cfg.pair else [0., 0.])
    torch.testing.assert_close(stats[0], weights @ stats[1:5])
    assert not stats.requires_grad
    loss.backward()
    assert torch.isfinite(enc.scale.grad).all() and enc.scale.grad.norm() > 0


def test_v2_stage0_fail_closed_before_device_access(monkeypatch):
    invalid = SimpleNamespace(retrieval=[range(215), range(94)], prepare=Mock())
    monkeypatch.setattr(stage0.dual, 'dictionary', lambda path: (None, None))
    monkeypatch.setattr(stage0, 'dataset', lambda path: (None, invalid))
    with pytest.raises(ValueError, match='unexpected pairs'):
        stage0.load()
    invalid.prepare.assert_not_called()


def test_v2_receipt_rejects_replacement_and_digest_drift(monkeypatch):
    # Paths are inert mocks. No private or historic file is read or written.
    path = Mock(spec=Path)
    path.name = 'synthetic'
    path.exists.return_value = True
    path.read_text.return_value = '{"seed": 1}'
    monkeypatch.setattr(stage0, 'sha', lambda p: 'approved')
    monkeypatch.setattr(train, 'sha', lambda p: 'approved')
    assert train.lock_json(path, dict(seed=1)) == 'approved'
    with pytest.raises(ValueError, match='locked protocol'):
        train.lock_json(path, dict(seed=2))
    with pytest.raises(FileExistsError):
        stage0.write(path, dict(seed=2), seal=True)
    with pytest.raises(ValueError, match='changed synthetic'):
        stage0.check(path, 'changed')
    path.with_suffix.assert_not_called()
