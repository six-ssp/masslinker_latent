"""Synthetic M6b checks, independent of all private spectra and GPU weights."""
from io import BytesIO

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.m6b_kv_align_v1.src import aprobe as a


def test_dual_probe_is_alpha_one_with_source_only_scaling():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(8, 4, 3))
    x[:, 1, 1] = 3.
    y = np.arange(len(x)) % 2
    q = rng.normal(size=(5, 4, 3))
    arms = dict(real=q, zero=q*0., swap=q[::-1], epoch0=q*1.e6)
    z = a.probe(x, y, arms)
    fit = x.reshape(len(x), -1)
    scale = fit.std(0)
    scale[scale == 0] = 1.
    train = (fit - fit.mean(0)) / scale
    coefficient = np.linalg.solve(train.T @ train + np.eye(train.shape[1]),
                                  train.T @ (2.*y - 1.))
    expected = (q.reshape(len(q), -1) - fit.mean(0)) / scale @ coefficient
    np.testing.assert_allclose(z['real'], expected, atol=1.e-12)
    np.testing.assert_array_equal(z['swap'], z['real'][::-1])
    assert np.ptp(z['zero']) == 0
    np.testing.assert_array_equal(a.probe(x, y, {**arms, 'epoch0': q})['real'], z['real'])
    with pytest.raises(ValueError, match='features'):
        a.probe(x, y, {**arms, 'real': q[:3]})
    with pytest.raises(ValueError, match='source labels'):
        a.probe(x, np.ones(len(x)), arms)


def test_no_missing_auxiliary_or_cross_site_donors():
    site = np.repeat(np.arange(9), 4)
    all_swaps = np.arange(len(site)) ^ 1
    train = np.flatnonzero((site < 5) & (site != 1))[::-1]
    test = np.array([6, 4, 7, 5])
    donors = all_swaps[test]
    a.audit_split(train, test, donors, site, all_swaps, 1)
    for wrong in (train[1:], np.r_[train, test[0]], np.r_[train, 28], np.r_[train, train[-1]]):
        with pytest.raises(ValueError):
            a.audit_split(wrong, test, donors, site, all_swaps, 1)
    with pytest.raises(ValueError, match='donor'):
        a.audit_split(train, test, test, site, all_swaps, 1)
    with pytest.raises(ValueError, match='coverage'):
        a.audit_split(train, test, donors, site, all_swaps, 8)


def test_alignment_and_zero_geometry_are_enforced_at_all_layers():
    rng = np.random.default_rng(23)
    train = np.array([5, 0, 1, 2])
    test = np.array([4, 3])
    donor = test[::-1]
    y = np.array([1, 0, 1, 0])
    source = {key: rng.normal(size=(6, 2, 3)) for key in ('real', 'epoch0')}
    h = rng.normal(size=(6, 4096))
    gpu = dict(train=train, test=test, swap=donor, train_h=h[train],
               real_h=h[test], zero_h=h[test]*0. + 1, swap_h=h[donor], epoch0_h=-h[test],
               real_logit=y[:2], swap_logit=y[:2][::-1],
               zero_logit=np.ones(2), epoch0_logit=y[2:])
    slots = {key: rng.normal(size=(6, 8, 128)).astype('f') for key in ('real', 'epoch0')}
    project = a.TinyProjector(.019).requires_grad_(False).eval()
    args = train, test, donor, y, source, slots
    layers, checks = a.layer_scores(*args, gpu, project)
    real = a.project_rows(project, slots['real'], test)
    expected = a.probe(a.project_rows(project, slots['real'], train), y, dict(
        real=real, zero=np.zeros_like(real), swap=real[::-1],
        epoch0=a.project_rows(project, slots['epoch0'], test)))
    for arm in a.ARMS:
        np.testing.assert_array_equal(layers['projected'][arm], expected[arm])
    assert set(layers) == set(a.STAGES)
    assert all(err == 0 for err in checks.values())
    for z in layers.values():
        np.testing.assert_array_equal(z['swap'], z['real'][::-1])
        assert np.ptp(z['zero']) == 0
    with pytest.raises(ValueError, match='alignment'):
        a.layer_scores(*args, {**gpu, 'train': train[::-1]}, project)
    for field in ('zero_h', 'zero_logit'):
        gpu[field][0] += .01
        with pytest.raises(ValueError, match='zero drift'):
            a.layer_scores(*args, gpu, project)
        gpu[field][0] = 1.


def test_projection_replays_only_the_locked_final_checkpoint_and_pads_batches():
    bank = np.random.default_rng(27).normal(size=(17, 8, 128)).astype('f')
    original = a.TinyProjector(.023)
    stream = BytesIO()
    torch.save(dict(prefix=original.state_dict(), lock='fold-3', step=15), stream)
    for lock, n in [('fold-2', 17), ('fold-3', 25)]:
        stream.seek(0)
        with pytest.raises(ValueError, match='checkpoint'):
            a.restore_projector(stream, lock, n)
    stream.seek(0)
    frozen = a.restore_projector(stream, 'fold-3', 17)
    rows = np.arange(len(bank))[::-1]
    out = a.project_rows(frozen, bank, rows)
    assert out.shape == (17, 8, 4096)
    np.testing.assert_allclose(np.sqrt(np.mean(out**2, axis=-1)), .023, rtol=1.e-6)
    with torch.no_grad():
        ref = original(torch.from_numpy(bank[rows[:16]]), torch.zeros(16, dtype=torch.bool))
    np.testing.assert_array_equal(out[:16], ref.numpy())
    np.testing.assert_array_equal(out[16:], a.project_rows(frozen, bank, rows[-1:]))
    with pytest.raises(ValueError, match='frozen'):
        a.project_rows(original, bank, rows)


def perfect(site, direction=1, controls_match=False):
    y = np.arange(16) % 2
    score = (2.*y - 1.) * direction
    layers = dict.fromkeys(a.STAGES, dict(real=score, zero=score*0.,
                                          swap=score if controls_match else -score,
                                          epoch0=score if controls_match else score*0.))
    return a.draws(y, site, layers, score, n=80)


def test_paired_auc_half_ties_and_gate():
    out = a.summarize(perfect(0), 16)
    assert out['a2']['zero']['auc'] == [.5]*3
    assert out['a2']['real-swap']['auc'] == [1.]*3
    assert out['a2-ridge'] == [0.]*3
    assert out['controls']['passed']
    assert out['retention']['slots'] == 1.
    assert {'projected-slots', 'hidden-projected', 'hidden-slots'} <= set(out['delta'])
    same = a.summarize(perfect(0, controls_match=True), 16)
    assert not same['controls']['passed']
    assert not same['controls']['epoch0']
    assert same['a2']['real-swap']['auc'] == [0.]*3
    invalid = a.summarize(perfect(0, direction=-1), 16)
    assert invalid['retention']['hidden'] is None


def test_aggregation_never_pools_logits_or_external_cohorts():
    estimates = {k: perfect(s, -1 if s in (0, 7, 8) else 1) for k, s in a.SITES.items()}
    sizes = dict.fromkeys(a.SITES, 16)
    sizes['lung1'] = 64
    values = a.panels(estimates, sizes)
    assert values['lung']['a2']['real']['auc'][0] == pytest.approx(1/3)
    assert values['lung_macro']['a2']['real']['auc'][0] == pytest.approx(2/3)
    assert values['dev']['n'] == 128
    assert values['dev']['a2']['real']['auc'][0] == .5
    assert values['dev']['retention']['input'] is None
    assert values['es']['a2']['real']['auc'][0] == 0.


def test_zero_ties_do_not_count_as_wins_in_seeded_paired_draws():
    y = np.array([1]*7 + [0]*13)
    x = np.ones(len(y))
    layers = dict.fromkeys(a.STAGES, dict(real=x, zero=x, swap=x, epoch0=x))
    draws = a.draws(y, 4, layers, x, n=100)
    values = a.summarize(draws, len(y))
    np.testing.assert_allclose(values['a2']['real']['auc'], [.5]*3)
    assert not any(values['controls'].values())
    with pytest.raises(ValueError, match='support'):
        a.draws(y*0, 4, layers, x, n=100)


def test_unsealed_prediction_fails_before_loading_outcomes(monkeypatch):
    def read(path):
        if path.name == 'manifest.json':
            return dict(input=a.MANIFEST, files={tag: 'fold' for tag in a.SITES})
        return dict(predictions='pinned')

    def require(path, seal):
        if path.name == 'pred.npz':
            assert seal == 'pinned'
            raise ValueError('unverified predictions')
        return path

    monkeypatch.setattr(a, 'read', read)
    monkeypatch.setattr(a, 'sha', lambda path: 'hash')
    monkeypatch.setattr(a, 'require', require)
    monkeypatch.setattr(a.os, 'umask', lambda mode: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(a.np, 'load', lambda *args, **kwargs: pytest.fail('premature load'))
    with pytest.raises(ValueError, match='unverified predictions'):
        a.run()
