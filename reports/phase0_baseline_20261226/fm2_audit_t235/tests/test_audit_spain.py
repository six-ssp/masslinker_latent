"""Synthetic CPU experiments for the two-block ridge audit. No corpus reads."""
import copy
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_audit_t235.src import spain as sp


def test_raw_blocks_come_from_same_signed_archive(monkeypatch):
    monkeypatch.setattr(sp, 'BANK', 3)
    pins = []
    monkeypatch.setattr(sp.old, 'pin', lambda p, digest: pins.append(digest))
    area = np.zeros((14, 8192))
    for k in range(4):
        area[3*k:3*(k+1), :2] = 10*k+np.arange(1, 4)[:, None]
    stream = BytesIO()
    np.savez(stream, area=area)
    selected = np.array([2, 0])
    rows = list(sp._source_swaps(stream, selected, area[selected]))
    assert pins == [sp.TRAIN_EXPORT]
    assert [j for j, _ in rows] == [0, 1, 2]
    for j, item in rows:
        np.testing.assert_array_equal(item, area[selected+3*(j+1)])
    with pytest.raises(AssertionError):
        list(sp._source_swaps(stream, selected, area[selected[::-1]]))


def test_two_block_interventions_move_together_and_leave_validation_clean(monkeypatch):
    rng = np.random.default_rng(27)
    n = 60
    monkeypatch.setattr(sp, 'BANK', n)
    monkeypatch.setattr(sp.old, 'intensity', lambda x: x)
    selected = rng.permutation(n)
    original = rng.normal(size=(n, 16))
    swaps = [original.reshape(5, 12, -1)[:, rng.permutation(12)].reshape(n, -1)
             for _ in range(3)]
    roster = dict(first=list(range(14)), second=list(range(13)))
    target = rng.normal(size=(27, 16))
    q = {'real': target}
    for j in range(3):
        q[f'swap{j}'] = np.vstack([rng.permutation(target[:14]), rng.permutation(target[14:])])
    # The synthetic encoder is a scaled identity. Both blocks must represent
    # exactly the same intervention across all train, validation and query rows.
    encoded = {k: 3*v for k, v in q.items()}
    init = rng.normal(size=(n, 16))
    encoded['epoch0'] = rng.normal(size=(len(target), 16))
    z = np.empty((4*n, 16))
    for j, x in enumerate([original, *swaps]):
        z[selected+j*n] = 3*x
    designs = {key: (grams, changed) for key, grams, changed in sp._designs(
        original, q.get, enumerate(swaps), selected, z, init, encoded.get)}
    assert len(designs) == 17
    np.testing.assert_array_equal(designs['e0_raw'][0][0], sp.old.gram(init[selected], encoded['epoch0']))
    np.testing.assert_array_equal(designs['e0_raw'][0][1], designs['raw'][0][0])
    np.testing.assert_allclose(designs['fm_raw'][0][0], 9*designs['raw'][0][0])
    sites = np.repeat(sp.old.SITES, 12)
    y = np.tile([0, 1], 30)
    for j in range(3):
        for side in ('train', 'test'):
            joint, changed = designs[f'j{side}{j}']
            single, flag = designs[f'{side}{j}']
            assert changed == flag == (side == 'train')
            np.testing.assert_array_equal(single[0], joint[0])
            np.testing.assert_allclose(joint[0], 9*joint[1], atol=1e-12)
            expected = (sp.old.gram(swaps[j], original, target) if changed else
                        sp.old.gram(original, q[f'swap{j}']))
            np.testing.assert_allclose(joint[1], expected)
            p, _ = sp.old.fit_readout(joint, y, sites, roster, training_swap=changed)
            r, _ = sp.old.fit_readout(single, y, sites, roster, training_swap=changed)
            for arm in roster:
                for tag in sp.old.BUDGET.values():
                    np.testing.assert_allclose(p[arm][tag], r[arm][tag], rtol=0, atol=1e-10)


def test_fixed_draws_differences_and_replay(monkeypatch):
    y = np.tile([0, 1], 8)
    true = 2.*y-1
    zero = np.zeros_like(true)
    scores, refs = {}, {}
    for tag in sp.old.BUDGET.values():
        for key in sp.MODELS:
            scores[key+'_'+tag] = true if key in ('fm', 'fm_raw') else zero
        for name in sp.CONTROLS:
            for j, factor in enumerate((.25, -2., -.25)):
                scores[name+str(j)+'_'+tag] = factor*true
        refs['z_b_'+tag] = sp.stats._summary(sp.stats._Resamples(y).series(zero))
    panel = sp._panel(y, scores, refs)
    assert set(panel) == {'0', '5', '10'}
    for result in panel.values():
        assert set(result) == set(sp.MODELS+sp.CONTROLS+sp.CONTRASTS)
        for metric in ('auc', 'acc'):
            np.testing.assert_allclose(result['fm_raw-e0_raw'][metric], [.5]*3)
            np.testing.assert_allclose(result['fm_raw-fm'][metric], [0.]*3)
            np.testing.assert_allclose(result['fm_raw-jtrain'][metric], [2./3]*3)
            np.testing.assert_allclose(result['fm_raw-jtest'][metric], [2./3]*3)
    refs['z_b_single']['ci']['auc'][0] += .02
    with pytest.raises(AssertionError):
        sp._panel(y, scores, refs)

    full = {k.lower(): copy.deepcopy(panel) for k in sp.old.PANELS}
    archived = copy.deepcopy(full)
    pins = []

    def read(path, digest):
        pins.append(digest)
        if path.name == 'spain.json':
            return {'results': {'B6_from_A1': 'synthetic'}}
        assert path.name == 'result.json'
        return archived

    monkeypatch.setattr(sp.old, 'read', read)
    assert sp._replay_b6(Path('memory'), full) == 'synthetic'
    assert pins == [sp.PREVIOUS, 'synthetic']
    archived['apolar']['5']['fm_raw']['acc'][1] += .01
    with pytest.raises(AssertionError):
        sp._replay_b6(Path('memory'), full)


@pytest.mark.parametrize('width', [2048, 49152, 65536])
def test_input_width_and_misalignment(monkeypatch, width):
    a = np.zeros((3, width), dtype='f')
    monkeypatch.setattr(np, 'load', lambda *a_, **kw: a)
    assert sp._feature('bank', 3, width) is a
    with pytest.raises(ValueError):
        sp._feature('bank', 3, width+1)
    with pytest.raises(ValueError):
        sp._feature('bank', 2)
