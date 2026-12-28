"""Only small generated matrices and artificial outcomes."""
import copy
import json

import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_audit_t235.src import breast as b


def toy():
    rng = np.random.default_rng(236)
    studies = np.repeat(b.old.STUDIES, 16)
    ids = np.array([f'artificial-{i}' for i in range(len(studies))])
    y = np.arange(len(ids)) % 2
    features = {k: rng.standard_normal((len(y), 24)) for k in b.VIEWS}
    # Widely different units expose any omitted or shared energy fit.
    raw = [rng.standard_normal((len(y), 18))*1000. for _ in range(4)]
    return studies, ids, y, features, raw


def test_breast_audit_two_blocks_share_train_and_query_interventions():
    site, ids, y, f, raw = toy()
    s = b.old.STUDIES[1]
    te = site == s
    sy = {t: y[site == t] for t in b.old.STUDIES if t != s}
    refs = b.old.reference_panels(ids[te], 1)
    views = [f[k] for k in b.VIEWS[1:]]
    grams = b.prior._gram(*views), b.prior._gram(f['epoch0']), b.prior._gram(*raw)
    scores, cuts = b._outer(1, site, ids, sy, raw[0], grams)

    def compare(name, table):
        for tag in b.old.TRACKS:
            np.testing.assert_allclose(scores[name+'_'+tag], table[tag], rtol=0., atol=1.e-10)

    for name, prefix in [('fm', ''), ('fm_raw', 'j')]:
        blocks = [(z, x) if prefix else (z,) for z, x in zip(views, raw)]
        model, cut, _, predicted = b.old.fold(site, blocks[0], blocks[0], sy, s, refs)
        compare(name, predicted)
        assert cuts[name]['cut'] == cut
        for j in b.old.TRIALS:
            changed = blocks[j+1]
            _, c, _, expected = b.old.fold(site, changed, blocks[0], sy, s, refs)
            assert cuts[f'{prefix}train{j}']['cut'] == c
            compare(f'{prefix}train{j}', expected)
            compare(f'{prefix}test{j}', b.old.ref_margins(model, tuple(v[te] for v in changed), refs, cut))
    for name, blocks in [('e0', (f['epoch0'],)), ('e0_raw', (f['epoch0'], raw[0]))]:
        compare(name, b.old.fold(site, blocks, blocks, sy, s, refs)[-1])
    with pytest.raises(ValueError, match='three-study'):
        b._outer(1, site, ids, dict(sy, **{s: y[te]}), raw[0], grams)


def test_breast_audit_bootstrap_and_b6_point_and_bound_checks(monkeypatch):
    monkeypatch.setattr(b.old, 'SIZES', (16,)*4)
    site, ids, y, f, raw = toy()
    pred, _ = b.predict(site, ids, y, raw, f, workers=2)
    for tag in b.old.TRACKS:
        pred['a0_'+tag] = pred['raw_'+tag]
        for j in b.old.TRIALS:
            pred[f'jtest{j}_{tag}'] = (2*y-1)*(-1 if j == 0 else 1)
    stats = b.summarize(site, y, pred, np.arange(16)//2 % 3, workers=2, draws=39)
    json.dumps(stats, allow_nan=False)
    assert b._check_b6(stats, stats) == 144
    assert len(stats) == 9
    for panel, tracks in stats.items():
        assert set(tracks) == {'0', '5', '10'}
        for row in tracks.values():
            assert set(row['fm']) == ({'auc'} if panel.endswith('day') else {'auc', 'acc'})
            assert row['jtest']['auc'][0] == pytest.approx(2/3)
            for left, right in b.DIFFS:
                assert row[left+'-'+right]['auc'][0] == pytest.approx(row[left]['auc'][0]-row[right]['auc'][0])
    changed = copy.deepcopy(stats)
    changed['breast_day']['5']['fm_raw']['auc'][2] += 1.e-6
    with pytest.raises(AssertionError):
        b._check_b6(stats, changed)
    with pytest.raises(ValueError, match='synchronized'):
        b.predict(site, ids, y, raw[:3], f)
