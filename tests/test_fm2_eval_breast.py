import numpy as np
import pytest

from masslinker_latent.fm2 import eval_breast as b
from masslinker_latent.fm.evaluation import fm2_breast_eval as m1


def synthetic():
    rng = np.random.default_rng(10432)
    study = np.repeat(b.STUDIES, 16)
    keys = np.array([f"synthetic_key_{i}" for i in range(len(study))])
    y = np.arange(len(keys)) % 2
    a = rng.uniform(.1, 5., size=(len(study), 8192))
    a[:, 72:] = 0.
    return study, keys, y, a


def test_match_registered_intervention_and_reference():
    study, keys, _, x = synthetic()
    changed = b.exchange(x, study, 1)
    np.testing.assert_array_equal(changed > 0, x > 0)
    for s in b.STUDIES:
        at = study == s
        trial = m1.make_study(s, keys[at], x[at])
        np.testing.assert_array_equal(trial.swaps[1], b.intensity(changed[at]))
        np.testing.assert_array_equal(np.sort(x[at], axis=0), np.sort(changed[at], axis=0))


def test_m1_exact_dual_control():
    study, keys, y, base = synthetic()
    # Use short feature matrices here so the end-to-end test is inexpensive.
    x = base[:, :72]
    changed = tuple(b.exchange(base, study, i)[:, :72] for i in b.TRIALS)
    groups = [m1.Study(s, keys[study == s], x[study == s], tuple(z[study == s] for z in changed),
                       (), 0) for s in b.STUDIES]
    s = b.STUDIES[-1]
    sy = {t: y[study == t] for t in b.STUDIES[:-1]}
    expected, cuts = m1.predict_fold(groups[:-1], sy, groups[-1])
    refs = b.reference_panels(groups[-1].ids, 3)
    h, cut, _, pred = b.fold(study, (x,), (x,), sy, s, refs)
    _, tc, _, swapped = b.fold(study, (changed[0],), (x,), sy, s, refs)
    query_swap = b.ref_margins(h, (changed[0][study == s],), refs, cut)
    assert cut == cuts["real"] and tc == cuts["train0"]
    for name, result in (("real", pred), ("train0", swapped), ("test0", query_swap)):
        for track in b.TRACKS:
            np.testing.assert_allclose(result[track], expected[name+"_"+track], atol=1e-10)
    with pytest.raises(ValueError, match="three-study"):
        b.fold(study, (x,), (x,), dict(sy, **{s: y[study == s]}), s, refs)


def test_dual_block_energy_excludes_test():
    study, keys, y, x = synthetic()
    s = b.STUDIES[0]
    ix = study == s
    refs = b.reference_panels(keys[ix], 0)
    sy = {t: y[study == t] for t in b.STUDIES[1:]}
    blocks = (x[:, :10], 5.0*x[:, 10:34])
    h, c, sd, pred = b.fold(study, blocks, blocks, sy, s, refs)
    changed = tuple(np.where(ix[:, None], a*7., a) for a in blocks)
    g, d, source_sd, _ = b.fold(study, changed, changed, sy, s, refs)
    np.testing.assert_array_equal(h.coefficient, g.coefficient)
    assert c == d and sd == source_sd
    target = tuple(a[ix] for a in blocks)
    check = h.qc_scores(target, target, refs[:, :, :5]).T - c
    np.testing.assert_allclose(pred["ref5"], check, atol=1e-10)
    refs[0, 0, 0] = 0
    with pytest.raises(ValueError, match="reference"):
        b.ref_margins(h, target, refs, d)


def test_equal_margins():
    x = {"single": np.array([2., -2.]), "ref5": np.ones((2, 20))*2.}
    result = b.combine(x, 2., np.array([-1., 1.]))
    np.testing.assert_allclose(result["single"], 0.)
    np.testing.assert_allclose(result["ref5"][0], 0.)
    np.testing.assert_allclose(result["ref5"][1], 1.)
    with pytest.raises(ValueError):
        b.combine(x, 0., np.ones(2))


def test_bootstrap_contrasts():
    study, _, y, _ = synthetic()
    variants = ["train0", "train1", "train2", "test0", "test1", "test2", "fm2", "epoch0",
                "plus_raw", "plus_gate", "raw", "raw_gate"]
    margins = {f"{key}_{track}": y - .5 for key in variants for track in b.TRACKS}
    days = np.repeat([10, 11], 8)
    stats = b.summary(study, y, margins, days, draws=60)
    assert stats["weighted"]["fm2_single"]["auc"]["value"] == 1.
    for name in ("weighted", "macro", *b.STUDIES):
        for key, row in stats[name].items():
            if "_minus_" in key:
                assert all(cell["value"] == cell["low"] == cell["high"] == 0. for cell in row.values())

def test_nested_gate_excludes_target_and_absent_auxiliaries():
    from itertools import combinations

    study, _, y, _ = synthetic()
    target = b.STUDIES[-1]
    primary = b.STUDIES[:-1]
    paths, members = {}, {}
    rng = np.random.default_rng(842)
    for count in [1, 2, 3]:
        for pool in combinations(primary, count):
            q = rng.normal(size=(len(study), 3, 2))
            q[np.isin(study, pool)] = np.nan
            paths[frozenset(pool)] = q
    for s in primary:
        r = rng.normal(size=(len(study), 5))
        r[:, 4] = 1.
        r[study == s] = np.nan
        members[s] = r

    class Policy:
        @staticmethod
        def sampling(labels, names, _):
            assert target not in names and len(labels) == 16
            return names

        @staticmethod
        def score(folds, scores):
            assert len(folds) == len(scores) and np.isfinite(scores).all()
            return np.array([[.2, .1, .3]])

        @staticmethod
        def policies(folds, y, scores, chosen):
            assert chosen == "224" and len(y) in [2, 3]
            return {"early": (np.array([0., 1., 0.]), .1)}, None, None

    sy = {s: y[study == s] for s in primary}
    margin, params = b.gate_fold(study, sy, target, paths, members, Policy)
    assert np.isfinite(margin).all() and params["step"] == 96
    paths[frozenset(primary)][study == target, :, 1] += 1.
    changed, new = b.gate_fold(study, sy, target, paths, members, Policy)
    assert new == params
    np.testing.assert_allclose(changed, margin + 1./params["scale"])
    with pytest.raises(ValueError, match="three-study"):
        b.gate_fold(study, dict(sy, **{target: y[study == target]}), target, paths, members, Policy)


def test_locked_native_count_and_digest(tmp_path):
    native = tmp_path/"technical.npz"
    fraction = np.zeros((5, 1828), dtype=np.float32)
    fraction[0, :10] = .9
    fraction[3, :5] = .2
    np.savez(native, positive_scan_fraction=fraction)
    row = dict(native_path=native, native_sha256=b.digest(native), scans=50)
    (hits, strong), n = b.counts(row, None)
    assert n == 50 and hits.sum() == 450 and strong.sum() == 50
    with pytest.raises(ValueError, match="unverified"):
        b.counts(dict(row, native_sha256="bad"), None)
