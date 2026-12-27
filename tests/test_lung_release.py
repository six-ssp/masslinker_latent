"""Synthetic controls for the frozen, source-only three-hospital readout."""
import hashlib
import json

import numpy as np
import pytest

from masslinker_latent.fm.evaluation import source_cut
from masslinker_latent.fm.evaluation import lung_release as api
from masslinker_latent.fm.evaluation.readout_v2 import source_fit


def folds():
    rng = np.random.default_rng(808)
    x = np.arange(18)
    return [(v, np.setdiff1d(x, v), rng.normal(size=n), rng.normal(size=n), v % 2)
            for v in np.split(x[:15], [3, 8]) for n in [len(v)]]


def test_calibration_uses_each_out_of_study_query_once():
    groups = folds()
    s = api.calibration(groups)
    assert s["sd_source_g"] == np.std(np.concatenate([r[2] for r in groups]))
    assert s["sd_source_b"] == np.std(np.concatenate([r[3] for r in groups]))
    assert s["c_b"] == source_cut([r[3:] for r in groups])


@pytest.mark.parametrize("scenario", ["overlap", "drop_aux", "duplicate", "omit", "constant"])
def test_invalid_oof_design(scenario):
    groups = [list(row) for row in folds()]
    if scenario == "overlap":
        groups[0][1][0] = groups[0][0][0]
    if scenario == "drop_aux":
        groups[1][1] = groups[1][1][:-1]
    if scenario == "duplicate":
        groups[2][0][0] = groups[0][0][0]
    if scenario == "omit":
        groups.pop()
    if scenario == "constant":
        for group in groups:
            group[2][:] = 0
    with pytest.raises(ValueError):
        api.calibration(groups)


def test_constrained_adjustment_invariant_to_site_sizes():
    rng = np.random.default_rng(3)
    items = [(a, rng.normal(size=(len(a), 8)), np.ones((len(a), 8)), y)
             for _, _, a, _, y in folds()]
    fit = api.fit_adjustment(items)
    doubled = items[:2] + [tuple(np.repeat(a, 2, axis=0) for a in items[2])]
    other = api.fit_adjustment(doubled)
    for field, value in fit.items():
        np.testing.assert_allclose(other[field], value, atol=1e-8)
    weights = np.array(fit["coef"]).reshape(2, 4)
    assert weights.min() >= 0 and weights.max() <= .4
    assert np.all(weights.sum(1) <= .60000001)


def test_single_reference_and_combination():
    rng = np.random.default_rng(551)
    rows = np.arange(12)
    area = rng.random((12, 8192))
    x = api.intensity(area)
    y = rows % 2
    head = source_fit((x,), y, rows//4, 8, 1.)
    r = api.Release({}, head, dict(c_b=-.1, sd_source_b=.6, sd_source_g=.8))
    g = rng.normal(size=len(rows))
    refs = np.array([[rng.permutation(rows[rows != i])[:10] for i in rows] for _ in range(20)])
    for indices in (None, refs):
        zg, zb, joint = r.combine(g, area, indices)
        comparison = head.predict((x,)) if indices is None else head.qc_scores((x,), (x,), refs).mean(0)
        np.testing.assert_allclose(zg, g/.8)
        np.testing.assert_allclose(zb, (comparison+.1)/.6)
        np.testing.assert_allclose(joint, .5*(zg+zb))
    for key in (4, -1, len(area), refs[1, 4, 3]):
        bad = refs.copy()
        bad[1, 4, 2] = key
        with pytest.raises(ValueError):
            r.combine(g, area, bad)
    for bad in (refs.astype(float), refs[:-1], refs[:, :, :5], refs[:, :-1]):
        with pytest.raises(ValueError):
            r.combine(g, area, bad)
    for bad in (np.zeros_like(area), area[:, :-1], area[0], -area):
        with pytest.raises(ValueError):
            api.intensity(bad)
    for value in (np.inf, np.nan, -1.):
        bad = area.copy()
        bad[0, 10] = value
        with pytest.raises(ValueError):
            api.intensity(bad)


def test_verify_before_weight_loading(tmp_path):
    names = {"gate.pt", "intensity.npz", "settings.json", "gate_reader.py"}
    empty = hashlib.sha256(b"").hexdigest()
    for name in names:
        (tmp_path/name).write_bytes(b"")
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(format="lung-a0-v1", files=dict.fromkeys(names, empty))))
    pin = api.digest(path)
    (tmp_path/"gate.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="artifact"):
        api.load_release(tmp_path, pin)
    with pytest.raises(ValueError, match="manifest"):
        api.load_release(tmp_path, empty)
