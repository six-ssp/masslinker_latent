from reports.phase0_baseline_20261226.fm2_triplet_v22.src.diagnosis import SITES, N, attribution
import pytest


def test_study_decomposition():
    def row(v):
        return {'10': {k: {'auc': [v], 'acc': [v/2]} for k in ('fm-raw', 'fm-e0', 'hfm-fm')}}
    d = {s: row(i/10) for i, s in enumerate(SITES)}
    d['seven'] = row(sum(i*n for i, n in enumerate(N))/6930)
    c = attribution(d)
    assert c['fm-raw'][SITES[4]][0] == pytest.approx(.4*255/693)
    d['seven']['10']['fm-raw']['acc'][0] += .01
    with pytest.raises(ValueError):
        attribution(d)
