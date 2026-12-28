import pytest

from reports.phase0_baseline_20261226.fm2_triplet_v22.src.decision import gate


def fixture():
    r = {}
    for h in ('', 'h'):
        k = h+'fm'
        r[k] = {'auc': [.81, .73, .92]}
        for code in ('raw', h+'e0', h+'train', h+'test'):
            r[k+'-'+code] = dict(auc=[.15, .0001, .20], acc=[.04, .01, .08])
    return {p: {'10': r} for p in ('seven', 'macro', 'six', 'hz', 'polar', 'apolar')}


def test_single_failure_blocks():
    d = fixture()
    assert all(gate(d, 'hfm').values())
    d['hz']['10']['hfm-htest']['auc'][1] = 0
    assert not gate(d, 'hfm')['hz_test']
    assert all(gate(d, 'fm').values())
    d['seven']['10']['fm-e0']['acc'][1] = -.0001
    assert not gate(d, 'fm')['e0_acc']
    with pytest.raises(ValueError):
        gate(d, 'fm_gate')


def test_degradation():
    d = fixture()
    d['apolar']['10']['fm-train']['auc'][0] = -.000001
    assert not gate(d, 'fm')['apolar_order']
    d['six']['10']['fm-raw']['auc'][0] = -.01
    assert gate(d, 'fm')['six']
    d['six']['10']['fm-raw']['auc'][0] = -.010001
    assert not gate(d, 'fm')['six']
