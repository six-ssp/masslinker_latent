"""Test the promotion firewall without any external data."""
import pytest

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.v2_decision import decision


def fixture(role='qualified'):
    entry = dict(name='model', sha256='a', initial='b', role=role)
    m = dict(sha256='a', initial='b', six_delta=-.01, macro=.7164, hz=.8, hz_vs_initial=-.03,
             polar=.75, apolar=.62, apolar_train_swap_delta=0.)
    for key in ('auc', 'acc'):
        for baseline in ('raw', 'initial'):
            m[f'seven_{key}_vs_{baseline}_l95'] = .001
        m[f'fused_seven_{key}_vs_a0'] = .001
    for site in ['hz', 'polar', 'apolar']:
        m[f'fused_{site}_vs_a0'] = 0.
    for site in ('seven', 'hz'):
        for swap in ('train', 'predict'):
            m[f'{site}_{swap}_swap_delta'] = .15
            m[f'{site}_{swap}_swap_delta_l95'] = .001
    return [entry], {'model': m}


def test_empty():
    assert decision([], {}) == dict(branch='B', promoted=[], tests={}, evaluated=0,
                                    reason='no_admission')
    entries, reports = fixture()
    for invalid in (([], reports), (entries, {}), (entries*2, reports)):
        with pytest.raises(ValueError):
            decision(*invalid)
    reports['model']['initial'] = 'unexpected'
    with pytest.raises(ValueError):
        decision(entries, reports)


def test_no_promotion_by_exception():
    assert decision(*fixture())['branch'] == 'A'
    assert decision(*fixture('mim_control_only'))['branch'] == 'B'


@pytest.mark.parametrize('key', ['six_delta', 'macro', 'hz_vs_initial', 'hz', 'apolar', 'polar',
                                 'seven_predict_swap_delta', 'hz_train_swap_delta_l95',
                                 'apolar_train_swap_delta', 'seven_acc_vs_initial_l95',
                                 'seven_auc_vs_raw_l95', 'fused_polar_vs_a0', 'fused_seven_acc_vs_a0'])
def test_gate(key):
    entries, reports = fixture()
    reports['model'][key] -= .001
    assert decision(entries, reports)['branch'] == 'B'
    reports['model'][key] = float('nan')
    with pytest.raises(ValueError):
        decision(entries, reports)
