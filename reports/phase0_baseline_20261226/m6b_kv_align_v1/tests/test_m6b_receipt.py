import pytest

from reports.phase0_baseline_20261226.m6b_kv_align_v1.src.check_run import summarize_steps
from reports.phase0_baseline_20261226.m6b_kv_align_v1.src.fit import recipe


def test_phase_lock():
    steps = []
    for i in range(1, 11):
        joint, rate = recipe('lung1', i, 2)
        steps.append(dict(step=i, joint=joint, lr=rate, loss=.3, epoch=(i-1)//2+1,
                          total=10, norm=1., peak_mib=100))
    assert summarize_steps(steps, 14, 'lung1')['steps'] == 10
    with pytest.raises(ValueError):
        summarize_steps(steps[1:], 14, 'lung1')
    with pytest.raises(ValueError):
        summarize_steps(steps + [steps[-1]], 14, 'lung1')
    steps[0]['joint'] = True
    with pytest.raises(ValueError):
        summarize_steps(steps, 14, 'lung1')
