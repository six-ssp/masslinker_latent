"""Authenticate the frozen roster. Only qualified checkpoints can be promoted."""
import argparse
import math
import os

from .pack import sha
from .v2_audit import audit
from .v2_stage0 import check, ROOT, write


def decision(entries, panels):
    """Evaluate locked thresholds from summaries, never from retraining or threshold tuning.

    AUC and ACC are fractions. All differences are candidate minus comparator.
    The two swaps are scored as real minus shuffled AUC.
    """
    if (len(entries) > 3 or len({e['name'] for e in entries}) != len(entries)
            or set(panels) != {e['name'] for e in entries}):
        raise ValueError('decision requires the exact sealed roster')
    tests = {}
    accepted = []
    for entry in entries:
        name = entry['name']
        m = panels[name]
        if m['sha256'] != entry['sha256'] or m['initial'] != entry['initial']:
            raise ValueError('wrong frozen weights')
        def number(key):
            v = m[key]
            if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1:
                raise ValueError('invalid metric')
            return v
        gates = {
            'physical': entry['role'] == 'qualified',
            'gain': min(number('seven_'+x+'_vs_'+base+'_l95')
                        for x in ('auc', 'acc') for base in ('raw', 'initial')) > 0,
            'six': number('six_delta') >= -.01,
            'macro': number('macro') >= .7164,
            'hangzhou': number('hz') >= .80 and number('hz_vs_initial') >= -.03,
            'polar': number('polar') >= .75,
            'apolar': number('apolar') >= .62 and number('apolar_train_swap_delta') >= 0,
            'fusion': min(number('fused_seven_'+key+'_vs_a0') for key in ['auc', 'acc']) > 0
                      and min(number('fused_'+site+'_vs_a0') for site in ['hz', 'polar', 'apolar']) >= 0,
        }
        for site in ['seven', 'hz']:
            for swap in ['train', 'predict']:
                key = site+'_'+swap+'_swap_delta'
                gates[key] = number(key) >= .15 and number(key+'_l95') > 0
        tests[name] = gates
        if all(gates.values()):
            accepted.append(name)
    return dict(branch='A' if accepted else 'B', promoted=accepted, tests=tests,
                evaluated=len(panels), reason='no_admission' if not entries else 'frozen_scores')


def close(digest, panels):
    receipt = ROOT/'private/top.json'
    check(receipt, digest)
    top, _ = audit()
    outcome = decision(top['entries'], panels)
    check(receipt, digest)
    path = ROOT/'private/decision.json'
    write(path, dict(top=digest, **outcome), seal=True)
    print(sha(path), outcome)


if __name__ == '__main__':
    os.umask(0o077)
    arg = argparse.ArgumentParser(description='Close an empty shortlist without opening any panels.')
    arg.add_argument('--empty', required=True, help='Published stage 1 receipt digest')
    close(arg.parse_args().empty, {})
