"""Local post-run verification. Export only aggregate training statistics."""
import json
import math
import os
from pathlib import Path

import numpy as np

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    check, read, require, sha, store)
from .fit import A, B, PROJECTIONS, LOCAL, ROOT, recipe


def summarize_steps(rows, n, tag):
    per = math.ceil(n/8)
    n_epochs = 5 if tag in A else 2
    check([r['step'] for r in rows] == list(range(1, 1+per*n_epochs)), 'incomplete steps')
    losses = []
    for r in rows:
        n_step = r['step']
        active, lr = recipe(tag, n_step, per)
        check(r['joint'] == active and r['lr'] == lr and r['epoch'] == (n_step-1)//per+1
              and r['total'] == per*n_epochs and math.isfinite(r['loss']) and
              math.isfinite(r['norm']), 'step drift')
    for epoch in range(1, n_epochs+1):
        losses.append(float(np.mean([r['loss'] for r in rows if r['epoch'] == epoch])))
    return dict(n=n, steps=len(rows), losses=losses, peak=max(r['peak_mib'] for r in rows))


def verify():
    os.umask(0o077)
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU')
    receipt = read(LOCAL/'aprobe.sha.json')
    for name, expected in receipt['files'].items():
        require(LOCAL/name, expected)
    require(ROOT/'src/aprobe.py', receipt['script'])
    require(LOCAL/'aprobe.json', receipt['results'])
    b = read(LOCAL/'b_audit.json')
    require(ROOT/'src/baudit.py', b['code'])
    manifest = read(require(LOCAL/'folds/manifest.json', PROJECTIONS))
    require(ROOT/'src/folds.py', manifest['script'])
    rank = read(LOCAL/'folds/rank.json')
    require(ROOT/'src/rank.py', rank['script'])
    require(LOCAL/'folds/ridge.npz', rank['ridge'])
    gap = read(LOCAL/'readout_gap_checked.json')
    require(ROOT/'src/readout_gap.py', gap['code'])
    check(gap['source'] == receipt['results'], 'wrong endpoints')
    events = [json.loads(row) for row in (LOCAL/'activity.jsonl').read_text().splitlines()]
    seals = {r['tag']:r['sha'] for r in events if r['event']=='sealed'}
    check(all(r['name'].endswith('RTX 6000D') for r in events if r['event']=='acquired')
          and events[-1]['event']=='done' and set(seals) == set(A+B), 'unfinished')
    results = {}
    for tag in A+B:
        out = LOCAL/'gpu'/tag
        rec = read(require(out/'sealed.json', seals[tag]))
        plan = read(require(out/'plan.json', rec['lock']))
        for script, digest in plan['code'].items():
            require(ROOT/f'src/{script}.py', digest)
        check(plan['tag']==tag and plan['folds']==PROJECTIONS, 'wrong fold')
        fold = tag if tag in A else 'all'
        require(LOCAL/f'folds/{fold}.npz', manifest['files'][fold])
        require(out/'state.pt', rec['weights'])
        n = manifest['stats'][fold]['train']
        if tag in A:
            require(out/'pred.npz', rec['predictions'])
        else:
            n += 32
            check(b['seals'][tag] == seals[tag], 'generation receipt')
            require(out/'predictions.json', rec['predictions'])
        logs = [r for r in events if r.get('tag') == tag]
        steps = [r for r in logs if r['event']=='step']
        info = next(r for r in logs if r['event']=='fit')
        check(info['train'] == n, 'wrong task size')
        results[tag] = dict(summarize_steps(steps, n, tag), predictions=rec['n'],
                            rms=info['rms'], parameters=info['parameters'])
    artifacts = ['source.json', 'activity.jsonl', 'folds/rank.json', 'aprobe.sha.json',
                 'readout_gap_checked.json', 'b_audit.json']
    files = {k:sha(LOCAL/k) for k in artifacts}
    print(store(LOCAL/'checked.json', dict(results=results, seals=seals, files=files,
                                           script=sha(Path(__file__)))))


if __name__ == '__main__':
    verify()
