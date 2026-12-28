"""M6b locked-fold linear probes and Track A2 paired evaluation, CPU only.

The same 10-reference correction is applied *once*, upstream of all layers.
Fit one real-source z-score and alpha=1 probe at each layer. Interventions
replace only held features. The probe on the last prompt token never sees
a teacher-forced answer. The M1 control uses its own original preprocessing.

Every interval conditions on fitted models, fixed panels and fixed donors.
Study summaries average within-site metrics, never cross-site logit rankings.
"""
import os
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from .align import TinyProjector, pad
from masslinker_latent.fm2 import eval_seven as seven
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    ARMS, INPUT, check, read, require, sha, store,
)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.score_a import MANIFEST, ci

LOCAL = Path(__file__).resolve().parents[1] / 'private'
SITES = dict(lung1=0, lung2=1, lung3=2, pan1=3, pan2=4, hz=7, es=8)
GROUPS = {'lung': ('lung1', 'lung2', 'lung3'), 'pan': ('pan1', 'pan2')}
GROUPS['dev'] = GROUPS['lung'] + GROUPS['pan']
STAGES = ('input', 'slots', 'projected', 'hidden', 'a2')
N_BOOT = 5000
FOLD_PIN = '1c6349d7c0b05926dc062fce2aa29228d0e5cea9661fe32f71eb002b14041bd9'
RIDGE_PIN = '211f543fd5906e02999e10e24e22ff016251cce697c80ea77baaee3c26e8d597'


def probe(train, labels, queries):
    """Ridge with unpenalized intercept on source-standardized columns.

    Solve the dual identically for 65,536, 1,024, 32,768 and 4,096 coordinates.
    Source-constant columns carry no signal and get zero coefficient.
    """
    n = len(train)
    x = np.array(train, dtype=np.float64, order='C', copy=True).reshape(n, -1)
    y = np.asarray(labels)
    check(y.shape == (n,) and set(y) == {0, 1}, 'source labels')
    check(np.isfinite(x).all() and x.shape[1] > 0, 'source features')
    check(set(queries) == set(ARMS), 'incomplete interventions')
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1.
    x -= mean
    x /= scale
    y = 2. * y - 1.
    bias = y.mean()
    system = x @ x.T
    system.flat[::n+1] += 1.
    weight = x.T @ solve(system, y - bias, assume_a='pos')
    out = {}
    for arm, test in queries.items():
        check(test.shape == queries['real'].shape and test.shape[1:] == train.shape[1:]
              and len(test) and np.isfinite(test).all(), 'invalid probe features')
        q = np.asarray(test, dtype=np.float64).reshape(len(test), -1)
        # Use a row-wise reduction so tied features stay tied in every block.
        out[arm] = np.einsum('ij,j->i', (q - mean) / scale, weight) + bias
        check(np.isfinite(out[arm]).all(), 'probe margin')
    return out


def audit_split(train, test, swap, site, expected, held):
    for idx in (train, test, swap):
        check(idx.dtype.kind in 'iu' and idx.ndim == 1 and len(idx) > 0
              and len(np.unique(idx)) == len(idx) and idx.min() >= 0
              and idx.max() < len(site), 'invalid fold rows')
    check(np.array_equal(np.sort(test), np.flatnonzero(site == held)), 'target coverage')
    check(np.array_equal(np.sort(train), np.flatnonzero((site < 5) & (site != held))),
          'source study leakage or omission')
    check(np.array_equal(swap, expected[test]) and np.array_equal(np.sort(swap), np.sort(test))
          and np.all(swap != test), 'wrong donor order')


def restore_projector(path, lock, n_train):
    """Read the final pinned projection only, without restoring the optimizer."""
    cp = torch.load(path, map_location='cpu', weights_only=True)
    check(cp['lock'] == lock and cp['step'] == 5 * ((n_train+7)//8), 'projector checkpoint')
    state = cp['prefix']
    with torch.random.fork_rng(devices=[]):
        project = TinyProjector(float(state['reference']))
    project.load_state_dict(state, strict=True)
    return project.requires_grad_(False).eval()


@torch.inference_mode()
def project_rows(project, bank, rows):
    """Probe the FP32, RMS-matched continuous prefix just before Qwen's BF16 cast."""
    check(not project.training and not any(p.requires_grad for p in project.parameters()),
          'frozen projection required')
    output = np.empty((len(rows), 8, 4096), np.float32)
    absent = torch.zeros(16, dtype=torch.bool)
    for j in range(0, len(rows), 16):
        ids = rows[j:j+16]
        x = torch.from_numpy(bank[pad(ids, 16)])
        output[j:j+len(ids)] = project(x, absent)[:len(ids)].numpy()
    return output


def layer_scores(train, test, donor, labels, arrays, slots, gpu, project):
    """All test interventions use the identical probe fitted on real sources."""
    for k, idx in (('train', train), ('test', test), ('swap', donor)):
        check(np.array_equal(gpu[k], idx), 'GPU fold alignment')

    def frozen_pair(pair):
        real = pair['real']
        q = real[test]
        return probe(real[train], labels, dict(real=q, zero=np.zeros_like(q),
                                              swap=real[donor], epoch0=pair['epoch0'][test]))

    hidden = {arm: gpu[arm+'_h'] for arm in ARMS}
    logits = {arm: gpu[arm+'_logit'] for arm in ARMS}
    check(all(h.shape == (len(test), 4096) for h in hidden.values())
          and gpu['train_h'].shape == (len(train), 4096), 'language shape')
    check(all(x.shape == (len(test),) and np.isfinite(x).all() for x in logits.values()),
          'first-token score')
    check(np.ptp(logits['zero']) == 0 and np.all(hidden['zero'] == hidden['zero'][0]),
          'zero drift with fixed geometry')
    index = {i: j for j, i in enumerate(test)}
    order = [index[i] for i in donor]
    replay = dict(zero_range=float(np.ptp(logits['zero'])),
                  swap_logit_error=float(np.max(np.abs(logits['swap'] - logits['real'][order]))),
                  swap_hidden_error=float(np.max(np.abs(hidden['swap'] - hidden['real'][order]))))
    # The absent-prefix intervention occurs *after* the biased MLP.
    real = project_rows(project, slots['real'], test)
    projected = probe(project_rows(project, slots['real'], train), labels, dict(
        real=real, zero=np.zeros_like(real), swap=real[order],
        epoch0=project_rows(project, slots['epoch0'], test)))
    return dict(input=frozen_pair(arrays), slots=frozen_pair(slots), projected=projected,
                hidden=probe(gpu['train_h'], labels, hidden), a2=logits), replay


def draws(y, site, layers, ridge, n=N_BOOT):
    """One common within-site outcome-stratified bootstrap for every comparison."""
    y = np.asarray(y)
    check(y.ndim == 1 and set(y) == {0, 1}, 'outcome support')
    y = y.astype(bool)
    weights = seven.draws(y, site, n=n)

    def sample(scores):
        x = np.asarray(scores)
        check(x.shape == y.shape and np.isfinite(x).all(), 'invalid score')
        return seven.metrics(x[None], y, weights)[0]

    check(set(layers) == set(STAGES), 'probe stages')
    result = {'ridge': sample(ridge)[:, 0]}
    for stage, values in layers.items():
        check(set(values) == set(ARMS) and np.ptp(values['zero']) == 0, 'arm or zero drift')
        for arm, x in values.items():
            result[stage, arm] = sample(x)
    return result


def summarize(estimate, n):
    """Paired shifts and descriptive above-chance AUC retention, no clipping."""
    result = dict(n=int(n), ridge=ci(estimate['ridge']))
    for stage in STAGES:
        real = estimate[stage, 'real']
        row = {a: seven.describe(estimate[stage, a]) for a in ARMS}
        for arm in ARMS[1:]:
            row['real-'+arm] = seven.describe(real - estimate[stage, arm])
        result[stage] = row
    result['a2-ridge'] = ci(estimate['a2', 'real'][:, 0] - estimate['ridge'])
    baseline = estimate['input', 'real'][0, 0] - .5
    result['retention'] = {
        k: float((estimate[k, 'real'][0, 0] - .5) / baseline) if baseline > 1.e-12 else None
        for k in STAGES
    }
    result['delta'] = {b+'-'+a: ci(estimate[b, 'real'][:, 0] - estimate[a, 'real'][:, 0])
                       for a, b in (*zip(STAGES, STAGES[1:]), ('slots', 'hidden'))}
    a2 = result['a2']
    # Guard the strict comparisons against sub-picounit tie round-off.
    checks = dict(zero=a2['real-zero']['auc'][1] > 1.e-12,
                  swap=a2['real-swap']['auc'][1] > 1.e-12,
                  epoch0=a2['real-epoch0']['auc'][0] > 1.e-12)
    result['controls'] = dict(**checks, passed=all(checks.values()))
    return result


def panels(estimates, counts):
    result = {name: summarize(v, counts[name]) for name, v in estimates.items()}
    for group, keys in GROUPS.items():
        sizes = [counts[k] for k in keys]
        for suffix, weights in (('', sizes), ('_macro', None)):
            values = {field: np.average([estimates[k][field] for k in keys], weights=weights,
                                        axis=0) for field in estimates[keys[0]]}
            result[group+suffix] = summarize(values, sum(sizes))
    return result


def files():
    """Bind all seven GPU receipts before assessment labels can be accessed."""
    manifest = LOCAL / 'folds/manifest.json'
    info = read(require(manifest, FOLD_PIN))
    check(info['input'] == MANIFEST, 'PCA source')
    paths = {manifest: FOLD_PIN}
    for tag in SITES:
        seal = LOCAL / 'gpu' / tag / 'sealed.json'
        out = seal.with_name('pred.npz')
        paths[seal] = sha(seal)
        record = read(seal)
        expected = record['predictions']
        paths[require(out, expected)] = expected
        spec = seal.with_name('plan.json')
        paths[require(spec, record['lock'])] = record['lock']
        plan = read(spec)
        require(Path(__file__).with_name('align.py'), plan['code']['align'])
        check(plan['tag'] == tag and plan['folds'] == FOLD_PIN
              and plan['words'] == [31289, 25869]
              and record['n'] == 4 * info['stats'][tag]['test'], 'wrong A2 receipt')
        state = seal.with_name('state.pt')
        paths[require(state, record['weights'])] = record['weights']
        fold = LOCAL / 'folds' / (tag+'.npz')
        paths[require(fold, info['files'][tag])] = info['files'][tag]
    # Exact fold- and panel-matched M1 scores, not the historical panel mean.
    ridge = LOCAL / 'folds/ridge.npz'
    paths[require(ridge, RIDGE_PIN)] = RIDGE_PIN
    return paths


def run():
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    os.umask(0o077)
    paths = files()
    source = sha(Path(__file__))
    manifest = read(require(INPUT / 'manifest.json', MANIFEST))
    check(manifest['n'] == 874 and manifest['refs'] == 10 and manifest['panel'] == 0
          and manifest['pins']['epoch'] == 38, 'pinned geometry')

    def load(name):
        return np.load(require(INPUT / name, manifest['files'][name]), mmap_mode='r',
                       allow_pickle=False)

    arrays = {k: load(k+'.npy') for k in ('real', 'epoch0')}
    check(all(z.shape == (874, 512, 128) for z in arrays.values()), 'input shape')
    with load('meta.npz') as meta:
        site, swap = meta['study'], meta['swap']
    # Never provide evaluation labels to the fitting function.
    y = load('labels.npy')
    replay, estimates, counts = {}, {}, {}
    with threadpool_limits(limits=4), np.load(LOCAL / 'folds/ridge.npz', allow_pickle=False) as ref:
        for tag, s in SITES.items():
            with np.load(LOCAL / 'folds' / (tag+'.npz'), allow_pickle=False) as fold, \
                    np.load(LOCAL / 'gpu' / tag / 'pred.npz', allow_pickle=False) as gpu:
                train, test, donor = fold['train'], fold['test'], fold['swap']
                audit_split(train, test, donor, site, swap, s)
                check(np.array_equal(fold['train_y'], y[train]), 'source alignment')
                check(all(fold[k].shape == (874, 8, 128) for k in arrays), 'compression shape')
                parent = LOCAL / 'gpu' / tag
                project = restore_projector(parent / 'state.pt', paths[parent / 'plan.json'],
                                            len(train))
                scores, replay[tag] = layer_scores(train, test, donor, fold['train_y'],
                                                  arrays, fold, gpu, project)
                estimates[tag] = draws(y[test], s, scores, ref[tag])
                counts[tag] = len(test)
    result = dict(paired_draws=N_BOOT, panels=panels(estimates, counts), replay=replay)
    for path, expected in paths.items():
        require(path, expected)
    require(Path(__file__), source)
    receipt = dict(results=store(LOCAL / 'aprobe.json', result), script=source, inputs=MANIFEST,
                   files={str(p.relative_to(LOCAL)): h for p, h in paths.items()})
    print('A2 and layer probes', receipt['results'], 'receipt',
          store(LOCAL / 'aprobe.sha.json', receipt))


if __name__ == '__main__':
    run()
