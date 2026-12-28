"""M6 frozen positional inputs. No identifiers, risk scores or labels enter a prompt.

Run as a module from the project root with CUDA_VISIBLE_DEVICES empty.
Only the current training split supplies Ridge supervision. Assessment targets
are saved separately after the fold-local semantic targets have been sealed.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np

from masslinker_latent.fm2 import eval_seven as seven, eval_spain as spain
from masslinker_latent.fm.evaluation.readout_v2 import source_fit


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'private/inputs'
BASE = ROOT.parent
EXPORT = '193845ad94d23c23682599af2f0740d20fe85d8691d82a6ec8eabeb8dbe3ef7d'
SCHEMA = '469d76f65d776c767d75e9f1a6993e1273806aa5a0b1f8fab7124068f0becc4a'
HOLD = '226b0e4ea3620450a2ae87758f899a5bdafb28307d7084014a63bb381bf2efcd'
PEOPLE = '2d8225c49bf72e7ae61413cee717e200f97d656324e6e53dc3cf4bbadd5683c2'
FOLDS = {'lung': (0, 1, 2), 'pancreas': (3, 4, 7), 'kidney': (5, 6), 'all': (7, 8)}
SEED = 261228


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path, expected):
    require(sha(path) == expected, f'digest mismatch {path.name}')
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.part')
    with tmp.open('wb') as f:
        if path.suffix == '.npz':
            np.savez(f, **value)
        elif path.suffix == '.npy':
            np.save(f, value, allow_pickle=False)
        else:
            f.write((json.dumps(value, allow_nan=False, sort_keys=True)+'\n').encode())
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        require(sha(path) == sha(tmp), 'refuse replacement of existing artifact')
        tmp.unlink()
    else:
        tmp.replace(path)
        os.chmod(path, 0o400)
    return sha(path)


def frozen():
    root = BASE/'fm2_audit_t235/private/stage2'
    index = read(root/'export.json', EXPORT)
    plan = read(root/'protocol.json', index['protocol'])
    entry, = [e for e in plan['posthoc'] if e['name'] == 'T2_pure_softplus_triplet']
    folder = BASE/'fm2_triplet_v22/private/stage1'/entry['name']
    require(entry['epoch'] == 38 and sha(folder/'best.pt') == entry['sha256']
            and sha(folder/'initial.pt') == entry['initial'], 'T2 checkpoint')
    source = {}
    for panel, n, pair in [('seven', 794, ('pretrained.npy', 'epoch0.npy')),
                           ('spain', 80, ('z_real.npy', 'z_epoch0.npy'))]:
        sub = root/'T2_full'/panel
        h = read(sub/'features.json', index['index']['T2_full'][panel])
        require(h['name'] == 'T2_full' and h['protocol'] == index['protocol'], 'wrong export')
        for name, expected in h['inputs'].items():
            require(sha(BASE/'fm2_pretrain_v1'/panel/name) == expected, 'area export')
        for tag, name in zip(('real', 'epoch0'), pair, strict=True):
            require(sha(sub/name) == h['outputs'][name], 'latent export')
            x = np.load(sub/name, mmap_mode='r', allow_pickle=False)
            require(x.ndim == 2 and x.shape[1] == 65536 and len(x) >= n and x.dtype == np.float32,
                    'latent layout')
            source.setdefault(tag, []).append(x[:n].reshape(n, 512, 128))
    return source, dict(export=EXPORT, checkpoint=entry['sha256'], epoch0=entry['initial'],
                        epoch=38, schema=SCHEMA)


def permutation(study, person, seed=SEED):
    rng = np.random.default_rng(seed)
    result = np.empty(len(study), dtype=np.int64)
    for s in np.unique(study):
        ix = np.flatnonzero(study == s)
        require(len(np.unique(person[ix])) == len(ix) and len(ix) >= 2, 'ambiguous donor identity')
        cycle = rng.permutation(ix)
        result[cycle] = np.roll(cycle, 1)
    require(np.array_equal(np.sort(result), np.arange(len(result)))
            and (study[result] == study).all() and (person[result] != person).all(), 'invalid donor swap')
    return result


def metadata(roster, es):
    """Technical grouping keys are used in memory only to exclude self references."""
    reports = BASE.parent
    dev = read(BASE/'full7_v1/encoded/verified.json', spain.ENCODED)
    require(hashlib.sha256(''.join(roster.ids).encode()).hexdigest() == dev['order_sha256'],
            'changed acquisition order')
    seven_rows = read(reports/'study_direction_pathways_20261205/来源核验.json', PEOPLE)['rows']
    keys = {r['sha']: r['subject'] for r in seven_rows}
    hr = reports/'locked_pathway_20261226/holdout'
    lock = read(hr/'verification.json', HOLD)['inputs']
    keys.update({r['positive']: r['registry'] for r in read(hr/'identity.json', lock['identity.json'])['rows']})
    private = BASE/'m5_spain_v1/private'
    lock = spain.read(private/'intake.json', spain.INTAKE)['pins']
    files = spain.read(private/'inputs.json', lock['inputs.json'])
    listing = spain.read(BASE/'m5_candidates_v1/massive/files_MSV000092213.json', spain.INVENTORY)
    visits = spain.amended_records(listing)[0]['POLAR']
    codes = {path: code for code, (_, path, _) in visits.items()}
    people = np.asarray([keys[k] for k in roster.ids] + [codes[files[k]['locator']] for k in es['POLAR']])
    require(len(people) == 874 and all(str(k).strip() not in ('', 'None') for k in people), 'group keys')
    study = np.array([seven.STUDIES.index(s) for s in roster.site] + [8]*80, dtype=np.int64)
    refs = np.empty((len(people), 10), dtype=np.int64)
    for ix, panels in zip(roster.groups, roster.refs, strict=True):
        refs[ix] = ix[panels[0]]
    refs[794:] = spain.refs(es['POLAR'])[0]+794
    require((study[refs] == study[:, None]).all() and (people[refs] != people[:, None]).all()
            and (np.diff(np.sort(refs, axis=1), axis=1) > 0).all(), 'reference leakage')
    with np.load(BASE/'fm2_pretrain_v1/seven/export.npz', allow_pickle=False) as z:
        sign = z['polarity'][:794]
    sign = np.r_[sign, np.load(BASE/'fm2_pretrain_v1/spain/polarity.npy', allow_pickle=False)[:80]]
    require(np.array_equal(sign, np.where(np.isin(study, (5, 6)), -1, 1)), 'polarity mismatch')
    return dict(study=study, refs=refs, swap=permutation(study, people),
                medium=np.where(np.isin(study, (0, 3, 4, 5, 8)), 'serum', 'plasma'),
                polarity=np.where(sign == 1, 'positive', 'negative'))


def center(x, refs):
    require(refs.shape == (len(x), 10) and refs.min() >= 0 and refs.max() < len(x)
            and not np.any(refs == np.arange(len(x))[:, None])
            and (np.diff(np.sort(refs, axis=1), axis=1) > 0).all(), 'reference assignment')
    out = np.empty_like(x)
    for i in range(0, len(x), 32):
        sl = slice(i, i+32)
        out[sl] = x[sl]-x[refs[sl]].mean(1, dtype=np.float64)
    require(np.isfinite(out).all(), 'nonfinite centered latent')
    return out


def setup():
    os.umask(0o077)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    OUT.mkdir(mode=0o700, exist_ok=True, parents=True)
    require(not (OUT/'manifest.json').exists(), 'already sealed')
    schema = read(ROOT.parents[2]/'assets/schema.json', SCHEMA)
    names = np.asarray(schema['pathways'])
    require(len(np.unique(names)) == 256 and np.char.startswith(names, 'hsa').all(), 'pathway order')
    roster = seven.load_roster(BASE)
    es = spain.baseline(BASE)
    source, pins = frozen()
    meta = metadata(roster, es)
    files = {'meta.npz': save(OUT/'meta.npz', meta)}
    for name in ('real', 'epoch0'):
        z = np.concatenate(source[name])
        files[name+'.npy'] = save(OUT/(name+'.npy'), center(z, meta['refs']))
        print('sealed', name, files[name+'.npy'], flush=True)
    return files, pins, meta, np.concatenate(source['real']), names, roster, es


def effects(centered, coefficient, scale, n_paths=256):
    """Exact one-token occlusion after 10-panel centering and before unit norm.

    Setting a centered token to zero replaces that token by its own reference
    mean. The affine offset cancels. Keep the full band stream in both norms.
    """
    x = np.asarray(centered, dtype=np.float64)
    w = np.asarray(coefficient, dtype=np.float64).reshape(x.shape[1:])
    dot = np.einsum('ntd,td->nt', x, w)
    energy = np.einsum('ntd,ntd->nt', x, x)
    numerator, total = dot.sum(1, keepdims=True), energy.sum(1, keepdims=True)
    rest = total-energy[:, :n_paths]
    require(scale > 0 and np.isfinite(total).all() and np.all(rest > 1.e-10), 'degenerate occlusion')
    change = numerator/np.sqrt(total)-(numerator-dot[:, :n_paths])/np.sqrt(rest)
    return change/scale


def semantics(raw, centered, site, fit, query, fit_y, names):
    """A held study's labels never reach the teacher, including for SFT rows."""
    require(len(fit) == len(fit_y) and len(query) and not np.isin(site[fit], site[query]).any(),
            'teacher study overlap or missing labels')
    x = raw.reshape(len(raw), -1)
    model = source_fit((x[fit],), fit_y, site[fit], len(fit), 1.)
    scores = effects(centered[query], model.coefficient, model.sd, len(names))
    require(np.isfinite(scores).all(), 'invalid pathway changes')
    # Stable tie-breaking follows the static pathway dictionary order.
    return names[np.argsort(-np.abs(scores), axis=1, kind='stable')[:, :3]]


def fold(name, study):
    test = np.flatnonzero(np.isin(study, FOLDS[name]))
    train = np.flatnonzero((study < 7) & ~np.isin(study, FOLDS[name]))
    require(not np.isin(study[train], study[test]).any() and len(train) > 0, 'fold isolation')
    return train, test


def targets(name, study, train_y, raw, centered, names):
    train, test = fold(name, study)
    require(len(train_y) == len(train) and set(train_y) == {0, 1}, 'training label scope')
    top = np.full((len(study), 3), '', dtype=names.dtype)
    for s in np.unique(study[train]):
        take = study[train] != s
        fit, held = train[take], train[~take]
        top[held] = semantics(raw, centered, study, fit, held, train_y[take], names)
    top[test] = semantics(raw, centered, study, train, test, train_y, names)
    active = top[np.r_[train, test]]
    require((active != '').all() and all(len(set(t)) == 3 for t in active), 'semantic targets')
    return dict(train=train, test=test, top3=top, train_y=train_y)


def ordered(rows, labels):
    return np.array([labels[i] for i in rows], dtype=np.int64)


def run():
    files, pins, meta, raw, names, roster, es = setup()
    study = meta['study']
    centered = np.load(OUT/'real.npy', mmap_mode='r', allow_pickle=False)
    for name in FOLDS:
        train, test = fold(name, study)
        train_y = ordered(train, seven.labels(BASE, roster, train))
        data = targets(name, study, train_y, raw, centered, names)
        files[name+'.npz'] = save(OUT/(name+'.npz'), data)
        record = dict(fold=name, n_train=len(train), n_test=len(test), pins=pins,
                      files={f: files[f] for f in ('real.npy', 'epoch0.npy', 'meta.npz', name+'.npz')})
        files[name+'.json'] = save(OUT/(name+'.json'), record)
        print('fold', name, len(train), len(test), files[name+'.npz'], flush=True)
    # Evaluation-only table. No SFT function receives this array. Reuse only
    # the previously released Spanish visit mapping, never the blind outcome seal.
    idx = np.arange(693)
    hz = np.arange(693, 794)
    y = np.concatenate([ordered(idx, seven.labels(BASE, roster, idx)),
                        ordered(hz, seven.labels(BASE, roster, hz, hz=True)),
                        spain.known_labels(BASE, es)['POLAR']]).astype(np.int64)
    require(y.shape == (874,) and [int(y[i:j].sum()) for i, j in ((0, 693), (693, 794), (794, 874))]
            == [375, 50, 47], 'scoring labels')
    files['labels.npy'] = save(OUT/'labels.npy', y)
    for name in FOLDS:
        with np.load(OUT/(name+'.npz'), allow_pickle=False) as f:
            np.testing.assert_array_equal(y[f['train']], f['train_y'])
    require(all(sha(OUT/k) == v for k, v in files.items()), 'input drift')
    stamp = save(OUT/'manifest.json', dict(files=files, pins=pins, seed=SEED, panel=0,
                                          refs=10, script=sha(Path(__file__)), n=874))
    print('sealed inputs', stamp, flush=True)


if __name__ == '__main__':
    run()
