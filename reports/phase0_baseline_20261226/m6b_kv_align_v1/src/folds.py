"""M6b fixed-source dual PCA, CPU only.

Input matrices already subtract the mean of the pinned ten other specimens
from the same study. No labels, held-out scans or epoch-38 PCA directions
enter the epoch-0 transform. Clinical labels here belong to training only.
"""
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm2 import eval_seven as seven
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import inputs as old

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'private/folds'
SOURCE = old.OUT
MANIFEST = '9f4db1afc4ba746c6dc4fb61f09ec03ee28020f715656bea9c3c5c36969a9d24'
TAGS = ('lung1', 'lung2', 'lung3', 'pan1', 'pan2', 'hz', 'es', 'all')
SIZES = seven.COUNTS + (80,)
require = old.require


def source_inputs():
    info = old.read(SOURCE/'manifest.json', MANIFEST)
    require(info['pins']['epoch'] == 38 and info['panel'] == 0 and info['refs'] == 10,
            'frozen M6 panel required')
    for key in ('real.npy', 'epoch0.npy', 'all.npz', 'meta.npz'):
        seven.pin(SOURCE/key, info['files'][key])
    with np.load(SOURCE/'meta.npz', allow_pickle=False) as meta:
        study, refs, swap = (meta[key] for key in ('study', 'refs', 'swap'))
    with np.load(SOURCE/'all.npz', allow_pickle=False) as f:
        np.testing.assert_array_equal(f['train'], np.arange(693))
        labels = f['train_y']
    np.testing.assert_array_equal(np.bincount(study), SIZES)
    require((study[:693] < 7).all() and (study[693:794] == 7).all() and
            (study[794:] == 8).all(), 'external cohort in training bank')
    require((study[refs] == study[:, None]).all() and (study[swap] == study).all()
            and not np.any(refs == np.arange(len(study))[:, None])
            and not np.any(swap == np.arange(len(study)))
            and (np.diff(np.sort(refs), axis=1) > 0).all()
            and len(np.unique(swap)) == len(study), 'invalid donor or reference')
    arrays = {k: np.load(SOURCE/(k+'.npy'), allow_pickle=False, mmap_mode='r')
              for k in ('real', 'epoch0')}
    require(all(z.shape == (874, 512, 128) and z.dtype == np.float32 for z in arrays.values()),
            'expected frozen [512,128] tensors')
    return study, refs, swap, labels, arrays


def rows(tag, study, roster):
    """Recover full roster 0 for the five LODO folds and build both transfers."""
    if tag not in TAGS:
        raise ValueError('unknown split')
    index = TAGS.index(tag)
    if index < 5:
        train, _, main = roster.folds[0, index, 2]
        test = np.flatnonzero(study == index)
        require(set(train) == set(np.flatnonzero((study < 5) & (study != index)))
                and set(test) == set(roster.groups[index]), 'changed full roster')
    elif tag in ('hz', 'es'):
        lung, pancreas = np.flatnonzero(study < 3), np.flatnonzero(np.isin(study, [3, 4]))
        primary, other = (pancreas, lung) if tag == 'hz' else (lung, pancreas)
        train, main = np.r_[primary, other], len(primary)
        test = np.flatnonzero(study == (7 if tag == 'hz' else 8))
    else:
        train, test, main = np.arange(693), np.arange(693, 874), 693
    require(not np.isin(study[train], study[test]).any() and train.max() < 693
            and len(np.unique(train)) == len(train) and 0 < main <= len(train),
            'incomplete or overlapping fold')
    return train, test, main


def compress(x, train, slots=4):
    """Use train-only left singular vectors on [position, train × channel].

    The two halves never share a basis. Orient a component by its largest
    loading, order by descending singular value, retain all channels. Standardize
    each projected coefficient on training rows before transforming held rows.
    """
    z = np.asarray(x)
    require(z.ndim == 3 and z.shape[1] % 2 == 0 and 0 < slots <= z.shape[1]//2
            and len(train) >= 2 and len(np.unique(train)) == len(train)
            and min(train) >= 0 and max(train) < len(z), 'invalid projection design')
    features, retention = [], []
    for zone in np.split(z, 2, axis=1):
        fit = zone[train].astype(np.float64)
        avg = fit.mean(0)
        fit -= avg
        a = fit.transpose(1, 0, 2).reshape(fit.shape[1], -1)
        eig, vec = np.linalg.eigh(a @ a.T)
        require(eig[0] >= -1.e-10 * eig[-1] and eig[-slots] > 0, 'rank deficient zone')
        retention.append(float(eig[-slots:].sum()/eig.sum()))
        w = vec[:, -slots:][:, ::-1].T.copy()
        w *= np.sign(w[np.arange(slots), np.argmax(np.abs(w), axis=1)])[:, None]
        y = w @ zone.astype(np.float64) - (w @ avg)[None, :, :]
        scale = y[train].std(axis=0)
        zscore = (y-y[train].mean(axis=0))/np.where(scale > 1.e-12, scale, 1.)
        features.append(zscore.astype(np.float32))
    result = np.concatenate(features, axis=1)
    require(np.isfinite(result).all(), 'nonfinite projected features')
    return result, retention


def run():
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    study, refs, swap, labels, arrays = source_inputs()
    roster = seven.load_roster(BASE.parent)
    details, pins = {}, {}
    # Deliver the first scheduled GPU folds first. All fit data are source rows.
    for tag in TAGS:
        train, test, main = rows(tag, study, roster)
        require(np.isin(refs[train], train).all() and np.isin(refs[test], test).all()
                and np.isin(swap[test], test).all(), 'reference or swap crossed split')
        data = dict(train=train, test=test, train_y=labels[train], swap=swap[test], main=main)
        stats = dict(train=len(train), test=len(test), primary=main)
        for key, x in arrays.items():
            data[key], stats[key] = compress(x, train)
        pins[tag] = old.save(OUT/(tag+'.npz'), data)
        details[tag] = stats
        print(tag, stats, pins[tag], flush=True)
    stamp = old.save(OUT/'manifest.json', dict(files=pins, stats=details, input=MANIFEST,
                                              script=old.sha(Path(__file__))))
    print('M6b projections sealed', stamp, flush=True)


if __name__ == '__main__':
    run()
