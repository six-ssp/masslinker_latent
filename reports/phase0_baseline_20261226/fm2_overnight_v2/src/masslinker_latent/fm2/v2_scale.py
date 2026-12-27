"""Study-count scaling, invoked by the branch-B runner under its GPU lock.

The selection rule uses training registry counts only. Resampling keeps complete
studies. All three runs use the sealed architecture and the same epoch count.
"""
from dataclasses import replace
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from . import dual, v2_pretrain as ssl
from .pack import sha
from .pretrain import save
from .unlabelled import Pool, RECEIPT, SEED, group_indices
from .v2_plan import Config
from .v2_stage0 import check, load


def _exposure(data, study):
    """Approximate sampler exposure before queue rounding and batch padding."""
    ids = np.flatnonzero(data.study == study)
    units, support, used = [], [], set()
    for registry in (data.cross, data.assay):
        pairs = [(i, j) for i, j in registry if data.study[i] == study]
        donors = {}
        for i, j in pairs:
            if data.study[j] != study:
                raise ValueError('nonlocal pairing')
            donors.setdefault((data.group[i], data.group[j]), set()).add(data.person[i])
            used.update([i, j])
        units.append(len(pairs))
        support.append(any(len(ds) > 1 for ds in donors.values()))
    total = sum(units) + (len(ids)-len(used)+1)//2
    return len(ids), [data.pol[ids].mean(), units[0]/total, units[1]/total], support


def nested(data):
    """Lock whole-study subsets from the 16-study registry.

    Prefer one (then two) studies per injection-count quartile. Both types of
    pairs must support within-protocol negatives. Minimize squared deviation in
    positive polarity, cross-polarity and cross-assay fractions from the full
    sqrt(n)-weighted sampler. The seeded order breaks size and score ties.
    """
    sites = np.unique(data.study)
    if len(sites) != 16:
        raise ValueError('expected 16 training studies')
    sites = np.random.default_rng(SEED).permutation(sites)
    size, rates, usable = map(np.asarray, zip(*(_exposure(data, i) for i in sites)))
    quartile = size.argsort(kind='stable').argsort()//4
    weights = np.sqrt(size)
    full = np.average(rates, weights=weights, axis=0)
    fixed = []
    design = {}
    for k in (4, 8, 16):
        candidates = []
        for add in combinations([i for i in range(16) if i not in fixed], k-len(fixed)):
            idx = fixed + list(add)
            if not usable[idx].any(axis=0).all():
                continue
            imbalance = np.abs(np.bincount(quartile[idx], minlength=4)-k//4).sum()
            rates_k = np.average(rates[idx], weights=weights[idx], axis=0)
            candidates.append((imbalance, np.square(rates_k-full).sum(), idx))
        if not candidates:
            raise ValueError('no nested set with both viable pair protocols')
        fixed = min(candidates)[2]
        design[k] = sorted(sites[fixed].tolist())
    return design


def subset(data, studies):
    """Copy the original log areas exactly and re-index all technical relations."""
    rows = np.flatnonzero(np.isin(data.study, studies))
    if set(data.study[rows]) != set(studies) or not len(rows):
        raise ValueError('missing study')
    new = np.full(data.n, -1, dtype=np.int64)
    new[rows] = np.arange(len(rows))

    def reindex(ix):
        indices = new[ix]
        if (indices < 0).any():
            raise ValueError('incomplete study relation')
        return indices

    def pairs(registry):
        ix = np.asarray(registry, dtype=np.int64).reshape(-1, 2)
        if not np.array_equal(new[ix[:, 0]] >= 0, new[ix[:, 1]] >= 0):
            raise ValueError('nonlocal pairing')
        return list(map(tuple, reindex(ix[new[ix[:, 0]] >= 0]).tolist()))

    # Pool.__init__ accepts untransformed areas. Avoid an expm1/log1p round trip.
    out = Pool.__new__(Pool)
    out.n = len(rows)
    out.study, out.group, out.person, out.pol = (
        a[rows] for a in (data.study, data.group, data.person, data.pol))
    out.log = data.log[rows]
    out.groups = group_indices(out.group)
    out.cross, out.assay = pairs(data.cross), pairs(data.assay)
    out.mismatch = reindex(data.mismatch[rows])
    out.retrieval = [reindex(x) for x in data.retrieval if new[x[0, 0]] >= 0]
    return out


def _final(folder, record):
    """Seal a plain state dict from the last epoch, independently of early peaks."""
    resume = folder/'resume.pt'
    path = folder/'final.pt'
    check(folder/'epochs.json', record['history_sha'])
    history = json.loads((folder/'epochs.json').read_text())
    state = torch.load(resume, weights_only=True, map_location='cpu')
    if (not state['record'] or any(record[k] != v for k, v in state['record'].items())
            or state['history'] != history or history[-1]['epoch'] != record['config']['epochs']):
        raise ValueError('incomplete or inconsistent last epoch')
    if not path.exists():
        save(path, state['ema'])
        path.chmod(0o400)
    weights = torch.load(path, weights_only=True, map_location='cpu')
    if weights.keys() != state['ema'].keys() or any(
            not torch.equal(weights[k], v) for k, v in state['ema'].items()):
        raise ValueError('last EMA mismatch')
    return history[-1], sha(path)


def scale():
    """Run only on branch B, inside the caller's single_gpu(ROOT) context."""
    top_path = ssl.PRIVATE/'top.json'
    top = json.loads(top_path.read_text())
    source = Config(**top['scaling_design'])
    reference = ssl.BASE/source.name/'result.json'
    check(reference, top['results'][source.name])
    original = json.loads(reference.read_text())
    if (original['config'] != top['scaling_design'] or original['corpus'] != RECEIPT
            or original['pins'] != ssl.pins()):
        raise ValueError('scale design drift')
    root = ssl.PRIVATE/'scale'
    root.mkdir(exist_ok=True)
    train, val, graphs = load()
    design = nested(train)
    locked = dict(top=sha(top_path), config=top['scaling_design'], seed=SEED,
                  corpus=RECEIPT, code=sha(Path(__file__)),
                  sites={str(k): v for k, v in design.items()})
    protocol = ssl.lock_json(root/'protocol.json', locked)
    rows = []
    for count, sites in design.items():
        cfg = replace(source, name=f'scale_{count:02d}')
        data = subset(train, sites)
        ix = np.flatnonzero(np.isin(train.study, sites)).astype('<i8')
        data.prepare('cuda')
        data.targets = dual.columns(data.log)
        record = ssl.train_one(root, cfg, data, val, graphs)
        if record['injections'] != data.n or record['studies'] != count:
            raise ValueError('scale exposure drift')
        folder = root/cfg.name
        final, final_sha = _final(folder, record)
        if not all(record['unique_pairs']):
            raise ValueError('sampler omitted a pair protocol')
        steps = record['steps_per_epoch']
        rows.append(dict(name=cfg.name, studies=count, injections=data.n, positives=int(data.pol.sum()),
                         row_order_sha=hashlib.sha256(ix.tobytes()).hexdigest(),
                         registered_pairs=[len(data.cross), len(data.assay)],
                         unique_pairs=record['unique_pairs'], steps_per_epoch=steps,
                         epochs=cfg.epochs, steps=steps*cfg.epochs, initial=record['initial'],
                         final=final, best=record['best'], peak=record['peak'], final_sha=final_sha,
                         result_sha=sha(folder/'result.json'), best_sha=record['best_sha']))
        print('scale', count, data.n, steps*cfg.epochs, final['mrr_full'], final['r2_true'],
              final_sha, flush=True)
        del data
    check(top_path, locked['top'])
    check(Path(__file__), locked['code'])
    report = dict(protocol=protocol, source=source.name, rows=rows)
    digest = ssl.lock_json(root/'summary.json', report)
    print('scaling sealed', digest, flush=True)
    return report
