"""Secondary diagnostic on the exact 384 x 256 readout, never used to reselect."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import dual
from .audit import ci
from .frozen import locked
from .pretrain import autocast, single_gpu
from .unlabelled import dataset, ranks


def summarize(rr, sizes, seed=20261227):
    if sum(sizes) != len(rr):
        raise ValueError('query mismatch')
    cells = np.split(np.arange(len(rr)), np.cumsum(sizes)[:-1])
    rng = np.random.default_rng(seed)
    x = np.column_stack((rr, rr[:, 2]-rr[:, 1], rr[:, 2]-rr[:, 0]))
    draws = np.concatenate([x[np.concatenate(
        [rng.choice(ids, (100, len(ids))) for ids in cells], 1)].mean(1) for _ in range(50)])
    return dict(summary=np.column_stack((x.mean(0), ci(draws))).tolist(),
                studies=[x[ids].mean(0).tolist() for ids in cells])


@torch.inference_mode()
def validate(run, schema, corpus):
    info = locked(run)
    guard = single_gpu(run)
    _, val = dataset(corpus)
    m = dual.Dual(dual.dictionary(schema)[0]).cuda().eval()
    sizes = [len(ids) for ids in val.retrieval]
    raw = dual.columns(val.log.cuda())[:, :, :2].flatten(1).cpu().numpy()
    rr = [np.concatenate([ranks(ids, raw) for ids in val.retrieval])]
    for name in ('initial.pt', info['file']):
        m.load_state_dict(torch.load(run/name, map_location='cpu', weights_only=True))
        scores = []
        for pairs in val.retrieval:
            ids = pairs.flatten()
            x = val.log[ids].cuda()
            pol = torch.as_tensor(val.pol[ids], device='cuda')
            with autocast('cuda'):
                y = np.concatenate([m(a, b).flatten(1).float().cpu().numpy() for a, b in
                                    zip(x.split(96), pol.split(96), strict=True)])
            scores.append(ranks(np.arange(len(ids)).reshape(-1, 2), y))
        rr.append(np.concatenate(scores))
    guard.close()
    return summarize(np.stack(rr, 1), sizes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'schema', 'corpus'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.run, a.schema, a.corpus)))
