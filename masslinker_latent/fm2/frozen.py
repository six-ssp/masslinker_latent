"""Label-free feature export only after epoch 30 and physical checkpoint selection."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import dual
from .pack import sha
from .pretrain import autocast, code_pins, single_gpu, choose
from .unlabelled import EPOCHS, RECEIPT


def locked(run):
    frozen = json.loads((run/'frozen.json').read_text())
    if (frozen['corpus'] != RECEIPT or frozen['code'] != code_pins() or frozen['schema'] != dual.SCHEMA_SHA
            or sha(run/'events.jsonl') != frozen['events'] or sha(run/'initial.pt') != frozen['initial']
            or frozen['file'] != 'best_%02d.pt' % frozen['epoch']
            or sha(run/frozen['file']) != frozen['model']):
        raise ValueError('freeze receipt')
    events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
    epochs = {r['epoch']: r for r in events if r['event'] == 'epoch'}
    if set(epochs) != set(range(0, EPOCHS+1)):
        raise ValueError('incomplete run')
    scores = {k: choose(v['mrr'], v['r2'], v['shuffled']) for k, v in epochs.items() if k}
    if max(scores, key=scores.get) != frozen['epoch'] or max(scores.values()) != frozen['score']:
        raise ValueError('selection mismatch')
    return frozen


@torch.inference_mode()
def encode(model, area, sign, path, batch=128, device='cuda'):
    if (not np.isin(sign, [-1, 1]).all() or sign.ndim != 1 or area.shape != (len(sign), 8192)
            or not np.isfinite(area).all() or (area < 0).any() or not (area.max(1) > 0).all()):
        raise ValueError('unexpected physical input')
    temp = path.with_suffix('.partial')
    z = np.lib.format.open_memmap(temp, mode='w+', shape=(len(area), 384*model.pos.shape[-1]),
                                  dtype='float32')
    model.eval().requires_grad_(False)
    for start in range(0, len(area), batch):
        k = slice(start, start+batch)
        x = torch.as_tensor(np.log1p(area[k]).astype('f'), device=device)
        pol = torch.as_tensor((sign[k] > 0).astype('int64'), device=device)
        with autocast(device):
            y = model(x, pol).flatten(1).float().cpu().numpy()
        if not np.isfinite(y).all():
            raise ValueError('nonfinite latent')
        z[k] = y
    z.flush()
    del z
    temp.replace(path)
    return sha(path)


def panel(folder, run, model, frozen):
    seven = folder.name == 'seven'
    outputs = {}
    if seven:
        paths = [folder/'export.npz']
        with np.load(paths[0], allow_pickle=False) as data:
            area, sign = data['area'], data['polarity']
        if len(area) < 794:
            raise ValueError('missing main samples')
        raw = {'pretrained.npy': area}
    else:
        pieces = ['real', 'swap0', 'swap1', 'swap2']
        paths = [folder/(p+'.npy') for p in ['polarity', *pieces]]
        sign = np.load(paths[0], allow_pickle=False)
        if not (sign == 1).all() or len(sign) != {'spain': 161, 'breast': 348}[folder.name]:
            raise ValueError('positive roster')
        raw = {'z_'+p+'.npy': np.load(q, allow_pickle=False) for p, q in zip(pieces, paths[1:])}
        area = raw['z_real.npy']
        if not all(np.array_equal(area > 0, v > 0) for v in raw.values()):
            raise ValueError('swapped visibility')
    inputs = {p.name: sha(p) for p in paths}
    if seven and inputs['export.npz'] != '4283edc112a7584456d93abd02a3c737a7243f438dc587b3a347ab201cd04d37':
        raise ValueError('main unlabeled export changed')
    init = 'epoch0.npy' if seven else 'z_epoch0.npy'
    n = 794 if seven else len(sign)
    model.load_state_dict(torch.load(run/'initial.pt', weights_only=True, map_location='cpu'))
    outputs[init] = encode(model, area[:n], sign[:n], folder/init)
    model.load_state_dict(torch.load(run/frozen['file'], weights_only=True, map_location='cpu'))
    for name, values in raw.items():
        outputs[name] = encode(model, values, sign, folder/name)
    if inputs != {p.name: sha(p) for p in paths} or locked(run) != frozen:
        raise ValueError('mutated inputs')
    result = dict(frozen=sha(run/'frozen.json'), outputs=outputs, inputs=inputs)
    with (folder/'export_receipt.json').open('x') as f:
        print(json.dumps(result, sort_keys=True), file=f)
    print(folder.name, len(area), 'exported', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('schema', type=Path)
    p.add_argument('panels', nargs='+', choices=('breast', 'seven', 'spain'))
    args = p.parse_args()
    os.umask(0o077)
    run = args.directory/'run'
    info = locked(run)
    guard = single_gpu(run)
    net = dual.Dual(dual.dictionary(args.schema)[0]).cuda()
    for name in args.panels:
        panel(args.directory/name, run, net, info)
    guard.close()
