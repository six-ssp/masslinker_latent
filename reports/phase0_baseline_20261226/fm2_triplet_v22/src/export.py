"""One-time, unlabelled export of the signed roster and its own initial controls."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.pretrain import autocast

from . import train as t
from .review import audit, load

sha = t.sha
ROOT = t.PRIVATE/'stage2'
HISTORY = t.ROOT.parent/'fm2_pretrain_v1'
PREVIOUS = '5444af692f194219b429bd0674136243b40d56c30f59e932f3b7d57fb4012470'
PANELS = ('seven', 'breast', 'spain')


@torch.inference_mode()
def encode(model, area, sign, path, batch=128, device='cuda'):
    if (not np.isin(sign, [-1, 1]).all() or sign.ndim != 1 or area.shape != (len(sign), 8192)
            or not np.isfinite(area).all() or (area < 0).any() or not (area.max(1) > 0).all()):
        raise ValueError('unexpected physical input')
    temp = path.with_suffix('.partial')
    z = np.lib.format.open_memmap(temp, mode='w+', shape=(len(area), model.n_tokens*model.pos.shape[-1]),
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
    if path.exists():
        t.check(path, sha(temp))
        temp.unlink()
    else:
        temp.replace(path)
    return sha(path)


def panel(folder, run, net, out, entry, digest):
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

    prior = load(folder/'export_receipt.json')
    if prior['inputs'] != inputs or prior['frozen'] != PREVIOUS:
        raise ValueError('export source mismatch')
    pin = dict(entry=entry, receipt=digest, inputs=inputs, script=sha(Path(__file__)))
    receipt = out/'features.json'
    model = net['encoder']
    if receipt.exists():
        saved = load(receipt)
        if saved['pins'] != pin or set(saved['outputs']) != {init, *raw}:
            raise ValueError('existing export mismatch')
        for name, key in saved['outputs'].items():
            t.check(out/name, key)
    else:
        for weight, pieces in [('initial', {init: area[:n]}), ('best', raw)]:
            path = run/(weight+'.pt')
            t.check(path, entry['initial' if weight == 'initial' else 'sha256'])
            net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
            model.cuda()
            for name, values in pieces.items():
                outputs[name] = encode(model, values, sign[:len(values)], out/name)
        if inputs != {p.name: sha(p) for p in paths}:
            raise ValueError('export drift')
        t.write(receipt, dict(pins=pin, outputs=outputs), seal=True)
    print(entry['name'], folder.name, model.n_tokens, sha(receipt), flush=True)
    return sha(receipt)


def run(digest):
    os.umask(0o077)
    torch.set_num_threads(3)
    roster = audit(digest)[0]['entries']
    t.check(HISTORY/'run/frozen.json', PREVIOUS)
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'export.json').exists():
        raise FileExistsError('export already sealed')
    index = {}
    with t.single_gpu(t.ROOT):
        torch.cuda.set_per_process_memory_fraction(20*2**30 / torch.cuda.get_device_properties(0).total_memory)
        graphs, _ = t.dual.dictionary(t.v2_stage0.SCHEMA)
        for item in roster:
            old, name = item['source'] == 'overnight', item['name']
            source = (t.OLD/'stage1' if old else t.BASE)/name
            lib = t.v2_pretrain if old else t
            net = lib.build(lib.Config(**load(source/'result.json')['config']), graphs)
            index[name] = {}
            for tag in PANELS:
                out = ROOT/name/tag
                out.mkdir(exist_ok=True, parents=True)
                index[name][tag] = panel(HISTORY/tag, source, net, out, item, digest)
            del net
        if audit(digest)[0]['entries'] != roster:
            raise ValueError('changed roster')
        t.write(ROOT/'export.json', dict(receipt=digest, index=index), seal=True)
        print('export sealed', sha(ROOT/'export.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt', required=True)
    run(parser.parse_args().receipt)
