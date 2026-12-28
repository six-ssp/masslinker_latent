"""Explicit post-hoc cohort of frozen encoders. No backbone training or outcome inputs."""
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from reports.phase0_baseline_20261226.fm2_triplet_v22.src import export as original
from reports.phase0_baseline_20261226.fm2_triplet_v22.src.review import audit, load, t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'private/stage2'
PHYSICS = 'adcbcaa792990c7f5b27cf18adc327ab0881bca28486a0f8cf17e284e6f44459'
PREVIOUS_EXPORT = 'd4e24e854bb3060d81e99c36950b949676bb0cd79ae3484a2e5a291a898c43d6'
PREVIOUS, sha = original.PREVIOUS, t.sha
REQUEST = ('T2_pure_softplus_triplet', 'T3_triplet_plus_band_mim', 'T5_infonce_pos_proj_ctrl')
NAMES = ('B6',) + tuple(v[:2]+s for v in REQUEST for s in ('_full', '_proj'))


def confirm():
    receipt, rows, _ = audit(PHYSICS)
    if receipt['entries'] != t.archived():
        raise ValueError('unexpected original candidates')
    entries = [t.entry(r) for r in rows if r['config']['name'] in REQUEST]
    if ([x['name'] for x in entries] != list(REQUEST)
            or [x['epoch'] for x in entries] != [38, 36, 31]):
        raise ValueError('not the authorised frozen checkpoints')
    t.check(original.ROOT/'export.json', PREVIOUS_EXPORT)
    t.check(original.HISTORY/'run/frozen.json', PREVIOUS)
    return entries


def arrays(folder):
    seven = folder.name == 'seven'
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

    return sign, init, n, raw, inputs


@torch.inference_mode()
def encode(model, area, sign, files, device='cuda', batch=128):
    if (area.shape != (len(sign), 8192) or not np.isin(sign, [-1, 1]).all()
            or not np.isfinite(area).all() or (area < 0).any() or (area.max(1) <= 0).any()):
        raise ValueError('physical inputs')
    model.eval().requires_grad_(False)
    tmp = [p.with_suffix('.partial') for p in files]
    views = [np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(len(area), d))
             for path, d in zip(tmp, (65536, 2048), strict=True)]
    for start in range(0, len(area), batch):
        q = slice(start, start+batch)
        x = torch.as_tensor(np.log1p(area[q]).astype('f'), device=device)
        s = torch.as_tensor((sign[q] > 0).astype('int64'), device=device)
        with original.autocast(device):
            z = model(x, s)
            # Keep actual per-token coordinates. Center and normalize using M1
            # within each fit, never subtract a test-study or inference-batch mean.
            projected = model.project(z)
        for view, value in zip(views, (z.flatten(1), projected), strict=True):
            a = value.float().cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError('nonfinite latent')
            view[q] = a
    for v in views:
        v.flush()
    del views
    for part, dest in zip(tmp, files, strict=True):
        if dest.exists():
            t.check(dest, sha(part))
            part.unlink()
        else:
            part.replace(dest)
    return [sha(p) for p in files]


def copy_b6(tag):
    name = 'B6_from_A1'
    src = original.ROOT/name/tag
    dest = OUT/'B6'/tag
    digest = load(original.ROOT/'export.json')['index'][name][tag]
    t.check(src/'features.json', digest)
    pins = load(src/'features.json')['outputs']
    for k, expected in pins.items():
        t.check(src/k, expected)
        if not (dest/k).exists():
            shutil.copyfile(src/k, dest/(k+'.part'))
            (dest/(k+'.part')).replace(dest/k)
        t.check(dest/k, expected)
    return t.lock_json(dest/'features.json', dict(source=digest, outputs=pins))


def run():
    os.umask(0o077)
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT/'export.json').exists():
        raise FileExistsError('frozen inputs already exported')
    items = confirm()
    plan = dict(source=PHYSICS, existing=PREVIOUS_EXPORT, posthoc=items, script=sha(Path(__file__)))
    key = t.lock_json(OUT/'protocol.json', plan)
    tags = original.PANELS
    index = {name: {} for name in NAMES}
    for name in index:
        for tag in tags:
            (OUT/name/tag).mkdir(parents=True, exist_ok=True)
    for tag in tags:
        index['B6'][tag] = copy_b6(tag)
    graphs, _ = t.dual.dictionary(t.v2_stage0.SCHEMA)
    with t.single_gpu(ROOT):
        torch.cuda.set_per_process_memory_fraction(20*2**30 / torch.cuda.get_device_properties(0).total_memory)
        for item in items:
            name = item['name']
            source = t.BASE/name
            config = t.Config(**load(source/'result.json')['config'])
            net = t.build(config, graphs).cuda()
            for tag in tags:
                pair = [name[:2]+s for s in ('_full','_proj')]
                paths = [OUT/n/tag for n in pair]
                if all((p/'features.json').exists() for p in paths):
                    for n, p in zip(pair, paths):
                        manifest = load(p/'features.json')
                        if manifest['protocol'] != key:
                            raise ValueError('inconsistent resume')
                        for f, digest in manifest['outputs'].items():
                            t.check(p/f, digest)
                        index[n][tag] = sha(p/'features.json')
                    continue
                sign, init, cut, real, inputs = arrays(original.HISTORY/tag)
                outputs = {n: {} for n in pair}
                for role, group in [('initial', {init: next(iter(real.values()))[:cut]}), ('best', real)]:
                    path = source/(role+'.pt')
                    t.check(path, item['initial' if role == 'initial' else 'sha256'])
                    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
                    for f, x in group.items():
                        ids = encode(net['encoder'], x, sign[:len(x)], [p/f for p in paths])
                        for n, stamp in zip(pair, ids):
                            outputs[n][f] = stamp
                for n, p in zip(pair, paths):
                    rec = dict(protocol=key, name=n, inputs=inputs, outputs=outputs[n])
                    index[n][tag] = t.lock_json(p/'features.json', rec)
                print('exported', name, tag, flush=True)
                del real
            del net
    if items != confirm() or sha(Path(__file__)) != plan['script']:
        raise ValueError('export drift')
    print('sealed', t.lock_json(OUT/'export.json', dict(protocol=key, index=index)))


if __name__ == '__main__':
    run()
