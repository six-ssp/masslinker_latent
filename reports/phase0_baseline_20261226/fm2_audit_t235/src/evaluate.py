"""Run each panel on the complete locked shortlist with fixed fold-only heads."""
import argparse
import os
from pathlib import Path
import time

from .export import OUT as ROOT, ROOT as STUDY_ROOT, t, NAMES, load, original

PANELS = original.PANELS
DIGEST = '193845ad94d23c23682599af2f0740d20fe85d8691d82a6ec8eabeb8dbe3ef7d'


def verify(exported, panel):
    t.check(ROOT/'export.json', exported)
    record = load(ROOT/'export.json')
    t.check(ROOT/'protocol.json', record['protocol'])
    if set(record['index']) != set(NAMES):
        raise ValueError('wrong candidates')
    for name in NAMES:
        for role in (('seven','spain') if panel == 'spain' else (panel,)):
            folder = ROOT/name/role
            t.check(folder/'features.json', record['index'][name][role])
            for k, digest in load(folder/'features.json')['outputs'].items():
                t.check(folder/k, digest)
    return list(NAMES)


def evaluate(panel, workers, exported=DIGEST):
    os.umask(0o077)
    if panel not in PANELS or os.getenv('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU evaluation only')
    names = verify(exported, panel)
    from . import seven, breast, spain
    method = {'seven': seven, 'breast': breast, 'spain': spain}[panel]
    def pins():
        return {name: t.sha(Path(__file__).with_name(name+'.py'))
                for name in [panel, 'evaluate', 'export']}
    locked = dict(exported=exported, names=names, code=pins(), panel=panel)
    before = t.lock_json(ROOT/(panel+'_plan.json'), locked)
    hashes = {}
    for name in names:
        out = ROOT/name/panel
        start = time.monotonic()
        path = out/'result.json'
        stamp = out/'evaluated.json'
        print('starting', panel, name, flush=True)
        if not stamp.exists():
            method.run(STUDY_ROOT.parent, out, workers=workers)
            if pins() != locked['code']:
                raise ValueError('evaluation drift')
            t.write(stamp, dict(before=before, result=t.sha(path)), seal=True)
        if load(stamp) != dict(before=before, result=t.sha(path)):
            raise ValueError('changed evaluation output')
        hashes[name] = t.sha(path)
        print('sealed', panel, name, round(time.monotonic()-start, 2), hashes[name], flush=True)
    verify(exported, panel)
    print('panel seal', t.lock_json(ROOT/(panel+'.json'), dict(before=before, results=hashes)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('panel', choices=PANELS)
    p.add_argument('--workers', type=int, default=4)
    evaluate(**vars(p.parse_args()))
