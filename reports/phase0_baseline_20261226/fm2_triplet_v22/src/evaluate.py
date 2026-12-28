"""Run each panel on the complete locked shortlist with fixed fold-only heads."""
import argparse
import os
from pathlib import Path
import time

from .export import PANELS, ROOT, audit, load, t


def verify(digest, exported, panel):
    roster = audit(digest)[0]['entries']
    index = ROOT/'export.json'
    t.check(index, exported)
    record = load(index)
    if record['receipt'] != digest or set(record['index']) != {r['name'] for r in roster}:
        raise ValueError('changed shortlist')
    for entry in roster:
        name = entry['name']
        out = ROOT/name/panel
        t.check(out/'features.json', record['index'][name][panel])
        features = load(out/'features.json')
        pins = features['pins']
        if pins['receipt'] != digest or pins['entry'] != entry:
            raise ValueError('unregistered input')
        for filename, key in features['outputs'].items():
            t.check(out/filename, key)
    return [r['name'] for r in roster]


def evaluate(panel, digest, exported, workers):
    os.umask(0o077)
    if panel not in PANELS or os.getenv('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU evaluation only')
    names = verify(digest, exported, panel)
    from . import seven, breast, spain
    method = {'seven': seven, 'breast': breast, 'spain': spain}[panel]
    def pins():
        return {name: t.sha(Path(__file__).with_name(name+'.py'))
                for name in [panel, 'evaluate', 'head', 'export', 'review']}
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
            method.run(t.ROOT.parent, out, workers=workers)
            if pins() != locked['code']:
                raise ValueError('evaluation drift')
            t.write(stamp, dict(before=before, result=t.sha(path)), seal=True)
        if load(stamp) != dict(before=before, result=t.sha(path)):
            raise ValueError('changed evaluation output')
        hashes[name] = t.sha(path)
        print('sealed', panel, name, round(time.monotonic()-start, 2), hashes[name], flush=True)
    verify(digest, exported, panel)
    print('panel seal', t.lock_json(ROOT/(panel+'.json'), dict(before=before, results=hashes)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('panel', choices=PANELS)
    p.add_argument('digest')
    p.add_argument('exported')
    p.add_argument('--workers', type=int, default=4)
    evaluate(**vars(p.parse_args()))
