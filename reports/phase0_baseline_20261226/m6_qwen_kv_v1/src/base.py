"""Pinned model inputs, checksummed private outputs and JSONL events."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT/'private'
INPUT = LOCAL/'inputs'
GPU = LOCAL/'gpu'
OLD = ROOT.parent/'m4_qwen_v1'
M4 = ROOT.parent/'m4_freeze_v1'
BASE_SHA = 'ecd0aa22f8dfacf142eeb837be0802a7b865d0fff4a985f4d1de64995b309289'
M4_SHA = '97d11f3d2eb0dce671d99842e54be29ce01367b6c3eaf3afb14ed3468d838eb5'
FOLDS = ('all','lung','pancreas','kidney')
ARMS = ('real','zero','swap','epoch0')
CARD_ARMS = ('real','zero','swap','card','empty')


def check(ok, error):
    if not ok:
        raise ValueError(error)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(p, digest):
    check(sha(p) == digest, 'digest mismatch for '+p.name)
    return p


def read(p):
    return json.loads(p.read_bytes())


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',',':'))


def store(p, data):
    value = (encode(data)+'\n').encode()
    if p.exists():
        check(p.read_bytes() == value, 'refuse overwrite '+p.name)
    else:
        temp = p.with_suffix('.partial')
        temp.write_bytes(value)
        os.replace(temp, p)
    return sha(p)


def event(key, **kwargs):
    row = encode(dict(time=time.time(), event=key, **kwargs))
    with (LOCAL/'activity.jsonl').open('a') as fp:
        fp.write(row+'\n')
    if key != 'step' or kwargs.get('step',0) % 20 == 0:
        print(row, flush=True)


def verify_base(full=False):
    info = read(require(OLD/'base.json', BASE_SHA))
    path = Path(info['local'])
    require(path.parent/'results.json', info['source'])
    manifest = read(require(M4/'release_qwen/manifest.json', M4_SHA))
    require(M4/'release_qwen/adapter.safetensors', manifest['weights_sha256'])
    require(M4/'recipe.json', manifest['recipe_sha256'])
    require(ROOT.parents[2]/'masslinker_latent/llm/protocol.py', manifest['protocol_sha256'])
    check(info['revision'] == 'b968826d9c46dd6066d109eabc6255188de91218', 'base revision')
    stats = [[f.name,f.stat().st_size,f.stat().st_mtime_ns] for f in sorted(path.iterdir()) if f.is_file()]
    check(stats == read(OLD/'localstat.json'), 'base stat')
    if full:
        for name,d in info['files'].items():
            require(path/name, d)
        store(LOCAL/'base.json',dict(revision=info['revision'],n=len(info['files']),
                                    base=BASE_SHA, m4=M4_SHA, files=stats))
    else:
        report = read(LOCAL/'base.json')
        check((report['base'], report['m4'],report['files']) == (BASE_SHA,M4_SHA,stats), 'base receipt')
    return path


if __name__ == '__main__':
    os.umask(0o077)
    verify_base(True)
    print('all model inputs verified', sha(LOCAL/'base.json'))
