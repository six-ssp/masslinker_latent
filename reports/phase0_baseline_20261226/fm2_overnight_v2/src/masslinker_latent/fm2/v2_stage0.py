"""Read only the approved corpus, static pathway dictionary and historic SSL run."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import dual, v2_metrics
from .pack import sha
from .pretrain import single_gpu
from .unlabelled import SEED, RECEIPT, dataset

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT.parent/'fm2_corpus_v1/private'
SCHEMA = ROOT.parents[2]/'assets/schema.json'
HISTORIC = ROOT.parent/'fm2_pretrain_v1/run'
OLD_SHA = '5444af692f194219b429bd0674136243b40d56c30f59e932f3b7d57fb4012470'


def check(path, digest):
    if sha(path) != digest:
        raise ValueError('changed ' + path.name)


def write(path, value, seal=False):
    if seal and path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, sort_keys=True, allow_nan=False)+'\n')
    if seal:
        temp.chmod(0o400)
    temp.replace(path)


def load():
    graphs, _ = dual.dictionary(SCHEMA)
    train, val = dataset(CORPUS)
    if [len(x) for x in val.retrieval] != [94, 215]:
        raise ValueError('unexpected pairs')
    val.prepare('cuda')
    return train, val, graphs


def diagnose():
    os.umask(0o077)
    torch.set_num_threads(3)
    with single_gpu(ROOT):
        torch.manual_seed(SEED)
        _, val, graphs = load()
        check(HISTORIC/'frozen.json', OLD_SHA)
        receipt = json.loads((HISTORIC/'frozen.json').read_text())
        check(HISTORIC/receipt['file'], receipt['model'])
        check(HISTORIC/'events.jsonl', receipt['events'])
        epochs = {v['epoch']: v for v in map(json.loads, (HISTORIC/'events.jsonl').read_text().splitlines())
                  if v['event'] == 'epoch'}
        table = {}
        for i in [0, 1, 2, 3, 5, 10, 15, 20, 30]:
            with np.load(HISTORIC/f'physical_{i:02d}.npz', allow_pickle=False) as data:
                rr = data['rr']
                if rr.shape != (309,) or abs(rr.mean()-epochs[i]['mrr']) > 1.e-10:
                    raise ValueError('history mismatch')
                if i == 0:
                    raw = data['raw']
                table[str(i)] = [rr.mean(), rr[:94].mean(), rr[94:].mean()]
        model = dual.Dual(graphs)
        model.load_state_dict(torch.load(HISTORIC/receipt['file'], weights_only=True, map_location='cpu'))
        d = v2_metrics.evaluate(model.cuda(), val)
        if (abs(d['r2_legacy']-epochs[15]['r2']) > 1.e-5 or
                abs(d['mrr_head']-epochs[15]['mrr']) > 1.e-5):
            raise ValueError(('prior replay', d['r2_legacy'], d['mrr_head']))
        out = dict(corpus=RECEIPT, previous=OLD_SHA, seed=SEED, epoch=15,
                   mrr=table, raw=[raw.mean(), raw[:94].mean(), raw[94:].mean()], replay=d,
                   sites=[12058, 2319, 2542, 2238], gpu=torch.cuda.get_device_name())
        target = ROOT/'private/stage0.json'
        write(target, out, seal=True)
        print('stage0', sha(target), d, flush=True)


if __name__ == '__main__':
    diagnose()
