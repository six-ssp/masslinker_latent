"""30-epoch, label-free FM2 training. No downstream modules or prediction directories."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import dual
from .pack import sha
from .unlabelled import BATCH, EPOCHS, SEED, RECEIPT, dataset, schedules, nce, physical_rr


def choose(mrr, r2, shuffled):
    # A unit gain in either retrieval or relative explained variance has equal weight.
    # Mismatch performance above the null is subtracted, never rewarded if negative.
    return mrr + r2 - max(0., shuffled)


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


def objective(model, data, triples, device):
    left, right, task = triples.T
    idx = torch.cat((left, right))
    x, pol = data.log[idx], data.sign[idx]
    hide, paths = model.masks(pol)
    views = torch.cat([x, dual.augment(x), x.masked_fill(hide, 0)])
    with autocast(device):
        z, aug, zm = model(views, pol.repeat(3)).chunk(3)
        emb = model.project(z)
        other = model.project(aug)
        masked = model.errors(zm, data.dev[idx], x > 0, pol, hide, paths)
    loss_m = masked[:, 0].mean()
    inv, n_aug = nce(emb, other, data.strata[idx], data.donor[idx])
    # For pairs, hold both endpoint protocols fixed when constructing negatives.
    group = data.strata[left]*10000+data.strata[right]*10+task
    pair, n_pair = nce(*emb.chunk(2), group, data.donor[left], task > 0)
    total = loss_m + .08*inv + .08*pair
    stats = torch.stack((total, loss_m, inv, pair, masked[:, 1].mean(), n_aug, n_pair))
    return total, stats.detach()


@torch.no_grad()
def validation(model, data, epoch, device, log):
    model.eval()
    vectors, errors = [], []
    rng = torch.Generator(device=device).manual_seed(SEED+61)
    for step, i in enumerate(range(0, data.n, BATCH)):
        rows = torch.arange(i, min(i+BATCH, data.n), device=device)
        x, pol = data.log[rows], data.sign[rows]
        hide, paths = model.masks(pol, rng)
        # Exact same missing cells for real and within-stratum donor inputs.
        batch = torch.cat((x, x.masked_fill(hide, 0), data.log[data.swap[rows]].masked_fill(hide, 0)))
        with autocast(device):
            z, real, wrong = model(batch, pol.repeat(3)).chunk(3)
            vectors.append(model.project(z).cpu().numpy())
            args = (data.dev[rows], x > 0, pol, hide, paths)
            err = model.errors(real, *args)
            mis = model.errors(wrong, *args)
        value = torch.column_stack((err, mis[:, 0])).cpu().numpy()
        errors.append(value)
        mse, null, control = value.mean(0).tolist()
        log('val_batch', epoch=epoch, batch=step+1, n=len(x), masked=mse, null=null, mismatched=control)
    rr = physical_rr(data, np.concatenate(vectors))
    detail = np.concatenate(errors)
    mse, null, control = detail.astype(np.float64).mean(0)
    r2, shuffled = 1-mse/null, 1-control/null
    score = choose(rr.mean(), r2, shuffled)
    by_site = []
    for s in np.unique(data.study):
        v = detail[data.study == s].astype(np.float64).mean(0)
        by_site.append([float(1-v[0]/v[1]), float(1-v[2]/v[1])])
    return dict(mrr=rr.mean(), mse=mse, null=null, shuffled=shuffled, r2=r2,
                delta=r2-shuffled, score=score, site_r2=by_site), rr, detail


def save(path, obj):
    temp = path.with_suffix('.pending')
    with temp.open('wb') as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def single_gpu(out):
    lock = (out/'device.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if torch.cuda.device_count() != 1 or '6000D' not in torch.cuda.get_device_name(0):
        raise ValueError('one RTX 6000D required')
    free, total = torch.cuda.mem_get_info()
    if free < 32*2**30:
        raise ValueError('insufficient free memory')
    torch.cuda.set_per_process_memory_fraction(min(42*2**30, free-6*2**30)/total)
    return lock


def code_pins():
    return {k: sha(Path(__file__).parent/k) for k in ('pretrain.py', 'unlabelled.py', 'dual.py')}


def training(args):
    torch.set_num_threads(3)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'frozen.json').exists():
        raise ValueError('sealed directory')
    lock = single_gpu(out)
    device = 'cuda'
    pins = code_pins()
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    graphs, names = dual.dictionary(args.schema)
    model = dual.Dual(graphs).to(device)
    train, val = dataset(args.corpus)
    plan = schedules(train)
    if set(np.unique(plan[..., :2])) != set(range(train.n)):
        raise ValueError('injection schedule')
    for kind, pairs in enumerate([train.cross, train.assay], 1):
        if set(map(tuple, plan[plan[..., 2] == kind][:, :2])) != set(pairs):
            raise ValueError('pair schedule')
    freq = np.bincount(train.study[plan[..., :2].reshape(-1)]).tolist()
    plan = torch.as_tensor(plan, device=device)
    steps = len(plan[0])
    adam = torch.optim.AdamW(model.parameters(), lr=.00025, weight_decay=.03,
                             betas=(.9, .95), fused=True)
    train.prepare(device)
    val.prepare(device)
    start = time.monotonic()
    def log(event, **fields):
        item = dict(event=event, seconds=round(time.monotonic()-start, 3), **fields)
        line = json.dumps(item, allow_nan=False)
        with (out/'events.jsonl').open('a') as f:
            print(line, file=f, flush=True)
        if event != 'val_batch' and (event != 'step' or fields['batch'] % 20 == 1):
            print(line, flush=True)

    log('session', params=sum(p.numel() for p in model.parameters()), steps=steps, freq=freq,
        pid=os.getpid(), device=os.environ['CUDA_VISIBLE_DEVICES'], pins=pins, receipt=RECEIPT)
    resume = out/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['pins'] != pins:
            raise ValueError('changed implementation')
        model.load_state_dict(state['state'])
        adam.load_state_dict(state['optim'])
        torch.cuda.set_rng_state(state['rng'])
        best, current = state['best'], state['epoch']
        log('resume', epoch=current)
        del state
    else:
        save(out/'initial.pt', model.state_dict())
        raw = dual.columns(val.log)[:, :, :2].flatten(1).cpu().numpy()
        baseline = physical_rr(val, raw)
        stats, rr, detail = validation(model, val, 0, device, log)
        np.savez(out/'physical_00.npz', rr=rr, detail=detail, raw=baseline)
        log('epoch', epoch=0, raw_mrr=float(baseline.mean()), **stats)
        current, best = 0, dict(epoch=0, score=-1.e30)
    for ep in range(current+1, EPOCHS+1):
        model.train()
        records = []
        for j, batch in enumerate(plan[ep-1], 1):
            index = (ep-1)*steps+j
            progress = max(0., (index-2*steps)/((EPOCHS-2)*steps))
            lr = .00025*min(1., index/(2*steps))*(.1+.45*(1+math.cos(math.pi*progress)))
            adam.param_groups[0]['lr'] = lr
            adam.zero_grad(set_to_none=True)
            loss, values = objective(model, train, batch, device)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            adam.step()
            row = torch.cat([values, grad.view(1)]).tolist()
            records.append(row)
            log('step', epoch=ep, batch=j, step=index, lr=lr, loss=row[0], mim=row[1], inv=row[2],
                pair=row[3], null=row[4], n_inv=row[5], n_pair=row[6], grad=row[7])
        stats, rr, detail = validation(model, val, ep, device, log)
        np.savez(out/f'physical_{ep:02d}.npz', rr=rr, detail=detail)
        if stats['score'] > best['score']:
            best = dict(epoch=ep, score=float(stats['score']))
            save(out/f'best_{ep:02d}.pt', model.state_dict())
        mean = np.mean(records, axis=0)
        log('epoch', epoch=ep, loss=mean[0], mim=mean[1], inv=mean[2], pair=mean[3],
            lr=lr, peak_mib=torch.cuda.max_memory_allocated()/2**20, **stats)
        save(resume, dict(state=model.state_dict(), optim=adam.state_dict(), rng=torch.cuda.get_rng_state(),
                          best=best, epoch=ep, pins=pins))
    selected = 'best_%02d.pt' % best['epoch']
    if code_pins() != pins:
        raise ValueError('code changed')
    receipt = dict(**best, corpus=RECEIPT, code=pins, schema=dual.SCHEMA_SHA, file=selected,
                   model=sha(out/selected), initial=sha(out/'initial.pt'), events=sha(out/'events.jsonl'))
    with (out/'frozen.json').open('x') as f:
        print(json.dumps(receipt, sort_keys=True), file=f)
    for path in [out/'frozen.json', out/selected, out/'initial.pt', out/'events.jsonl']:
        path.chmod(0o400)
    print('frozen', best, sha(out/'frozen.json'), flush=True)
    lock.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('corpus', 'out', 'schema'):
        p.add_argument('--'+option, type=Path, required=True)
    os.umask(0o077)
    training(p.parse_args())
