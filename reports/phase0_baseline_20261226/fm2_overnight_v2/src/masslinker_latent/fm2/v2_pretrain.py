"""Sealed two-wave self-supervision. No interfaces for external targets or scores."""
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import dual, v2_flow, v2_metrics
from .pack import sha
from .pretrain import single_gpu, save
from .unlabelled import SEED, RECEIPT, schedules, nce
from .v2_stage0 import ROOT, load, check, write
from .v2_model import Model, sym_augment
from .v2_plan import Config, eligible, first, refine, priority, score, shortlist

PRIVATE = ROOT/'private'
BASE = PRIVATE/'stage1'
TRACK = ['loss', 'mim', 'pair', 'aug', 'flow', 'cross', 'assay', 'grad', 'lr']


def pins():
    names = ['v2_stage0', 'v2_plan', 'v2_pretrain', 'v2_model', 'v2_flow', 'v2_metrics']
    files = [Path(__file__).with_name(k+'.py') for k in names]
    files += [Path(dual.__file__).with_name(k+'.py') for k in
              ['dual', 'pack', 'unlabelled', 'pretrain']]
    return {p.name: sha(p) for p in files}


def objective(net, pool, triples, cfg):
    """Each ablation computes only active views. The same sampler feeds all arms."""
    model = net['encoder']
    left, right, task = triples.T
    rows = torch.cat([left, right])
    x, pol = pool.log[rows], pool.sign[rows]
    group = pool.strata[rows]
    views = {}
    if cfg.aug or cfg.pair:
        views['real'] = x
    if cfg.aug:
        views['other'] = (sym_augment if cfg.symmetric else dual.augment)(x)
    if cfg.mim:
        hide, paths = model.masks(pol)
        views['masked'] = x.masked_fill(hide, 0)
    zero = x.new_zeros(())
    mim = inv = pair = flow = cross = assay = zero
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        z = model(torch.cat(list(views.values())), pol.repeat(len(views)))
        z = dict(zip(views, z.chunk(len(views))))
        if cfg.mim:
            mim = model.loss(z['masked'], pool.targets[rows], pool.dev[rows], pol, group, hide, paths)
        if 'real' in z:
            emb = model.project(z['real'])
        if cfg.aug:
            alt = model.project(z['other'])
    if cfg.aug:
        inv, _ = nce(emb, alt, group, pool.donor[rows], temperature=cfg.tau)
    if cfg.pair:
        strata = pool.strata[left]*10000 + pool.strata[right]*10 + task
        people = pool.donor[left]
        active = (task > 0) & ((strata[:, None] == strata) & (people[:, None] != people)).any(1)
        u, v = emb.chunk(2)
        pair, _ = nce(u, v, strata, people, active, temperature=cfg.tau)
        cross, assay = ((active & (task == t)).sum() for t in [1, 2])
        if cfg.flow:
            flow = net['flow'].loss(u, v, task, active)
    total = cfg.mim*mim + cfg.aug*inv + cfg.pair*pair + cfg.flow*flow
    return total, torch.stack((total, mim, pair, inv, flow, cross, assay)).detach()


def build(cfg, graphs):
    net = torch.nn.ModuleDict({'encoder': Model(graphs, **cfg.architecture())})
    if cfg.flow:
        net['flow'] = v2_flow.Flow()
    return net


def assess(net, val, epoch):
    net.eval()
    metrics, z = v2_metrics.evaluate(net['encoder'], val, return_proj=True)
    if 'flow' in net:
        metrics['transport'] = v2_flow.evaluate(net['flow'], val, z)
    metrics.update(epoch=epoch, score=score(metrics), passed=eligible(metrics))
    return metrics


def prepare(train, epochs):
    plan = schedules(train, epochs=epochs)
    if set(np.unique(plan[..., :2])) != set(range(train.n)):
        raise ValueError('missing training coverage')
    unique = []
    for task, pairs in enumerate([train.cross, train.assay], 1):
        keys = set(map(tuple, plan[plan[..., 2] == task][:, :2]))
        if keys != set(pairs):
            raise ValueError('incomplete pair queue')
        left, right, typ = np.moveaxis(plan, -1, 0)
        group = train.group[left]*10000 + train.group[right]*10 + typ
        donor = train.person[left]
        active = ((group[..., None] == group[..., None, :]) &
                  (donor[..., None] != donor[..., None, :])).any(-1)
        unique.append(len(set(map(tuple, plan[(typ == task) & active][:, :2]))))
    return torch.as_tensor(plan, device=train.log.device), unique


def seal_check(folder, key='best'):
    s = json.loads((folder/'result.json').read_text())
    for name in ['initial', key]:
        check(folder/(name+'.pt'), s[name+'_sha'])
    check(folder/'epochs.json', s['history_sha'])
    return s


def train_one(root, cfg, data, val, graphs):
    """Atomic epoch restart, retaining the EMA, full optimizer and RNG."""
    out = root/cfg.name
    out.mkdir(exist_ok=True)
    current_pins = pins()
    if (out/'result.json').exists():
        finished = seal_check(out)
        if finished['config'] != asdict(cfg) or finished['pins'] != current_pins:
            raise RuntimeError('immutable design mismatch')
        return finished
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    net = build(cfg, graphs).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    shadow = list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=.00025, weight_decay=.05, betas=(.9, .95), fused=True)
    batches, support = prepare(data, cfg.epochs)
    steps = len(batches[0])
    record = dict(config=asdict(cfg), pins=current_pins, corpus=RECEIPT, seed=SEED,
                  schema=dual.SCHEMA_SHA, injections=data.n, studies=len(np.unique(data.study)),
                  unique_pairs=support, steps_per_epoch=steps, parameters=sum(p.numel() for p in params))
    resume = out/'resume.pt'
    print('start', cfg.name, data.n, support, steps, flush=True)
    if resume.exists():
        last = torch.load(resume, weights_only=True, map_location='cpu')
        if last['record'] != record:
            raise RuntimeError('resume configuration')
        net.load_state_dict(last['net'])
        ema.load_state_dict(last['ema'])
        opt.load_state_dict(last['opt'])
        torch.cuda.set_rng_state(last['gpu'])
        torch.set_rng_state(last['cpu'])
        hist, best, peak = last['history'], last['best'], last['peak']
        del last
    else:
        save(out/'initial.pt', ema.state_dict())
        hist, best, peak = [assess(ema, val, 0)], None, None
    start = time.monotonic()
    for ep in range(len(hist), cfg.epochs+1):
        net.train()
        stats, rates = [], []
        for j, batch in enumerate(batches[ep-1], 1):
            k = (ep-1)*steps+j
            progress = max(0., (k-2*steps)/((cfg.epochs-2)*steps))
            rate = .00025*min(1., k/(2*steps))*(.55+.45*math.cos(math.pi*progress))
            opt.param_groups[0]['lr'] = rate
            opt.zero_grad(set_to_none=True)
            loss, values = objective(net, data, batch, cfg)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadow, params, 1-cfg.ema)
            stats.append(torch.cat([values, norm.detach().view(1)]))
            rates.append(rate)
        detail = np.column_stack([torch.stack(stats).tolist(), rates])
        if not np.isfinite(detail).all():
            raise ValueError('nonfinite train trace')
        summary = assess(ema, val, ep)
        summary['train'] = dict(zip(TRACK, detail.mean(0).tolist()))
        summary['gamma'] = float(ema['encoder'].gamma.abs().mean())
        summary['peak_mib'] = torch.cuda.max_memory_allocated()/2**20
        hist.append(summary)
        if best is None or priority(summary) > priority(best):
            best = summary
            save(out/f'ema_{ep:02d}.pt', ema.state_dict())
        if peak is None or summary['r2_true'] > peak['r2_true']:
            peak = summary
            if not (out/f'ema_{ep:02d}.pt').exists() or best is not summary:
                save(out/f'ema_{ep:02d}.pt', ema.state_dict())
        write(out/f'steps_{ep:02d}.json', dict(columns=TRACK, data=detail.tolist()))
        write(out/'epochs.json', hist)
        save(resume, dict(record=record, history=hist, best=best, peak=peak,
                          net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                          gpu=torch.cuda.get_rng_state(), cpu=torch.get_rng_state()))
        print(cfg.name, ep, round(time.monotonic()-start, 2),
              *[round(summary[k], 5) for k in ['mrr_full', 'mrr_full_2319', 'r2_true',
                                              'r2_mismatch', 'r2_high', 'score']],
              summary['passed'], flush=True)
    if pins() != current_pins:
        raise ValueError('source drift')
    for key, stats in [('best', best), ('peak', peak)]:
        path = out/f"ema_{stats['epoch']:02d}.pt"
        frozen = out/(key+'.pt')
        if not frozen.exists():
            os.link(path, frozen)
        check(frozen, sha(path))
        record[key] = stats
        record[key+'_sha'] = sha(frozen)
    record['history_sha'] = sha(out/'epochs.json')
    record['initial_sha'] = sha(out/'initial.pt')
    record['trace_sha'] = [sha(out/f'steps_{i:02d}.json') for i in range(1, cfg.epochs+1)]
    record['initial'] = hist[0]
    for name in ['initial.pt', 'best.pt', 'peak.pt', 'epochs.json']:
        (out/name).chmod(0o400)
    write(out/'result.json', record, seal=True)
    return record


def lock_json(path, content):
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError('locked protocol mismatch')
    else:
        write(path, content, seal=True)
    return sha(path)


def run():
    os.umask(0o077)
    torch.set_num_threads(3)
    BASE.mkdir(parents=True, exist_ok=True)
    output = PRIVATE/'top.json'
    if output.exists():
        raise FileExistsError('already sealed')
    with single_gpu(ROOT):
        if json.loads((PRIVATE/'stage0.json').read_text())['corpus'] != RECEIPT:
            raise ValueError('stage 0 corpus')
        designs = first()
        protocol = dict(corpus=RECEIPT, seed=SEED, pins=pins(), schema=dual.SCHEMA_SHA,
                        wave1=[asdict(c) for c in designs], validation_mask_seed=SEED+61,
                        stage0=sha(PRIVATE/'stage0.json'))
        p1 = lock_json(BASE/'protocol.json', protocol)
        print('protocol', p1, flush=True)
        data, val, graphs = load()
        data.prepare('cuda')
        data.targets = dual.columns(data.log)
        rows = [train_one(BASE, c, data, val, graphs) for c in designs]
        leaders = sorted(rows, key=lambda r: priority(r['best']), reverse=True)[:2]
        extra = refine([Config(**r['config']) for r in leaders])
        p2 = lock_json(BASE/'wave2.json', dict(wave2=[asdict(c) for c in extra], first=p1))
        rows += [train_one(BASE, c, data, val, graphs) for c in extra]
        entries = []
        for r, k, role in shortlist(rows):
            folder = BASE/r['config']['name']
            seal_check(folder, k)
            entries.append(dict(name=folder.name, key=k, role=role, epoch=r[k]['epoch'],
                                initial=r['initial_sha'], sha256=r[k+'_sha'], score=r[k]['score']))
        ranking = sorted(rows, key=lambda r: priority(r['best']), reverse=True)
        receipt = dict(protocol=p1, wave2=p2, entries=entries,
                       scaling_design=ranking[0]['config'],
                       results={r['config']['name']: sha(BASE/r['config']['name']/'result.json')
                                for r in rows})
        write(output, receipt, seal=True)
        print('sealed', sha(output), entries, flush=True)


if __name__ == '__main__':
    run()
