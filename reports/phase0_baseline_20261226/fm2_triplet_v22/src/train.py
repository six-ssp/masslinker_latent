"""Pre-registered position-preserving pretraining. No clinical inputs or evaluation paths."""
import copy
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import (
    dual, v2_stage0, v2_model, v2_pretrain, v2_metrics,
)
from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.pack import sha
from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.pretrain import single_gpu, save
from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.unlabelled import SEED, RECEIPT
from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.v2_stage0 import check, write, load

from .model import Encoder, contrast
from .metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT/'private'
BASE = PRIVATE/'stage1'
OLD = v2_stage0.ROOT/'private'
TRACK = ['loss', 'pair', 'aug', 'mim', 'active_pair', 'active_aug', 'grad', 'lr']
ARCHIVE = '59daa52714933a594be1b5bdf51a57a5c965fed2d8e7604684007919d2904fc3'
prepare = v2_pretrain.prepare
lock_json = v2_pretrain.lock_json


@dataclass(frozen=True)
class Config:
    name: str
    kind: str = 'soft'
    k: int = 4
    margin: float = .25
    mim: bool = False
    epochs: int = 40
    ema: float = .995


def first():
    return [Config('T1_pure_hinge_triplet', kind='hinge'), Config('T2_pure_softplus_triplet'),
            Config('T3_triplet_plus_band_mim', mim=True)]


def eligible(m):
    return bool(m['epoch'] > 0 and m['mrr_full'] > .135 and m['mrr_head'] > .125
                and m['mrr_full_2319'] >= .110 and m['effective_rank'] >= 8.)


def score(m):
    return .5*(m['mrr_full'] + m['mrr_head'])


def priority(m):
    if m['epoch'] <= 0:
        raise ValueError('epoch zero is a control')
    return eligible(m), score(m), m['mrr_full_2319'], -m['epoch']


def followup(winner):
    return [replace(Config(**winner['config']), name='T4_triplet_k2_compact', k=2, margin=.35),
            Config('T5_infonce_pos_proj_ctrl', kind='nce')]


def pins():
    files = [Path(__file__).with_name(k+'.py') for k in ('model', 'metrics', 'train')]
    files += [Path(m.__file__) for m in (v2_stage0, v2_model, v2_pretrain, v2_metrics, dual)]
    files += [Path(dual.__file__).with_name(k+'.py') for k in ('unlabelled', 'pack', 'pretrain')]
    return {str(p.relative_to(ROOT.parents[2])): sha(p) for p in files}


def archived():
    check(OLD/'top.json', ARCHIVE)
    index = json.loads((OLD/'top.json').read_text())
    rows = []
    for name in ['B2_from_A9', 'B6_from_A1']:
        folder = OLD/'stage1'/name
        check(folder/'result.json', index['results'][name])
        r = v2_pretrain.seal_check(folder)
        if r['pins'] != v2_pretrain.pins() or r['corpus'] != RECEIPT:
            raise ValueError('archived training drift')
        rows.append(entry(r, 'overnight'))
    return rows


def entry(r, source='triplet'):
    return dict(name=r['config']['name'], source=source, epoch=r['best']['epoch'],
                sha256=r['best_sha'], initial=r['initial_sha'])


def objective(net, pool, triples, cfg):
    model = net['encoder']
    left, right, kind = triples.T
    rows = torch.cat([left, right])
    x, pol = pool.log[rows], pool.sign[rows]
    group = pool.strata[rows]
    views = [x, v2_model.sym_augment(x)]
    if cfg.mim:
        hide, paths = model.masks(pol)
        views.append(x.masked_fill(hide, 0))
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        parts = model(torch.cat(views), pol.repeat(len(views))).chunk(len(views))
        emb, alt = model.project(parts[0]), model.project(parts[1])
        mim = model.mim(parts[2], pool.targets[rows], pol, group, hide, paths) if cfg.mim else x.new_zeros(())
    # Both protocol endpoints are fixed. Only a different person may be a negative.
    pair_group = pool.strata[left]*10000 + pool.strata[right]*10 + kind
    pair, n = contrast(*emb.chunk(2), pair_group, pool.donor[left], cfg.kind, cfg.margin, kind > 0)
    aug, a = contrast(emb, alt, group, pool.donor[rows], cfg.kind, cfg.margin)
    loss = .75*pair + .25*aug + mim
    return loss, torch.stack((loss, pair, aug, mim, n, a)).detach()


def assess(net, val, epoch):
    net.eval()
    m = evaluate(net['encoder'], val)
    m['epoch'] = epoch
    m.update(score=score(m), passed=eligible(m))
    return m


def build(cfg, graphs):
    return torch.nn.ModuleDict({'encoder': Encoder(graphs, cfg.k)})


def seal_check(folder):
    return v2_pretrain.seal_check(folder)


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
    if support != [2963, 699]:
        raise ValueError('pair imbalance')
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
              *[round(summary[k], 5) for k in ['mrr_full', 'mrr_head', 'mrr_full_2319',
                                              'effective_rank', 'r2_band', 'score']],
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


def shortlist(rows):
    qualified = (r for r in rows if eligible(r['best']))
    return sorted(qualified, key=lambda r: priority(r['best']), reverse=True)[:2]


def run():
    os.umask(0o077)
    torch.set_num_threads(3)
    BASE.mkdir(parents=True, exist_ok=True)
    output = PRIVATE/'frozen.json'
    if output.exists():
        raise FileExistsError('already sealed')
    with single_gpu(ROOT):
        torch.cuda.set_per_process_memory_fraction(20*2**30 / torch.cuda.get_device_properties(0).total_memory)
        old = archived()
        designs = first()
        protocol = dict(corpus=RECEIPT, seed=SEED, pins=pins(), schema=dual.SCHEMA_SHA,
                        initial=[asdict(c) for c in designs], validation_mask_seed=SEED+61, old=old)
        p1 = lock_json(BASE/'protocol.json', protocol)
        print('locked', p1, flush=True)
        data, val, graphs = load()
        data.prepare('cuda')
        data.targets = dual.columns(data.log)
        rows = [train_one(BASE, c, data, val, graphs) for c in designs]
        winner = max(rows, key=lambda r: priority(r['best']))
        follow = followup(winner)
        p2 = lock_json(BASE/'followup.json', dict(parent=entry(winner), designs=[asdict(c) for c in follow]))
        rows += [train_one(BASE, c, data, val, graphs) for c in follow]
        selected = [entry(row) for row in shortlist(rows)]
        for r in rows:
            if r != seal_check(BASE/r['config']['name']):
                raise ValueError('result drift')
        # T6 freezes the chosen representation. It cannot change the encoder ranking.
        from . import transport
        t6 = BASE/'T6_pos_latent_flow'
        t6.mkdir(exist_ok=True)
        flow_code = sha(Path(transport.__file__))
        folder = BASE/winner['config']['name']
        net = build(Config(**winner['config']), graphs)
        net.load_state_dict(torch.load(folder/'best.pt', weights_only=True, map_location='cpu'), strict=True)
        model = net['encoder'].eval().cuda().requires_grad_(False)
        with torch.no_grad():
            train_proj = v2_metrics.embed(model, data)[1]
            val_proj = evaluate(model, val, return_proj=True)[1]
        print('T6 parent', folder.name, flush=True)
        flow = transport.run(data, val, train_proj, val_proj, t6)
        check(t6/'final.pt', flow['weights_sha'])
        check(Path(transport.__file__), flow_code)
        if archived() != old or pins() != protocol['pins']:
            raise ValueError('changed protocol')
        receipt = dict(protocol=p1, followup=p2, entries=old+selected, flow_source=entry(winner),
                       flow_code=flow_code, flow={p.name: sha(p) for p in t6.iterdir() if p.is_file()},
                       results={r['config']['name']: sha(BASE/r['config']['name']/'result.json')
                                for r in rows})
        write(output, receipt, seal=True)
        print('sealed', sha(output), receipt['entries'], flush=True)


if __name__ == '__main__':
    run()
