"""Branch B only. Post-decision checks cannot enter the candidate list."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import v2_flow, v2_metrics, v2_physics_readout, v2_scale
from .pack import sha
from .pretrain import single_gpu
from .unlabelled import SEED
from .v2_audit import audit, read
from .v2_plan import Config
from .v2_pretrain import BASE, PRIVATE, build, lock_json
from .v2_stage0 import ROOT, check, load


def authenticate(digest):
    decision = PRIVATE/'decision.json'
    check(decision, digest)
    branch = read(decision)
    check(PRIVATE/'top.json', branch['top'])
    if branch['branch'] != 'B' or branch['promoted']:
        raise ValueError('diagnostics require a failed promotion')
    top, _ = audit()
    if len(top['entries']) != branch['evaluated']:
        raise ValueError('incomplete stage 2')
    return top


def restore(graphs, config, path, digest):
    check(path, digest)
    net = build(Config(**config), graphs)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return net.cuda().eval().requires_grad_(False)


def rr_deltas(path, target, wrong):
    """Hold gallery and centering fixed. Return paired differences, not absolute ranks."""
    def norm(v):
        x = v - v.mean(0)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)

    def ranks(s):
        t = s.diagonal()[:, None]
        return 1./(1+(s > t).sum(1)+.5*((s == t).sum(1)-1))

    gal = norm(target)
    initial = norm(path[0]) @ gal.T
    final = norm(path[-1]) @ gal.T
    return ranks(final)-ranks(initial), ranks(final)-ranks(final[wrong])


@torch.inference_mode()
def flow_diagnostics(graphs, val):
    folder = BASE/'A10_latent_rectified_flow'
    receipt = read(folder/'result.json')
    net = restore(graphs, receipt['config'], folder/'best.pt', receipt['best_sha'])
    metrics, proj = v2_metrics.evaluate(net['encoder'], val, return_proj=True)
    flow = net['flow']
    replay = v2_flow.evaluate(flow, val, proj)
    locked = receipt['best']['transport']
    bounds = {}
    pair_count = sum(map(len, val.retrieval))
    for key, rev in [('pos_to_neg', False), ('neg_to_pos', True)]:
        for real, rerun in zip(locked[key]['trajectory'], replay[key]['trajectory'], strict=True):
            if any(abs(real[k]-rerun[k]) > 1.e-5 for k in real):
                raise ValueError('flow replay drift')
        diff = []
        for pairs in val.retrieval:
            left, right = pairs[:, ::-1].copy().T if rev else pairs.T
            a = proj[torch.as_tensor(left, device=proj.device)]
            target = proj[torch.as_tensor(right, device=proj.device)].cpu().numpy().astype('d')
            path = flow.trajectory(a, 1, reverse=rev).cpu().numpy().astype('d')
            delta = rr_deltas(path, target, v2_flow._wrong(val.person[left]))
            diff.append(np.column_stack(delta))
        row = np.concatenate([pairs[:, 0] for pairs in val.retrieval])
        values = np.vstack(diff)
        bounds[key] = {}
        for k, term in enumerate(('over_identity', 'over_wrong')):
            gap = values[:, k]
            ci = v2_metrics._interval(gap, np.ones(pair_count), val.study[row], val.person[row])
            bounds[key][term] = dict(delta=float(gap.mean()), ci=ci)
    return dict(epoch=receipt['best']['epoch'], sha256=receipt['best_sha'], mrr_head=metrics['mrr_head'],
                pair_count=pair_count, assay_count=len(val.assay), directions=replay, contrasts=bounds)


def checksums():
    return {f: sha(Path(__file__).with_name(f+'.py')) for f in
            ['v2_branch_b', 'v2_scale', 'v2_physics_readout', 'v2_flow', 'v2_metrics']}


def run(digest):
    os.umask(0o077)
    torch.set_num_threads(3)
    top = authenticate(digest)
    result = PRIVATE/'branch_b.json'
    if result.exists():
        raise FileExistsError('Branch B sealed')
    original = checksums()
    with single_gpu(ROOT):
        torch.manual_seed(SEED)
        scale = v2_scale.scale()
        train, val, graphs = load()
        flow = flow_diagnostics(graphs, val)
        print('flow replay', flow['epoch'], flow['contrasts'], flush=True)
        readouts = {}
        if not top['entries']:
            # With zero admissions there is no legitimate disease readout.
            # Do the decomposition on unlabelled physics with the independent 16-study replay.
            train.prepare('cuda')
            last = scale['rows'][-1]
            if last['studies'] != 16:
                raise ValueError('scale ordering')
            folder = PRIVATE/'scale'/last['name']
            for name in ['final', 'best']:
                net = restore(graphs, top['scaling_design'], folder/(name+'.pt'), last[name+'_sha'])
                metrics = v2_physics_readout.diagnose(net['encoder'], train, val)
                readouts[name] = dict(epoch=last[name]['epoch'], sha256=last[name+'_sha'], **metrics)
                print('readout', name, {k: v['mrr_full'] for k, v in metrics['rows'].items()}, flush=True)
        authenticate(digest)
        if checksums() != original:
            raise ValueError('implementation drift')
        output = dict(decision=digest, code=original, flow=flow, unlabelled=readouts,
                      scale=sha(PRIVATE/'scale/summary.json'), seed=SEED)
        print('sealed diagnostics', lock_json(result, output), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--decision', required=True)
    run(p.parse_args().decision)
