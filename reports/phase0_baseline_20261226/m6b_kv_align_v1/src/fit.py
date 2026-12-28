"""One checked base. Each task starts fresh. No evaluation-driven decisions."""
import gc
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from masslinker_latent.fm2.pretrain import single_gpu
from masslinker_latent.llm import lora_fit
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    check, encode, read, require, sha, store, verify_base)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.model import (
    FreshBase, completion_loss, toggle_checkpoint)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.pilot import batches

from .align import (CLASSES, SEED, TinyProjector, binary, embedding_rms, install,
                    pad, phase, words)
from .pin import ROOT, LOCAL

PROJECTIONS = '1c6349d7c0b05926dc062fce2aa29228d0e5cea9661fe32f71eb002b14041bd9'
A = ('lung1', 'lung2', 'lung3', 'pan1', 'pan2', 'hz', 'es')
B = ('kv', 'text')
SIZE = 16


def event(kind, **kw):
    s = encode(dict(event=kind, time=time.time(), **kw))
    with (LOCAL/'activity.jsonl').open('a') as file:
        file.write(s+'\n')
    if kind != 'step' or kw['step'] % 25 == 0:
        print(s, flush=True)


def load(tag):
    fold = tag if tag in A else 'all'
    directory = LOCAL/'folds'
    inputs = read(require(directory/'manifest.json', PROJECTIONS))['files']
    p = require(directory/(fold+'.npz'), inputs[fold])
    with np.load(p, allow_pickle=False) as f:
        d = {k:f[k] for k in f.files if tag in A or k not in ('train_y', 'epoch0')}
    train, test = d['train'], d['test']
    check(min(train) >= 0 and max(train) < 693 and not np.isin(train, test).any(), 'train bounds')
    check(set(d['swap']) == set(test) and (d['swap'] != test).all(), 'swap bounds')
    check(d['real'].shape == (874, 8, 128) and np.isfinite(d['real']).all(), 'ordered prefix')
    return d


def prefix(project, bank, indices):
    if project is None:
        return bank.new_zeros((len(indices), 0, 4096))
    i = torch.as_tensor(indices, device=bank.device, dtype=torch.long)
    return project(bank[i.clamp_min(0)], i.lt(0))


def recipe(tag, step, per_epoch):
    if tag in A and step <= 2*per_epoch:
        return False, .001
    if tag in A:
        return True, lora_fit._rate(step-2*per_epoch, 3*per_epoch)
    return True, lora_fit._rate(step, 2*per_epoch)


def train(model, tok, tag, data, pairs, rms, out, lock):
    is_a = tag in A
    torch.manual_seed(SEED)
    project = None if tag == 'text' else TinyProjector(rms).cuda()
    handles, lora = install(model)
    p = [] if project is None else list(project.parameters())
    params = p + list(lora.values())
    check({id(x) for x in model.parameters() if x.requires_grad} ==
          {id(x) for x in lora.values()}, 'unexpected base gradient')
    if tag == 'kv':
        toggle_checkpoint(model, True)
    optimizer = torch.optim.AdamW(params, lr=.001, weight_decay=.05, fused=True)
    if is_a:
        prompt = torch.tensor(words(tok), device='cuda')
        pairs = list(zip(data['train'].tolist(), data['train_y'].tolist(), strict=True))
    groups = batches(pairs, 5 if is_a else 2, SEED)
    per = math.ceil(len(pairs)/8)
    path = out/'state.pt'
    start = 0
    if path.exists():
        cp = torch.load(path, map_location='cpu', weights_only=True)
        check(cp['lock'] == lock and set(cp['lora']) == set(lora), 'resume mismatch')
        if project is not None:
            project.load_state_dict(cp['prefix'])
        with torch.no_grad():
            for k, v in lora.items():
                v.copy_(cp['lora'][k])
        optimizer.load_state_dict(cp['optimizer'])
        torch.cuda.set_rng_state(cp['rng'])
        start = cp['step']
        del cp
    event('fit', tag=tag, slots=0 if project is None else 8, train=len(pairs),
          parameters=sum(x.numel() for x in params), rms=rms, start=start, steps=len(groups))
    bank = torch.from_numpy(data['real']).cuda()
    for j in range(start, len(groups)):
        step = j+1
        active, lr = recipe(tag, step, per)
        if j == start or j % per == 0:
            phase(handles, active)
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        group = [pairs[i] for i in groups[j]]
        if is_a:
            u = prefix(project, bank, [v[0] for v in group])
            _, score = binary(model, u, prompt)
            label = torch.tensor([1-int(v[1]) for v in group], device=score.device)
            loss = F.cross_entropy(score, label)
            loss.backward()
        else:
            denom = sum(len(c) for _, _, c in group)
            total = 0.
            for k in range(0, len(group), 2):
                ex = group[k:k+2]
                u = prefix(project, bank, [v[0] for v in ex])
                total = total + completion_loss(model, u, ex, 1., denom)
            loss = total / denom
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if j % per == 0:
            if p:
                check(any(v.grad is not None and v.grad.norm() > 0 for v in p), 'prefix gradient')
            check(all((v.grad is not None) == active for v in lora.values()), 'LoRA phase')
        optimizer.step()
        if step % 16 == 0 or step % per == 0:
            lora_fit._save(path, dict(lock=lock, step=step, optimizer=optimizer.state_dict(),
                                      prefix=project.state_dict() if p else None,
                                      lora={k:v.detach() for k,v in lora.items()},
                                      rng=torch.cuda.get_rng_state()))
        event('step', tag=tag, epoch=j//per+1, step=step, loss=loss.item(),
              total=len(groups), lr=lr, norm=norm.item(), joint=active,
              peak_mib=torch.cuda.max_memory_allocated()//2**20)
    optimizer.zero_grad(set_to_none=True)
    toggle_checkpoint(model, False)
    for attn, key, layer in handles:
        setattr(attn, key, layer.merge())
    model.requires_grad_(False).eval()
    if project is not None:
        project.requires_grad_(False).eval()
    event('trained', tag=tag, step=len(groups))
    return project, sha(path)


@torch.inference_mode()
def test_a(model, tok, project, data, out):
    ids = torch.tensor(words(tok), device='cuda')
    result = {key:data[key] for key in ('train', 'test', 'swap')}
    for arm in ('train', 'real', 'zero', 'swap', 'epoch0'):
        rows = data[{'train':'train', 'swap':'swap'}.get(arm, 'test')].tolist()
        bank = torch.from_numpy(data['epoch0' if arm == 'epoch0' else 'real']).cuda()
        if arm == 'zero':
            rows = [-1]*len(rows)
        scores, vectors = [], []
        for j in range(0, len(rows), SIZE):
            group = rows[j:j+SIZE]
            u = prefix(project, bank, pad(group, SIZE))
            last, y = binary(model, u, ids)
            scores.append((y[:, 0]-y[:, 1])[:len(group)].cpu().numpy())
            vectors.append(last[:len(group)].cpu().numpy())
        result[arm+'_h'] = np.concatenate(vectors)
        if arm != 'train':
            result[arm+'_logit'] = np.concatenate(scores)
    check(all(np.isfinite(z).all() for z in result.values()), 'nonfinite result')
    check(np.ptp(result['zero_logit']) == 0 and
          np.all(result['zero_h'] == result['zero_h'][0]), 'nonconstant zero arm')
    with (out/'pred.part').open('wb') as f:
        np.savez(f, **result)
    p = out/'pred.npz'
    (out/'pred.part').replace(p)
    return sha(p), 4*len(data['test'])


def run(tag, base, tok, rms):
    out = LOCAL/'gpu'/tag
    out.mkdir(exist_ok=True, parents=True)
    scripts = ['align', 'fit', 'folds', 'pin']
    data = load(tag)
    pairs, tasks = None, None
    if tag in B:
        from . import bcards, generate
        scripts += ['bcards', 'generate']
        pairs, tasks = bcards.prepare(tok)
        fingerprint = store(out/'recipe.json', dict(
            references=sha(LOCAL/'source.json'), examples=generate.digest(pairs, tasks)))
    else:
        fingerprint = sha(LOCAL/'source.json')
    plan = dict(tag=tag, inputs=fingerprint, seed=SEED, folds=PROJECTIONS,
                code={k:sha(ROOT/f'src/{k}.py') for k in scripts}, lr_peak=lora_fit.PEAK_LR,
                alpha=16, rank=8, last=8, dropout=.1, words=CLASSES)
    lock = store(out/'plan.json', plan)
    if (out/'sealed.json').exists():
        rec = read(out/'sealed.json')
        check(lock == rec['lock'], 'changed plan')
        require(out/'state.pt', rec['weights'])
        require(out/('pred.npz' if tag in A else 'predictions.json'), rec['predictions'])
        return
    model = base.restore()
    project, weights = train(model, tok, tag, data, pairs, rms, out, lock)
    gc.collect()
    torch.cuda.empty_cache()
    if tag in A:
        digest, n = test_a(model, tok, project, data, out)
    else:
        digest, n = generate.run(model, tok, project, data, tasks, out, lock, weights)
    receipt = store(out/'sealed.json', dict(lock=lock, weights=weights, predictions=digest, n=n))
    event('sealed', tag=tag, sha=receipt, n=n)


def main(tags):
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    os.umask(0o077)
    check(tags and set(tags).issubset(set(A+B)), 'unknown fold')
    path = verify_base()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    with single_gpu(ROOT):
        event('acquired', pid=os.getpid(), name=torch.cuda.get_device_name(),
              free_mib=torch.cuda.mem_get_info()[0]//2**20)
        model = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                    attn_implementation='sdpa', device_map={'':'cuda:0'}, use_safetensors=True)
        base = FreshBase(model)
        rms = embedding_rms(model.model.embed_tokens.weight)
        for tag in tags:
            run(tag, base, tok, rms)
            gc.collect()
            torch.cuda.empty_cache()
        event('done', tags=tags)


if __name__ == '__main__':
    main(sys.argv[1:])
