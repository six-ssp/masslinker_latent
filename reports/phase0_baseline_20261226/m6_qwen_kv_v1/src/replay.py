"""Unchanged Track A checkpoints, supplementary fixed-shape first-token audit.

No optimization, no score or label input to inference. Check all four arms
with the same geometry. Keep the registered generation scores unchanged.
"""
import os
import gc
import torch
import numpy as np

from . import base, pilot, score_a
from .model import FreshBase, MetabolicKVProjector, install
from .decode import PrefixDecoder
from .paired import auc_draws
from masslinker_latent.fm2 import eval_seven as seven

DEST = base.LOCAL/'shape'
SIZE = 8


def tiles(tasks, size=SIZE):
    for j in range(0,len(tasks),size):
        group = tasks[j:j+size]
        yield group+[group[-1]]*(size-len(group)), len(group)


def replay(tag, fresh, tok):
    folder = base.GPU/tag
    seal = base.read(folder/'sealed.json')
    plan = base.read(base.require(folder/'plan.json',seal['lock']))
    base.check(plan['tag']==tag and plan['inputs']==pilot.IN_PIN, 'model provenance')
    for k,d in plan['code'].items():
        base.require(base.ROOT/f'src/{k}.py', d)
    state = torch.load(base.require(folder/'state.pt',seal['weights']),map_location='cpu',weights_only=True)
    base.check(state['lock']==seal['lock'],'checkpoint lock')
    model = fresh.restore()
    gates = MetabolicKVProjector()
    gates.load_state_dict(state['adapter'])
    gates.cuda().requires_grad_(False).eval()
    handles, params = install(model,0)
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(state['loras'][name])
        for layer,name,ad in handles:
            setattr(layer,name,ad.merge())
    model.requires_grad_(False).eval()
    rows,meta,z = pilot.data(int(tag[-1]))
    engine = PrefixDecoder(model,SIZE,128,prefill=SIZE)
    result = []
    with torch.inference_mode():
        for s in np.unique(meta['study'][rows['test']]):
            ix = np.flatnonzero(meta['study']==s).tolist()
            base.check(set(ix)<=set(rows['test']), 'held inputs only')
            prompt = lambda i: list(tok.apply_chat_template(
                pilot.neutral(meta['medium'][i],meta['polarity'][i]), tokenize=True,
                add_generation_prompt=True,enable_thinking=False))
            q = prompt(ix[0])
            base.check(all(prompt(i)==q for i in ix), 'identical text per study')
            for arm in base.ARMS:
                for group,n in tiles([(i,arm,q) for i in ix]):
                    prefix = pilot.prefixes(gates,z,meta,group)
                    _,delta = engine.run([q]*SIZE,prefix,1,pilot.CLASSES)
                    result.extend([group[j][0],arm,delta[j]] for j in range(n))
    base.check(len(result)==seal['n'], 'coverage')
    return base.store(DEST/(tag+'.json'),result)


def gpu():
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    path = base.verify_base()
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    DEST.mkdir(exist_ok=True)
    with pilot.single_gpu(base.ROOT):
        net = Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                    attn_implementation='sdpa',device_map={'':'cuda:0'},use_safetensors=True)
        fresh = FreshBase(net)
        files = {}
        for tag in score_a.FOLDS:
            files[tag] = replay(tag,fresh,tok)
            print(tag,files[tag],flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        print('verified',base.store(DEST/'sealed.json',files))


def cpu():
    base.check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU audit only')
    pins = base.read(base.INPUT/'manifest.json')['files']
    with np.load(base.require(base.INPUT/'meta.npz',pins['meta.npz'])) as meta:
        study,swap = meta['study'],meta['swap']
    y = np.load(base.require(base.INPUT/'labels.npy',pins['labels.npy'])).astype(bool)
    tables, checks = {}, {}
    for tag,d in base.read(DEST/'sealed.json').items():
        a = base.read(base.require(DEST/(tag+'.json'),d))
        folder = base.GPU/tag
        old = base.read(base.require(folder/'predictions.json',base.read(folder/'sealed.json')['predictions']))
        prev = {(i,k):s for i,k,_,_,s in old}
        new = {(i,k):s for i,k,s in a}
        base.check(len(a)==len(new) and set(new)==set(prev),'paired runs')
        for site in sorted(set(study[i] for i,k in new)):
            ids = np.flatnonzero(study==site)
            key = (score_a.SEVEN[site] if site<7 else 'polar' if site==8
                   else 'hz_all' if tag=='A0' else 'hz_cv')
            get = lambda m,k:np.array([m[i,k] for i in ids])
            u,v = seven.draws(y[ids],int(site))
            tables[key] = {k:auc_draws(y[ids],get(new,k),u,v) for k in base.ARMS}
            checks[key] = dict(previous_spread=float(np.ptp(get(prev,'zero'))),
                               fixed_spread=float(np.ptp(get(new,'zero'))),
                               swap_max=max(abs(new[i,'swap']-new[swap[i],'real']) for i in ids))
    for k,w in [('seven',seven.COUNTS[:7]),('macro',None)]:
        tables[k] = {a:np.average([tables[s][a] for s in score_a.SEVEN],weights=w,axis=0) for a in base.ARMS}
    scores = {}
    for key, row in tables.items():
        vals = {k:score_a.ci(v) for k,v in row.items()}
        for k in base.ARMS[1:]:
            vals['real-'+k] = score_a.ci(row['real']-row[k])
        scores[key] = vals
    print('scores',base.store(DEST/'scores.json',dict(scores=scores,checks=checks)))


if __name__=='__main__':
    import sys
    os.umask(0o077)
    {'gpu':gpu,'cpu':cpu}[sys.argv[1]]()
