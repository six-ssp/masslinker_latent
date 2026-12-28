"""Fixed M6 recipe. Each fit starts from the same checked Qwen3 base."""
import gc
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from masslinker_latent.llm import lora_fit
from masslinker_latent.llm.freeze import populations
from masslinker_latent.llm.math_boundary import synthetic_cards
from masslinker_latent.llm.release_adapter import merge_adapter
from masslinker_latent.fm2.pretrain import single_gpu

from .base import (ARMS, CARD_ARMS, FOLDS, GPU, INPUT, LOCAL, M4, M4_SHA, ROOT,
                   check, event, read, require, sha, store, verify_base)
from .decode import PrefixDecoder, synthetic
from .model import (FreshBase, MetabolicKVProjector, completion_loss,
                    install, toggle_checkpoint)

IN_PIN = '9f4db1afc4ba746c6dc4fb61f09ec03ee28020f715656bea9c3c5c36969a9d24'
CLASSES = (31289,25869)
SYSTEM = 'Return one response word followed by three space-separated pathway codes. No explanation.'
WORDS = (' elevated',' baseline')


def standardize(x, train):
    y = x[train].float()
    std, avg = torch.std_mean(y, dim=0, correction=0)
    return ((x.float()-avg)/std.clamp_min(1.e-6)).clamp_(-8.,8.)


def neutral(medium, polarity):
    check(medium in ('serum','plasma') and polarity in ('positive','negative'), 'prompt vocabulary')
    return [dict(role='system',content=SYSTEM),
            dict(role='user',content=f'MS1 {medium}, {polarity} ion mode.')]


def data(fold):
    files = read(require(INPUT/'manifest.json',IN_PIN))['files']
    def load(name):
        return np.load(require(INPUT/name,files[name]),allow_pickle=False)
    with load('meta.npz') as m, load(FOLDS[fold]+'.npz') as f:
        meta = {k:m[k] for k in m.files}
        rows = {k:f[k] for k in f.files}
    train, test = populations(meta['study'][:794].tolist(),fold or 4)
    if not fold:
        test += list(range(794,874))
    check(train == rows['train'].tolist() and test == rows['test'].tolist(), 'protocol split')
    check(not set(train).intersection(test) and max(train)<693, 'external overlap')
    check(set(meta['swap'][test]) == set(test) and np.all(meta['swap'][test]!=test), 'donor')
    check(np.all(meta['study'][meta['swap']]==meta['study']), 'donor study')
    z = {}
    for arm in ('real','epoch0'):
        x = torch.from_numpy(load(arm+'.npy'))
        check(x.shape == (874,512,128) and torch.isfinite(x).all(), 'frozen cache')
        z[arm] = standardize(x,train)
    return rows,meta,z


def prepare(tok, tag, rows, meta):
    fold = int(tag[-1])
    examples, tasks = [], []
    def prompt(msg):
        return list(tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,
                                            enable_thinking=False))
    def answer(s):
        return tok.encode(s,add_special_tokens=False)+[tok.eos_token_id]
    if tag.startswith('A'):
        check([answer(w)[:-1] for w in WORDS]==[[c] for c in CLASSES],'class tokenizer')
        def question(i):
            return prompt(neutral(meta['medium'][i],meta['polarity'][i]))
        for i,y in zip(rows['train'].tolist(),rows['train_y'].tolist(),strict=True):
            codes = rows['top3'][i].tolist()
            check(len(set(codes))==3 and all(len(c)==8 and c.startswith('hsa') and
                                          c[3:].isdigit() for c in codes), 'training paths')
            target = answer(WORDS[0 if y else 1]+' '+' '.join(codes))
            check(target[0]==CLASSES[0 if y else 1],'class position')
            examples.append((i, question(i),target))
        for arm in ARMS:
            for i in rows['test'].tolist():
                tasks.append((i,arm,question(i)))
    else:
        from . import cards
        records = cards.load(fold)
        if tag[0]=='B':
            pairs = [(i,records[i]) for i in rows['train'].tolist()]
            pairs += [(-1,r) for r in synthetic_cards()]
            for i,r in pairs:
                examples.append((i,prompt(cards.messages(r)),answer(cards.sft_target(r))))
        for arm in CARD_ARMS if not fold else ('real',):
            for i in rows['test'].tolist():
                mode = {'empty':'zeroed_card','card':'full_swap'}.get(arm,'real_card')
                r = cards.present(records[i],records[meta['swap'][i]],mode)
                tasks.append((i,arm,prompt(cards.messages(r))))
    return examples,tasks


def batches(examples, epochs, seed):
    order = list(range(len(examples)))
    groups = []
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        groups.extend(order[j:j+8] for j in range(0,len(order),8))
    return groups


def train(model, z, pairs, out, tag, lock):
    short = tag[0]=='A'
    seed = 261228 + int(tag[-1]) + (0 if short else 10)
    epochs, micro, weight = (3,4,12.) if short else (2,2,1.)
    torch.manual_seed(seed)
    gates = MetabolicKVProjector().cuda().train()
    handles, params = install(model, seed)
    if not short:
        toggle_checkpoint(model,True)
    all_params = list(params.values())+list(gates.parameters())
    check({id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params.values()},
          'backbone must be frozen')
    optimizer = torch.optim.AdamW([dict(params=list(params.values())),dict(params=gates.parameters())],
                                  lr=3e-4, weight_decay=.01, fused=True)
    groups = batches(pairs,epochs,seed)
    path = out/'state.pt'
    first = 0
    if path.exists():
        cp = torch.load(path,map_location='cpu',weights_only=True)
        check(cp['lock']==lock and set(cp['loras'])==set(params),'resume lock')
        gates.load_state_dict(cp['adapter'])
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(cp['loras'][k])
        optimizer.load_state_dict(cp['optimizer'])
        torch.cuda.set_rng_state(cp['rng'])
        first = cp['step']
        del cp
    event('fit',tag=tag,train=len(pairs),steps=len(groups),resume=first,epochs=epochs,
          params=sum(v.numel() for v in all_params),max_tokens=max(len(p)+len(c)+32 for i,p,c in pairs))
    bank = z['real'].cuda()
    for j in range(first,len(groups)):
        step = j+1
        group = [pairs[i] for i in groups[j]]
        denominator = sum(len(c)+weight-1 for _,_,c in group)
        lr = lora_fit._rate(step,len(groups))
        optimizer.param_groups[0]['lr'] = lr
        optimizer.param_groups[1]['lr'] = 2*lr
        optimizer.zero_grad(set_to_none=True)
        loss = 0.
        for k in range(0,len(group),micro):
            ex = group[k:k+micro]
            index = torch.tensor([i for i,_,_ in ex],device='cuda')
            pref = gates(bank[index.clamp_min(0)],index.lt(0))
            loss += completion_loss(model, pref, ex, weight, denominator)
        norm = torch.nn.utils.clip_grad_norm_(all_params,1.,error_if_nonfinite=True)
        if step==1:
            check(gates.pathways.queries.grad.norm()>0 and gates.bands.queries.grad.norm()>0,
                  'no prefix gradient')
        optimizer.step()
        if step%16==0 or step%math.ceil(len(pairs)/8)==0:
            lora_fit._save(path,dict(lock=lock,step=step,loras={k:p.detach() for k,p in params.items()},
                                     adapter=gates.state_dict(),optimizer=optimizer.state_dict(),
                                     rng=torch.cuda.get_rng_state()))
        event('step',tag=tag,step=step,total=len(groups),loss=loss.item()/denominator,
              norm=norm.item(),epoch=step/math.ceil(len(pairs)/8),lr=lr,
              peak_mib=torch.cuda.max_memory_allocated()//2**20)
    toggle_checkpoint(model,False)
    for attn,key,module in handles:
        setattr(attn,key,module.merge())
    model.requires_grad_(False).eval()
    event('fit_done',tag=tag,step=len(groups))
    return gates.requires_grad_(False).eval(),sha(path)


def prefixes(project, z, meta, group):
    if project is None:
        return None
    values, empty = [], []
    for i,arm,_ in group:
        j = int(meta['swap'][i]) if arm=='swap' else i
        values.append(z['epoch0' if arm=='epoch0' else 'real'][j])
        empty.append(arm in ('empty','zero'))
    return project(torch.stack(values).to('cuda'),torch.tensor(empty,device='cuda'))


@torch.inference_mode()
def infer(model, gates, z, meta, tasks, out, tag, lock, weights):
    short = tag[0]=='A'
    size,limit,cap = (64,32,192) if short else (40,384,1472)
    check(max(len(x[2]) for x in tasks)+limit+32<=cap,'prompt too long')
    engine = PrefixDecoder(model,size,cap,prefill=8 if short else 4)
    engine.capture()
    synthetic(engine)
    event('decode',tag=tag,n=len(tasks))
    all_rows, seconds, tokens = [], {}, {}
    for arm in dict.fromkeys(a for _,a,_ in tasks):
        work = [v for v in tasks if v[1]==arm]
        seconds[arm],tokens[arm] = 0.,0
        for j in range(0,len(work),size):
            group = work[j:j+size]
            path = out/f'{arm}_{j:04}.json'
            if not path.exists():
                torch.cuda.synchronize()
                t = time.monotonic()
                pref = prefixes(gates,z,meta,group)
                rows,delta = engine.run([p for _,_,p in group],pref,limit,CLASSES if short else None)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-t
                results = []
                for k,((i,a,p),(ids,ended)) in enumerate(zip(group,rows,strict=True)):
                    text = model._tok_m6.decode(ids,skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
                    results.append([i,a,text,ended]+([delta[k]] if short else []))
                store(path,dict(lock=lock,weights=weights,results=results,seconds=elapsed,
                                tokens=sum(len(x) for x,_ in rows)))
            data = read(path)
            check(data['lock']==lock and data['weights']==weights,'batch lock')
            check([(r[0],r[1]) for r in data['results']]==[(i,a) for i,a,_ in group],'decode order')
            all_rows.extend(data['results'])
            seconds[arm] += data['seconds']
            tokens[arm] += data['tokens']
        event('arm',tag=tag,arm=arm,n=len(work),seconds=seconds[arm])
    check(len(all_rows)==len(tasks),'prediction coverage')
    pred = store(out/'predictions.json',all_rows)
    seal = store(out/'sealed.json',dict(lock=lock,weights=weights,n=len(tasks),predictions=pred,
                                        seconds=seconds,tokens=tokens))
    event('sealed',tag=tag,seal=seal)


def run(tag, base, tok):
    out = GPU/tag
    out.mkdir(exist_ok=True,parents=True)
    if (out/'sealed.json').exists():
        record = read(out/'sealed.json')
        require(out/'predictions.json',record['predictions'])
        require(out/'plan.json',record['lock'])
        if tag!='M40':
            require(out/'state.pt',record['weights'])
        return
    rows,meta,z = data(int(tag[-1]))
    ex,tasks = prepare(tok,tag,rows,meta)
    code = ['base','model','decode','pilot']
    conf = dict(model=sha(LOCAL/'base.json'),tag=tag,inputs=IN_PIN,
                code={k:sha(ROOT/f'src/{k}.py') for k in code},
                cards=None if tag[0]=='A' else sha(LOCAL/'cards/manifest.json'),
                seed=261228,classes=CLASSES,rank=16,alpha=32,dropout=.05)
    lock = store(out/'plan.json',conf)
    model = base.restore()
    if tag=='M40':
        manifest = read(M4/'release_qwen/manifest.json')
        merge_adapter(model,M4/'release_qwen',M4_SHA,base_hash=manifest['base_sha256'],
                      protocol_hash=manifest['protocol_sha256'],recipe_hash=manifest['recipe_sha256'])
        gates,weights = None,M4_SHA
    else:
        gates,weights = train(model,z,ex,out,tag,lock)
    model._tok_m6 = tok
    gc.collect()
    torch.cuda.empty_cache()
    infer(model,gates,z,meta,tasks,out,tag,lock,weights)


def main(tags):
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    os.umask(0o077)
    path = verify_base()
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    with single_gpu(ROOT):
        event('acquired',device=torch.cuda.get_device_name(),pid=os.getpid(),
              free_mib=torch.cuda.mem_get_info()[0]//2**20)
        model = Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                    attn_implementation='sdpa',device_map={'':'cuda:0'},use_safetensors=True)
        base = FreshBase(model)
        for tag in tags:
            check(tag in ('A1','A2','A3','A0','B1','B2','B3','B0','M40'),'fit tag')
            run(tag,base,tok)
            gc.collect()
            torch.cuda.empty_cache()
        event('done',tags=tags)


if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
