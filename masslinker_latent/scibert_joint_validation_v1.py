"""Fixed text diagnostics, with source-distinct within-context signal donors."""
from collections import defaultdict
import torch
from torch.nn import functional as F


def validation_plan(data,paired,auxiliary,seed=10000):
    eligible=paired.eligible['val'].nonzero().flatten().tolist()
    groups=defaultdict(lambda:defaultdict(list))
    for i in eligible:
        row=data.rows['val'][i];text_id=int(paired.ids['val'][i])
        # Query ID holds masked text/attention only, not target token identities.
        key=(row['study_id'],row['polarity'],int(data.legacy.domains['val'][i]),
             int(auxiliary.query_id[text_id]))
        groups[key][row['source_group']].append(i)
    rng=torch.Generator().manual_seed(seed);targets=[];donors=[];excluded=0
    for key in sorted(groups):
        sources=groups[key]
        if len(sources)<2:
            excluded+=sum(map(len,sources.values()));continue
        # One fixed acquisition per source/context; no outcome or model score used.
        selected=[rr[int(torch.randint(len(rr),(),generator=rng))] for _,rr in sorted(sources.items())]
        order=torch.randperm(len(selected),generator=rng).tolist();selected=[selected[i] for i in order]
        shifted=selected[1:]+selected[:1]
        for i,j in zip(selected,shifted):
            assert data.rows['val'][i]['source_group']!=data.rows['val'][j]['source_group']
        targets.extend(selected);donors.extend(shifted)
    return dict(indices=targets,donors=donors,eligible_acquisitions=len(eligible),
                comparable_source_context_records=len(targets),unshufflable_acquisitions=excluded,
                seed=seed,scope='One fixed acquisition per source/context; matched, frozen-text-only and shuffled use identical targets. Source groups are not verified independent patients.')


@torch.no_grad()
def evaluate_text(model,data,paired,auxiliary,plan,device,amp,batch_size=8):
    if batch_size<1:raise ValueError('Positive text validation batch required')
    model.eval();auxiliary.eval();sums={k:dict(nll=0.,correct=0,tokens=0,fields={}) for k in ['matched','text_only','shuffled']}
    indices=plan['indices'];donors=plan['donors']
    for start in range(0,len(indices),batch_size):
        ix=indices[start:start+batch_size];jx=donors[start:start+batch_size]
        ids=paired.ids['val'][torch.tensor(ix)].to(device)
        labels=auxiliary.labels[ids];selected=labels!=-100;target=labels[selected]
        field=auxiliary.field_ids[ids][selected]
        with amp():
            z=model.encode_batch(data.batch('val',ix,device));wrong=model.encode_batch(data.batch('val',jx,device))
            results={'matched':auxiliary(z,ids),'text_only':auxiliary(z,ids,use_signal=False),
                     'shuffled':auxiliary(wrong,ids)}
        for mode,result in results.items():
            token_loss=F.cross_entropy(result['logits'].float(),target,reduction='none')
            correct=result['logits'].argmax(-1)==target;acc=sums[mode]
            acc['nll']+=float(token_loss.sum());acc['correct']+=int(correct.sum());acc['tokens']+=len(target)
            for j,name in enumerate(auxiliary.field_names):
                chosen=field==j
                if not chosen.any():continue
                value=acc['fields'].setdefault(name,dict(nll=0.,correct=0,tokens=0))
                value['nll']+=float(token_loss[chosen].sum());value['correct']+=int(correct[chosen].sum());value['tokens']+=int(chosen.sum())
    def summary(value):
        n=value['tokens'];return dict(loss=value['nll']/n if n else None,
                                     accuracy=value['correct']/n if n else None,tokens=n)
    metrics={mode:dict(summary(value),fields={k:summary(v) for k,v in value['fields'].items()}) for mode,value in sums.items()}
    return dict(records=len(indices),**metrics,plan=plan,
                interpretation='Technical-context controlled language diagnostic; not disease classification or proof of biological causality.')
