"""Learned pathway latents with within-study sample-difference reconstruction.

Inputs are signed-log area and log RMS of each fitted RBF curve. The decoder
reads learned latent tokens only. Study/source identifiers control sampling;
they never enter the encoder. Difference loss reweights within-group residual
variation; it is not additional biological supervision or proof of utility.
"""
from collections import defaultdict

import torch
from torch import nn

from .model import ModelConfig,PathwayLatentModel,sample_mask


class CurvePathwayModel(PathwayLatentModel):
    def __init__(self,schema,mean,scale,config=None):
        super().__init__(schema,config or ModelConfig())
        self.feature_dim=2
        d=self.config.dim
        self.input_net=nn.Sequential(nn.Linear(2,d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.reconstruction_head=nn.Linear(d,2)
        shape=(2,self.n_signals,2)
        mean=torch.as_tensor(mean,dtype=torch.float32).clone()
        scale=torch.as_tensor(scale,dtype=torch.float32).clone()
        if mean.shape!=shape or scale.shape!=shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<1).any():
            raise ValueError('Finite training-only polarity normalizer with scale>=1 required')
        self.register_buffer('mean',mean);self.register_buffer('scale',scale)

    def normalize(self,x,polarity):
        if x.ndim!=3 or x.shape[1:]!=(self.n_signals,2):
            raise ValueError('Schema-ordered window area/RMS features required')
        if polarity.shape!=(len(x),) or polarity.dtype!=torch.long or ((polarity<0)|(polarity>1)).any():
            raise ValueError('Polarity0=positive,1=negative required')
        return (x-self.mean[polarity])/self.scale[polarity]

    def encode_pathways(self,x,valid,polarity,masked=None):
        if valid.shape!=x.shape[:2] or valid.dtype!=torch.bool:
            raise ValueError('Boolean observation mask required')
        if masked is None:masked=torch.zeros_like(valid)
        if masked.shape!=valid.shape or masked.dtype!=torch.bool:
            raise ValueError('Boolean whole-window hidden mask required')
        # Fixed normalizers never use other samples. Sanitize hidden values first.
        visible=x.masked_fill((masked|~valid)[...,None],0)
        normalized=self.normalize(visible,polarity)
        return super().encode_pathways(normalized,valid,polarity,masked)


class StudySourceSampler:
    """Uniform study, uniform available polarity, distinct sources per microbatch.

    One acquisition is selected per chosen source group. A small stratum yields
    a short microbatch instead of dropping the study or duplicating samples.
    Source groups are recorded identities, not verified global patient IDs.
    """
    def __init__(self,rows,batch_size):
        if type(batch_size)is not int or batch_size<2:raise ValueError('Batch size>=2 required')
        self.batch_size=batch_size;self.rows=rows;groups=defaultdict(lambda:defaultdict(list));seen=set()
        for i,r in enumerate(rows):
            if r.get('label') or r.get('split')!='train' or not r.get('study_id') or not r.get('source_group'):
                raise ValueError('Unlabelled training study/source records required')
            if r['polarity'] not in {'positive','negative'} or not r.get('sample_id') or r['sample_id'] in seen:
                raise ValueError('Distinct acquisition identities and known polarity required')
            seen.add(r['sample_id']);groups[(r['study_id'],r['polarity'])][r['source_group']].append(i)
        if not groups:raise ValueError('Empty training corpus')
        if any(len(g)<2 for g in groups.values()):
            raise ValueError('Every training stratum needs>=2 distinct source groups; review rather than silently drop')
        self.groups={k:[torch.tensor(g[s],dtype=torch.long) for s in sorted(g)] for k,g in groups.items()}
        self.studies=sorted({k[0] for k in groups})
        self.polarities={s:sorted(k[1] for k in groups if k[0]==s) for s in self.studies}

    def draw(self,generator):
        study=self.studies[int(torch.randint(len(self.studies),(),generator=generator))]
        poles=self.polarities[study];polarity=poles[int(torch.randint(len(poles),(),generator=generator))]
        groups=self.groups[(study,polarity)]
        chosen=torch.randperm(len(groups),generator=generator)[:min(self.batch_size,len(groups))]
        ids=torch.tensor([int(groups[i][torch.randint(len(groups[i]),(),generator=generator)]) for i in chosen],dtype=torch.long)
        shift=int(torch.randint(1,len(ids),(),generator=generator))
        return ids,torch.arange(len(ids)).roll(shift),(study,polarity)


def reconstruction_terms(masked_prediction,clean_prediction,target,masked,permutation):
    n=len(target)
    if n<2 or target.ndim!=3 or target.shape[-1]!=2 or masked_prediction.shape!=target.shape or clean_prediction.shape!=target.shape:
        raise ValueError('Matching predictions for at least two acquisitions required')
    if masked.shape!=target.shape[:2] or masked.dtype!=torch.bool or not torch.equal(masked,masked[:1].expand_as(masked)):
        raise ValueError('Shared whole-window mask required for within-stratum difference comparison')
    if not masked.any() or masked.all():raise ValueError('Both hidden and visible windows required')
    order=torch.arange(n,device=target.device)
    if permutation.dtype!=torch.long or permutation.shape!=(n,) or not torch.equal(permutation.sort().values,order) or (permutation==order).any():
        raise ValueError('Source derangement required')
    masked_error=(masked_prediction.float()-target.float())[masked]
    clean_error=clean_prediction.float()-target.float()
    residual=masked_prediction.float()-target.float()
    delta=(residual-residual[permutation])[masked]
    return dict(masked_mse=masked_error.square().mean(),clean_mse=clean_error.square().mean(),
                difference_mse=delta.square().mean(),mean_prediction_baseline=target.float()[masked].square().mean())


def losses(model,x,polarity,masked,permutation,difference_weight):
    if difference_weight not in (0.,1.):raise ValueError('Predeclared ablation weight0 or1 required')
    if not torch.isfinite(x).all():raise ValueError('Finite curve input required')
    if not torch.equal(polarity,polarity[:1].expand_as(polarity)):
        raise ValueError('Within-polarity microbatch required')
    valid=torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
    hidden=model(x,valid,polarity,masked)['reconstruction']
    clean=model(x,valid,polarity)['reconstruction']
    target=model.normalize(x,polarity)
    terms=reconstruction_terms(hidden,clean,target,masked,permutation)
    terms['loss']=terms['masked_mse']+terms['clean_mse']+difference_weight*terms['difference_mse']
    return terms


@torch.no_grad()
def validate(model,x,rows,device,amp,config):
    model.eval();groups=defaultdict(list)
    for i,r in enumerate(rows):groups[(r['study_id'],r['polarity'])].append(i)
    generator=torch.Generator().manual_seed(config['seed']+10000)
    results=[]
    for (study,polarity),ids in sorted(groups.items()):
        hidden=sample_mask(torch.ones(1,model.n_signals,dtype=torch.bool),config['mask_ratio'],generator)
        predictions=[];targets=[];clean_errors=[];latents=[]
        for start in range(0,len(ids),config['batch_size']):
            ix=ids[start:start+config['batch_size']];batch=x[ix].to(device)
            pol=torch.full((len(ix),),0 if polarity=='positive' else 1,device=device,dtype=torch.long)
            valid=torch.ones(batch.shape[:2],device=device,dtype=torch.bool)
            with amp():
                masked=model(batch,valid,pol,hidden.to(device).expand(len(ix),-1))
                clean=model(batch,valid,pol)
                target=model.normalize(batch,pol)
            predictions.append(masked['reconstruction'].float().cpu());targets.append(target.float().cpu())
            clean_errors.append((clean['reconstruction'].float()-target.float()).square().mean((1,2)).cpu())
            latents.append(clean['latents'].float().cpu().flatten(1))
        pred,target=torch.cat(predictions),torch.cat(targets);z=torch.cat(latents)
        clean_error=torch.cat(clean_errors);h=hidden[0]
        sources=defaultdict(list)
        for j,i in enumerate(ids):sources[rows[i]['source_group']].append(j)
        weights=torch.tensor([1/(len(sources)*len(sources[rows[i]['source_group']])) for i in ids])
        values=dict(clean_mse=float((clean_error*weights).sum()),
                    masked_mse=float(((pred[:,h]-target[:,h]).square().mean((1,2))*weights).sum()),
                    mean_prediction_baseline=float((target[:,h].square().mean((1,2))*weights).sum()),
                    latent_std_mean=float(z.std(0,unbiased=False).mean()))
        representatives=torch.tensor([min(members,key=lambda j:rows[ids[j]]['sample_id']) for _,members in sorted(sources.items())])
        if len(representatives)>1:
            p,t=pred[representatives][:,h],target[representatives][:,h]
            donor=torch.arange(len(representatives)).roll(1)
            values.update(difference_mse=float(((p-p[donor])-(t-t[donor])).square().mean()),
                          difference_zero_baseline=float((t-t[donor]).square().mean()),
                          own_masked_mse_representatives=float((p-t).square().mean()),
                          donor_masked_mse_representatives=float((p[donor]-t).square().mean()))
        results.append(dict(study_id=study,polarity=polarity,acquisitions=len(ids),source_groups=len(sources),metrics=values))
    studies={}
    for study in sorted({r['study_id'] for r in results}):
        part=[r['metrics'] for r in results if r['study_id']==study]
        studies[study]={k:sum(r[k] for r in part if k in r)/sum(k in r for r in part) for k in set().union(*(r.keys() for r in part))}
    keys=set().union(*(r.keys() for r in studies.values()))
    return dict(per_stratum=results,per_study=studies,
                study_balanced={k:sum(r[k] for r in studies.values() if k in r)/sum(k in r for r in studies.values()) for k in keys},
                metric_study_counts={k:sum(k in r for r in studies.values()) for k in keys},
                acquisitions=len(rows),studies=len(studies),clinical_labels_used=False,
                interpretation='Held-study reconstruction and sample dependence, not classification utility or verified patient independence.')
