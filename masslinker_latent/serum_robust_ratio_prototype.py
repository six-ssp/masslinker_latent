"""Sparse within-family serum ion ratios and an episodically trained angular-prototype classifier."""
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F


def ratio_bank(raw,names):
    family=np.array([n.split()[0] for n in names])
    groups,left,right=[],[],[]
    for cl in sorted(set(family)):
        ions=np.flatnonzero(family==cl)
        a,b=np.triu_indices(len(ions),1)
        left.extend(ions[a]);right.extend(ions[b]);groups.extend([cl]*len(a))
    a,b=np.array(left),np.array(right)
    avail=(raw[:,a]>0)&(raw[:,b]>0)
    v=(np.log(np.maximum(raw[:,a],1e-30))-np.log(np.maximum(raw[:,b],1e-30))).astype(np.float32)
    return v,avail,a,b,np.asarray(groups)


def partial_nuisance(x,tech,y):
    """Within each source outcome rank-centre while retaining a single nuisance scale."""
    values=np.zeros_like(x)
    nuisance=np.zeros_like(tech,dtype=np.float64)
    for k in [0,1]:
        i=y==k
        cols=rankdata(x[i],axis=0)
        cov=rankdata(tech[i],axis=0)
        values[i]=cols-cols.mean(0)
        nuisance[i]=cov-cov.mean(0)
    cov=values.T @ nuisance
    den=np.sqrt(np.sum(values**2,0)[:,None]*np.sum(nuisance**2,0)[None,:])
    return np.divide(cov,den,out=np.zeros_like(cov),where=den>0)


def select_pairs(bank,tech,fit,labels,max_k=24):
    x,avail,left,right,groups=bank
    source=x[fit].copy()
    observed=avail[fit]
    y=labels[fit]
    keep=(observed[y==0].mean(0)>=.85)&(observed[y==1].mean(0)>=.85)
    source[~observed]=np.nan
    med=np.nanmedian(source,axis=0)
    med=np.nan_to_num(med)
    source=np.where(observed,source,med)
    cal=[source[y==t] for t in (0,1)]
    m0,m1=(np.median(z,axis=0) for z in cal)
    direction=np.where(m1>=m0,1.,-1.)
    mad=[1.4826*np.median(np.abs(z-np.median(z,axis=0)),axis=0) for z in cal]
    scale=np.maximum(.24,(mad[0]+mad[1])/2)
    rng=np.random.default_rng(42)
    deltas=[]
    for _ in range(32):
        lo,hi=(np.median(z[rng.integers(0,len(z),len(z))],axis=0) for z in cal)
        deltas.append((hi-lo)*direction)
    lower=np.quantile(np.stack(deltas),.20,axis=0)
    nuisance=np.max(np.abs(partial_nuisance(source,tech[fit],y)),axis=1)
    utility=np.maximum(0,lower)/scale*(1-.75*nuisance)
    ordered=np.argsort(-utility,kind="stable")
    chosen,degree,per_group=[],{},{}
    for j in ordered:
        if not keep[j]:continue
        a,b,cl=int(left[j]),int(right[j]),groups[j]
        if degree.get(a,0)>=3 or degree.get(b,0)>=3 or per_group.get(cl,0)>=max_k//2:continue
        chosen.append(int(j))
        degree[a]=degree.get(a,0)+1
        degree[b]=degree.get(b,0)+1
        per_group[cl]=per_group.get(cl,0)+1
        if len(chosen)==max_k:break
    if len(chosen)!=max_k:raise ValueError("Insufficient supported independent pair contrasts")
    j=np.array(chosen)
    return dict(pair=j,direction=direction[j],midpoint=((m0+m1)/2)[j],scale=scale[j],utility=utility[j],
                nuisance=nuisance[j],support=observed.mean(0)[j],left=left[j],right=right[j],group=groups[j])


def apply_pairs(bank,fit_info,k):
    x,avail,*_=bank
    idx=fit_info["pair"][:k]
    val=np.where(avail[:,idx],((x[:,idx]-fit_info["midpoint"][:k])/fit_info["scale"][:k])*
                 fit_info["direction"][:k],0.).clip(-6,6)
    return np.stack([val,avail[:,idx]],axis=-1).astype(np.float32)


class AngularRatioHead(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.pair_id=nn.Parameter(torch.randn(k,4)*.1)
        self.embed=nn.Sequential(nn.Linear(6,16),nn.GELU(),nn.Linear(16,12),nn.GELU())
        self.keys=nn.Linear(12,3)
        self.residual=nn.Linear(k,16)
        self.pool=nn.Linear(36,16)
        self.norm=nn.LayerNorm(16)
        self.register_buffer("prototypes",torch.zeros(2,16))

    def encode(self,t):
        score,mask=t[:,:,0],t[:,:,1]
        vals=self.embed(torch.cat([t,self.pair_id.expand(len(t),-1,-1)],-1))
        key=self.keys(vals).masked_fill(~mask.bool().unsqueeze(-1),-1e4)
        p=(key.softmax(1)*mask.unsqueeze(-1)).transpose(1,2) @ vals
        hid=self.pool(p.flatten(1))+self.residual(F.dropout(score,.18,self.training))
        return F.normalize(self.norm(hid),dim=-1)

    def margins(self,query,prototypes):
        similarity=query @ F.normalize(prototypes,dim=-1).T
        return (similarity[:,1]-similarity[:,0])/.20

    @torch.inference_mode()
    def calibrate(self,x,y):
        self.eval()
        vector=self.encode(x)
        self.prototypes.copy_(torch.stack([vector[y==k].mean(0) for k in (0,1)]))

    @torch.inference_mode()
    def score(self,x):
        self.eval()
        return self.margins(self.encode(x),self.prototypes)


def fit_head(x,y,test,epochs):
    torch.manual_seed(42)
    model=AngularRatioHead(x.shape[1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.045)
    classes=[(y==j).nonzero().flatten() for j in (0,1)]
    if min(map(len,classes))<3:raise ValueError("Need disjoint support/query in each source class")
    batches=max(1,int(np.ceil(len(y)/36)))
    scores,losses={},[]
    for epoch in range(1,max(epochs)+1):
        model.train()
        total=0.
        for _ in range(batches):
            support,queries=[],[]
            for cl in classes:
                sample=cl[torch.randperm(len(cl))[:36]]
                half=max(1,len(sample)//2)
                support.append(sample[:half])
                queries.append(sample[half:])
            centers=torch.stack([model.encode(x[i]).mean(0) for i in support])
            indices=torch.cat(queries)
            vectors=model.encode(x[indices])
            v=model.margins(vectors,centers)
            a,b=v[:len(queries[0])],v[len(queries[0]):]
            ce=.5*(F.binary_cross_entropy_with_logits(a,torch.full_like(a,.04))+
                   F.binary_cross_entropy_with_logits(b,torch.full_like(b,.96)))
            loss=ce+.3*F.softplus(a[:,None]-b[None,:]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            total+=loss.item()
        losses.append(total/batches)
        if epoch in epochs:
            model.calibrate(x,y)
            scores[epoch]=model.score(test).numpy().copy()
    return model,scores,losses
