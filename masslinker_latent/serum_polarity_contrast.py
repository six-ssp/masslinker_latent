"""Single-acquisition serum representation learned from real paired positive and negative measurements."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from masslinker_latent.serum_threshold_gates import relative_measurements


def features(curves, matrix):
    windows,paths=[],[]
    membership=np.asarray(matrix.sum(1)).ravel()
    for c in curves:
        signal,seen=relative_measurements(c,np.ones(len(c),bool))
        counts=np.asarray(matrix @ seen.astype(np.float32)).ravel()
        mean=(matrix @ signal)/np.maximum(counts[:,None],1)
        paths.append(np.column_stack([mean,counts/membership]))
        windows.append(np.column_stack([signal,seen]))
    return tuple(torch.from_numpy(np.stack(part).astype(np.float32)) for part in (windows,paths))


class PolarityStem(nn.Module):
    def __init__(self):
        super().__init__()
        for key,n in (("window",1828),("path",256)):
            self.register_buffer(key+"_mean",torch.zeros(n,4))
            self.register_buffer(key+"_scale",torch.ones(n,4))
        self.window_channels=nn.Linear(4,3)
        self.window_map=nn.Linear(1828*3,80)
        self.path_map=nn.Linear(256*4,48)
        self.norm=nn.LayerNorm(128)

    @torch.no_grad()
    def fit_stats(self,inputs):
        for key,x in zip(("window","path"),inputs):
            getattr(self,key+"_mean").copy_(x.mean(0))
            floors=torch.tensor([.35,.65,.65,.18],dtype=x.dtype)
            getattr(self,key+"_scale").copy_(torch.maximum(x.std(0,unbiased=False),floors))

    def forward(self,inputs):
        windows,paths=inputs
        w=((windows-self.window_mean)/self.window_scale).clamp(-5,5)
        p=((paths-self.path_mean)/self.path_scale).clamp(-5,5)
        if self.training:
            w=F.dropout1d(w,.15,True)
            p=F.dropout1d(p,.15,True)
        a=self.window_map(torch.tanh(self.window_channels(w)).flatten(1))
        b=self.path_map(p.flatten(1))
        return F.gelu(self.norm(torch.cat((a,b),dim=1)))


class PolarSerum(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.ModuleList([PolarityStem(),PolarityStem()])
        self.common=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.12),
                                  nn.Linear(96,64),nn.LayerNorm(64))

    def forward(self,inputs,polarity):
        return F.normalize(self.common(self.stem[polarity](inputs)),dim=-1)


def subset(data,idx):
    return tuple(v[idx] for v in data)


def similarity_report(scores,orders):
    def direction(s):
        truth=np.diag(s)
        # Midranks and fractional top-k avoid deterministic index tie-breaking.
        def rank_metrics(a,pos):
            before=(a>pos[:,None]).sum(1)
            ties=(a==pos[:,None]).sum(1)
            rank=1+before+(ties-1)/2
            return dict(top1=float(np.clip((1-before)/ties,0,1).sum()),
                        top5=float(np.clip((5-before)/ties,0,1).sum()),
                        mrr=float(np.mean(1/rank)),median_rank=float(np.median(rank)),n=len(pos),
                        ranks=rank.tolist())
        near=s.copy()
        for i,position in enumerate(orders):
            others=[j for j in range(len(orders)) if j!=i]
            others.sort(key=lambda j:(abs(orders[j]-position),orders[j]))
            use=[i]+others[:8]
            near[i,np.setdiff1d(np.arange(len(s)),use)]=-np.inf
        return dict(all=rank_metrics(s,truth),near_order_9=rank_metrics(near,truth))
    p,n=direction(scores),direction(scores.T)
    return dict(positive_to_negative=p,negative_to_positive=n,mean_mrr=(p["all"]["mrr"]+n["all"]["mrr"])/2,
        mean_matched_cos=float(np.diag(scores).mean()),
        mean_other_cos=float(scores[~np.eye(len(scores),dtype=bool)].mean()))


@torch.inference_mode()
def rank_pairs(model,data,idx,orders):
    model.eval()
    p,n=(model(subset(data[k],idx),k) for k in (0,1))
    scores=(p @ n.T).numpy()
    return scores,similarity_report(scores,orders[idx])


def pretrain(data,fit,valid,orders,epochs,shuffle_pairs=False):
    torch.manual_seed(42)
    model=PolarSerum()
    for k in (0,1):
        model.stem[k].fit_stats(subset(data[k],fit))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.03)
    matched=np.arange(len(orders))
    if shuffle_pairs:
        rng=np.random.default_rng(42)
        cycle=rng.permutation(fit)
        matched[cycle]=np.roll(cycle,1)
    reports,losses,states={},{},{}
    for epoch in range(1,max(epochs)+1):
        model.train()
        schedule=fit[torch.randperm(len(fit)).numpy()]
        history=[]
        for idx in np.array_split(schedule,int(np.ceil(len(schedule)/32))):
            pos=model(subset(data[0],idx),0)
            neg=model(subset(data[1],matched[idx]),1)
            pairs=(pos @ neg.T)/.12
            target=torch.arange(len(idx))
            retrieval=(F.cross_entropy(pairs,target)+F.cross_entropy(pairs.T,target))*.5
            dist=torch.as_tensor(np.abs(orders[idx,None]-orders[idx][None,:]))
            keep=torch.zeros_like(dist,dtype=torch.bool)
            keep.scatter_(1,dist.argsort(1)[:,:9],True)
            hard=(F.cross_entropy(pairs.masked_fill(~keep,-1e4),target)+
                  F.cross_entropy(pairs.T.masked_fill(~keep,-1e4),target))*.5
            loss=retrieval+.25*hard
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            history.append(loss.item())
        losses[epoch]=float(np.mean(history))
        if epoch in epochs and len(valid):
            _,reports[epoch]=rank_pairs(model,data,valid,orders)
            states[epoch]={k:v.detach().clone() for k,v in model.state_dict().items()}
    return model,states,reports,losses


class PolarCancerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(64))
        self.register_buffer("scale",torch.ones(64))
        self.register_buffer("offset",torch.zeros(()))
        self.register_buffer("spread",torch.ones(()))
        self.mlp=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Dropout(.25),nn.Linear(32,16),
                               nn.LayerNorm(16),nn.GELU(),nn.Dropout(.15),nn.Linear(16,1))
        self.skip=nn.Linear(64,1,bias=False)

    def forward(self,x):
        h=((x-self.center)/self.scale).clamp(-5,5)
        return (self.mlp(h)+self.skip(F.dropout(h,.15,self.training))).squeeze(-1)

    @torch.inference_mode()
    def calibrate(self,x,y):
        self.eval()
        logits=self(x)
        a,b=(logits[y==j].quantile(.5) for j in (0,1))
        self.offset.copy_((a+b)/2)
        self.spread.copy_(torch.maximum(logits.std(unbiased=False),(a-b).abs()/2).clamp_min(1e-5))

    @torch.inference_mode()
    def score(self,x):
        self.eval()
        return (self(x)-self.offset)/self.spread


def train_head(x,y,test,epochs):
    torch.manual_seed(42)
    model=PolarCancerHead()
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0,unbiased=False).clamp_min(.012))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    classes=[(y==j).nonzero().flatten() for j in (0,1)]
    per_class=min(24,max(4,(len(y)+1)//2))
    batches=(len(y)+2*per_class-1)//(2*per_class)
    snapshots,losses={},[]
    for epoch in range(1,max(epochs)+1):
        model.train()
        total=0.
        for _ in range(batches):
            idx=torch.cat([j[torch.randint(len(j),(per_class,))] for j in classes])
            logits=model(x[idx])
            ce=F.binary_cross_entropy_with_logits(logits,.04+.92*y[idx].float())
            rank=F.softplus(logits[:per_class,None]-logits[None,per_class:]).mean()
            loss=ce+.35*rank
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            total+=loss.item()
        losses.append(total/batches)
        if epoch in epochs:
            model.calibrate(x,y)
            snapshots[epoch]=model.score(test).numpy().copy()
    return model,snapshots,losses
