"""Supervised serum encoder using source-class-conditional per-window deviations."""
import torch
from torch import nn
from torch.nn import functional as F


def spectrum_features(raw):
    if raw.ndim!=3 or raw.shape[1:]!=(1828,60) or not torch.isfinite(raw).all():
        raise ValueError("Expected a finite batch of 1828 by 60 W/C/B spectra")
    w,center,width=raw.split(20,dim=-1)
    amp=w.abs()
    total=amp.sum(-1)
    seen=total>0
    fraction=amp/total.clamp_min(1e-20).unsqueeze(-1)
    rt=(center/1800.).clamp(0,1)
    spread=(width/1800.).clamp(0,1)
    log_norm=torch.log1p(w.square().mean(-1).sqrt())
    rel=torch.zeros_like(total); rank=torch.zeros_like(total)
    for i,mask in enumerate(seen):
        if mask.any():
            z=log_norm[i,mask]
            rel[i,mask]=(z-z.median()).clamp(-6,6)/3.
            _,inverse,counts=torch.unique(z,sorted=True,return_inverse=True,return_counts=True)
            rank[i,mask]=(2*((counts.cumsum(0)-.5*counts)/len(z))-1)[inverse]
    weighted=amp*spread
    balance=(w*spread).sum(-1)/weighted.sum(-1).clamp_min(1e-20)
    rtc=(rt*fraction).sum(-1)
    rts=((rt-rtc.unsqueeze(-1)).square()*fraction).sum(-1).clamp_min(0).sqrt()
    quartiles=(rt*4).long().clamp_max(3)
    bins=[(fraction*(quartiles==k)).sum(-1) for k in range(4)]
    values=torch.stack([rel,rank,balance,*bins,rtc,rts,(fraction*spread).sum(-1)],-1)
    return values,seen


def source_reference(values,seen,labels):
    if set(labels.tolist())!={0,1}:
        raise ValueError("Both source classes required")
    keep=seen.sum(0)>=2
    if not keep.any():
        raise ValueError("No source window has two observed measurements")
    x=values[:,keep]
    m=seen[:,keep]
    count=m.sum(0)[:,None]
    weight=m[:,:,None].float()
    pooled=(x*weight).sum(0)/count
    pooled_var=((x-pooled).square()*weight).sum(0)/count
    overall=x[m].var(0,unbiased=False).clamp_min(.0025)
    pooled_var=(pooled_var*count+6*overall)/(count+6)
    means=[];scales=[]
    for cl in (0,1):
        use=weight*(labels==cl)[:,None,None]
        n=use.sum(0)
        mu=((x*use).sum(0)+6*pooled)/(n+6)
        var=(((x-mu).square()*use).sum(0)+6*(pooled_var+(pooled-mu).square()))/(n+6)
        means.append(mu)
        scales.append(var.maximum(.04*overall).clamp_min(1e-5).sqrt())
    return {"keep":keep,"mu":torch.stack(means,1),"scale":torch.stack(scales,1),
            "observed_rate":m.float().mean(0)}


class QuadraticSerumEncoder(nn.Module):
    def __init__(self,reference,quadratic):
        super().__init__()
        self.quadratic=quadratic
        for name,value in reference.items():self.register_buffer(name,value)
        windows,classes,channels=self.mu.shape
        n_features=classes*channels*4
        self.window_weight=nn.Parameter(torch.empty(windows,n_features,2))
        nn.init.normal_(self.window_weight,std=.1)
        self.to_latent=nn.Linear(windows*3,32)
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,24),nn.GELU(),nn.Dropout(.12),nn.Linear(24,1))

    def transform(self,values,seen):
        mask=seen[:,self.keep]
        z=((values[:,self.keep,None,:]-self.mu)/self.scale).clamp(-3,3)
        pos=z.clamp_min(0);neg=(-z).clamp_min(0)
        if self.quadratic:
            extra_pos=pos.square()/3.;extra_neg=neg.square()/3.
        else:
            extra_pos=F.relu(pos-1);extra_neg=F.relu(neg-1)
        phi=torch.stack((pos,neg,extra_pos,extra_neg),-1).flatten(2)
        phi=phi*mask.unsqueeze(-1)
        return phi,mask.float()-self.observed_rate

    def encode_transformed(self,phi,flag):
        windows=torch.bmm(phi.transpose(0,1),self.window_weight).transpose(0,1)
        channels=torch.cat((windows,flag[:,:,None]),dim=-1)
        channels=F.dropout(channels,.10,training=self.training)
        return self.to_latent(channels.flatten(1)/max(1.,self.observed_rate.sum().sqrt().item()))

    def forward(self,phi,flag):
        z=self.encode_transformed(phi,flag)
        return self.head(z).flatten(),z

    @torch.inference_mode()
    def predict_raw(self,raw):
        if raw.shape!=(1828,60):raise ValueError("Single spectrum must be 1828 by 60")
        vals,seen=spectrum_features(raw[None])
        return self(*self.transform(vals,seen))

    @classmethod
    def restore(cls,path):
        state=torch.load(path,weights_only=True,map_location="cpu")
        ref={k:v for k,v in state["weights"].items() if k in ("keep","mu","scale","observed_rate")}
        model=cls(ref,state["quadratic"])
        model.load_state_dict(state["weights"]);model.eval()
        return model,state
