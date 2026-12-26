"""Shared serum pathway encoder with two low-rank interaction stages."""
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F


def pathway_measurements(rbf,curves,members):
    """Per-spectrum 12-channel pathway measurements from aligned corrected W/C/B windows."""
    area,rms=curves.T
    observed=rms>0
    mask=observed.astype(np.float32)
    ranks=np.zeros_like(rms)
    if observed.any():
        ranks[observed]=rankdata(rms[observed],method="average")/observed.sum()
    w,c,b=np.split(rbf,3,axis=-1)
    # Integral fractions of individual Gaussian components scale with absolute weight times width.
    mass=np.abs(w.astype(np.float64))*b
    fr=mass/np.maximum(mass.sum(1,keepdims=True),1e-18)
    centers=c/1800.
    rt=(fr*centers).sum(1)
    width=(fr*(b/1800.)).sum(1)
    rt_sd=np.sqrt((fr*np.square(centers-rt[:,None])).sum(1))
    observed_rms=rms[observed]
    relative=(rms-np.median(observed_rms))*mask if len(observed_rms) else np.zeros_like(rms)
    channels=np.stack((area,rms,relative,ranks,area-rms,fr.max(1),rt,width,rt_sd,
                       (fr*(w<0)).sum(1)),axis=1).astype("float32")
    n=np.asarray(members@mask)
    coverage=n/np.asarray(members.sum(1)).ravel().clip(1)
    values=members@(channels*mask[:,None])
    summary=np.column_stack((coverage,np.log1p(n),values/np.maximum(n,1)[:,None])).astype("float32")
    if not np.isfinite(summary).all():raise ValueError("Nonfinite pathway descriptors")
    return summary


class CascadePathway(nn.Module):
    def __init__(self,source,rank,dropout,interaction):
        super().__init__()
        paths,channels=source.shape[1:]
        self.interaction=interaction
        self.dropout=dropout
        self.register_buffer("center",source.mean(0))
        sd=source.std(0,unbiased=False)
        self.register_buffer("scale",sd.clamp_min(.025))
        self.register_buffer("active",(sd>1e-6).float())
        self.stem=nn.Sequential(nn.Linear(channels,12),nn.GELU(),nn.Linear(12,6))
        self.content=nn.Linear(6,1)
        self.context=nn.ModuleList(nn.Linear(6,1) for _ in range(2))
        self.down=nn.ModuleList(nn.Linear(paths,rank,bias=False) for _ in range(2))
        self.up=nn.ModuleList(nn.Linear(rank,paths,bias=True) for _ in range(2))
        self.latent=nn.Sequential(nn.Linear(paths,32),nn.LayerNorm(32))
        self.decision=nn.Sequential(nn.Linear(32,24),nn.GELU(),nn.Dropout(.12),nn.Linear(24,1))
        self.skip=nn.Linear(32,1,bias=False)

    def forward(self,x):
        shared=self.stem((((x-self.center)/self.scale)*self.active).clamp(-6,6))
        content=self.content(shared).squeeze(-1)
        if self.training:
            content=F.dropout(content,p=self.dropout,training=True)
        for context,down,up in zip(self.context,self.down,self.up):
            features=context(shared).squeeze(-1)+content
            gate=torch.tanh(up(F.gelu(down(features))))
            # Equal architecture and parameter count. The ablation removes just the explicit product.
            update=content*gate if self.interaction else gate
            content=content+.5*update
        z=self.latent(content)
        return (self.skip(z)+self.decision(z)).flatten(),z
