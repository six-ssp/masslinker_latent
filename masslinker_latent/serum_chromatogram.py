"""Encode fitted MassLinker elution profiles on a specimen's relative time axis."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata
import torch
from torch import nn

N_BINS=16


def integrate(w,c,b,edges):
    # Analytic integral over a finite time interval; inactive Gaussian terms contribute zero.
    safe=np.where(b>0,b,1.)
    cdf=ndtr((edges[None,None,:]-c[:,:,None])/safe[:,:,None])
    return np.sqrt(2*np.pi)*np.einsum("wk,wkt->wt",w*b,np.diff(cdf,axis=2))


def specimen(raw,curves):
    ids=np.flatnonzero(curves[:,1]>0)
    if not len(ids):
        return np.zeros(1,int),np.zeros((1,5+N_BINS),np.float32),np.zeros(4,np.float32)
    w,c,b=np.split(raw[ids].astype(np.float64),3,axis=1)
    grid=np.linspace(0,1800,65)
    fine=integrate(w,c,b,grid)
    weight=np.abs(fine)
    weight/=weight.sum(1,keepdims=True).clip(1e-20)
    mass=weight.mean(0)
    # A uniform 20% reference avoids undefined time coordinates in long signal-free regions.
    density=.8*mass/max(mass.sum(),1e-20)+.2/len(mass)
    cumulative=np.r_[0,np.cumsum(density)]
    cumulative/=cumulative[-1]
    edges=np.interp(np.linspace(0,1,N_BINS+1),cumulative,grid)
    z=integrate(w,c,b,edges)
    z/=np.abs(z).sum(1,keepdims=True).clip(1e-20)
    shape=np.sign(z)*np.sqrt(np.abs(z))
    rms=curves[ids,1]
    area=curves[ids,0]
    q=np.quantile(rms,[.25,.5,.75])
    vals=np.column_stack([rms/8,area/8,(rms-q[1])/3,rankdata(rms)/len(ids),
                          np.maximum(-8.,np.minimum(8.,abs(area)-rms))/3,shape])
    tech=[np.log1p(len(ids))/5,q[1]/6,(q[2]-q[0])/2,np.mean(area<0)]
    return ids,vals.astype(np.float32),np.array(tech,np.float32)


class ChromatogramNetwork(nn.Module):
    def __init__(self,membership,with_shape):
        super().__init__()
        self.with_shape=with_shape
        # Fixed membership for each independent window, learned window and pathway identities.
        assignment=membership.T.clone()
        self.register_buffer("assignment",assignment/assignment.sum(1,keepdim=True).clamp_min(1),persistent=False)
        self.ids=nn.Embedding(1828,24)
        self.path_ids=nn.Parameter(torch.randn(len(membership),24)*.08)
        self.shape=nn.Sequential(nn.Conv1d(1,6,3,padding=1),nn.GELU(),nn.AvgPool1d(4),nn.Flatten())
        self.value=nn.Sequential(nn.Linear(29 if with_shape else 5,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,24))
        self.queries=nn.Parameter(torch.randn(6,24)*.2)
        self.merge=nn.Sequential(nn.Linear(6*24+24+4,80),nn.LayerNorm(80),nn.GELU(),
                                 nn.Dropout(.18),nn.Linear(80,32))
        self.classifier=nn.Sequential(nn.Linear(32,24),nn.GELU(),nn.Dropout(.15),nn.Linear(24,1))

    def forward(self,ids,values,mask,tech):
        measurements=values[:,:,:5]
        if self.with_shape:
            temporal=self.shape(values[:,:,5:].reshape(-1,1,N_BINS)).reshape(*values.shape[:2],24)
            measurements=torch.cat((measurements,temporal),-1)
        identity=self.ids(ids)*.2+(self.assignment@self.path_ids)[ids]
        content=self.value(measurements)
        window=content*(1+identity.tanh())+identity
        logits=(window@self.queries.T)/np.sqrt(24)
        weights=logits.masked_fill(~mask[:,:,None],-1e4).softmax(1)*mask[:,:,None]
        pooled=torch.einsum("blq,bld->bqd",weights,window).flatten(1)
        # Weighted identity moments retain which windows carry the largest relative signal.
        keyed=(identity*measurements[:,:,3:4]*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1).sqrt()
        z=self.merge(torch.cat((pooled,keyed,tech),1))
        return self.classifier(z).squeeze(-1),z
