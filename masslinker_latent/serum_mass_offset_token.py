"""Adapt frozen serum Transformer tokens with same-spectrum software mass-offset contrasts."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from masslinker_latent.serum_pathway_token_residual import PathwayTokenResidual
from masslinker_latent.serum_token_readout import SerumTokenReadout

LOCAL=32
CHANNELS=13


def elution(raw):
    w,c,b=np.split(raw.astype(np.float64),3,axis=-1)
    importance=np.abs(w)*b
    weights=importance/np.maximum(importance.sum(1,keepdims=True),1.e-15)
    c=c/1800;b=b/1800
    center=(weights*c).sum(1)
    width=np.sqrt(np.maximum((weights*((c-center[:,None])**2+b**2)).sum(1),0))
    return center.astype(np.float32),width.astype(np.float32)


def contrast_features(pair,membership):
    cr,hr,cc,hc,rank_c,rank_h=pair
    normal=membership.copy()
    normal=normal/np.maximum(normal.sum(1,keepdims=True),1.)
    path=np.empty((len(cr),256,CHANNELS),np.float32)
    local=np.empty((len(cr),LOCAL,CHANNELS),np.float32)
    ids=np.empty((len(cr),LOCAL),np.int64)
    for i in range(len(cr)):
        c,h=cc[i],hc[i]
        dc,dh=c[:,1]>0,h[:,1]>0
        shared=dc&dh
        ct,cw=elution(cr[i]);ht,hw=elution(hr[i])
        f=np.stack((dc&~dh,dh&~dc,shared,(c[:,1]-h[:,1])/8,
                    (c[:,0]-h[:,0])/8,rank_c[i,:,0]-rank_h[i,:,0],
                    (ct-ht)*shared,(cw-hw)*shared,(np.sign(c[:,0])-np.sign(h[:,0]))*shared/2,
                    c[:,1]/8,h[:,1]/8,ct*dc,ht*dh),axis=1).astype(np.float32)
        # Prioritize instability in detection or fitted amplitude. Stable tie-breaking is fixed schema order.
        priority=np.abs(f[:,3])+np.abs(f[:,4])*.25+(dc^dh).astype(np.float32)+.25*np.abs(f[:,6])
        top=np.argsort(-priority,kind="stable")[:LOCAL]
        local[i]=f[top]
        ids[i]=np.where(priority[top]>0,top+1,0)
        local[i,ids[i]==0]=0
        path[i]=normal@f
    if not all(np.isfinite(v).all() for v in (local,path)):
        raise ValueError("Nonfinite mass-offset readout")
    return tuple(torch.from_numpy(v) for v in (path,local,ids))


class MassOffsetTokenResidual(PathwayTokenResidual):
    def __init__(self):
        super().__init__()
        self.register_buffer("contrast_center",torch.zeros(256,CHANNELS))
        self.register_buffer("contrast_scale",torch.ones(256,CHANNELS))
        self.register_buffer("local_center",torch.zeros(CHANNELS))
        self.register_buffer("local_scale",torch.ones(CHANNELS))
        self.window_id=nn.Embedding(1829,12,padding_idx=0)
        self.path_id=nn.Parameter(torch.randn(256,12)*.06)
        self.query_id=nn.Parameter(torch.randn(32,12)*.06)
        self.q=nn.Linear(256,12,bias=False)
        self.phi=nn.Sequential(nn.Linear(CHANNELS,24),nn.SiLU(),nn.Linear(24,24))
        self.writer=nn.Linear(12,256,bias=False)
        nn.init.zeros_(self.writer.weight)
        nn.init.normal_(self.window_id.weight,std=.06)
        with torch.no_grad():
            self.window_id.weight[0].zero_()

    @torch.no_grad()
    def calibrate(self,data):
        x,p,contrast,local,ids=data
        self.fit_stats(x,p)
        self.contrast_center.copy_(contrast.mean(0))
        self.contrast_scale.copy_(contrast.std(0,unbiased=False).clamp_min(.04))
        active=local[ids>0]
        if len(active):
            self.local_center.copy_(active.mean(0))
            self.local_scale.copy_(active.std(0,unbiased=False).clamp_min(.12))

    def tokens(self,inputs,offset=True):
        x,p,windows,local,ids=inputs
        hist=self.adapt(x,p)
        if not offset:return hist
        pooled=((windows-self.contrast_center)/self.contrast_scale).clamp(-5,5)
        chosen=((local-self.local_center)/self.local_scale).clamp(-5,5)
        key,value=self.phi(torch.cat((pooled,chosen),dim=1)).chunk(2,dim=-1)
        positions=torch.cat((self.path_id.expand(len(x),-1,-1),self.window_id(ids)),dim=1)
        query=self.q(((hist-self.center)/self.scale).clamp(-6,6))+self.query_id
        attention=(query@(key+positions).transpose(1,2))/12**.5
        absent=torch.cat((torch.zeros(len(x),256,dtype=torch.bool,device=x.device),ids==0),1)
        if self.training:
            absent=absent|(torch.rand_like(absent,dtype=torch.float32)<.15)
        absent[:,0]=False
        expected=attention.masked_fill(absent[:,None,:],-1.e4).softmax(-1)@value
        return hist+self.scale*self.writer(expected)

    def forward(self,inputs):
        return SerumTokenReadout.forward(self,self.tokens(inputs))

    @torch.inference_mode()
    def no_contrast_score(self,inputs):
        self.eval()
        return (SerumTokenReadout.forward(self,self.tokens(inputs,False))-self.offset)/self.spread


def train(data,source,target,y,epochs):
    torch.manual_seed(42)
    model=MassOffsetTokenResidual()
    x=tuple(v[source] for v in data)
    model.calibrate(x)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    cls=[(y==k).nonzero().flatten() for k in (0,1)]
    half=min(24,max(4,(len(y)+1)//2))
    batches=(len(y)+2*half-1)//(2*half)
    snapshots={};history=[]
    for e in range(1,max(epochs)+1):
        model.train();total=0.
        for _ in range(batches):
            i=torch.cat([j[torch.randint(len(j),(half,))] for j in cls])
            s=model(tuple(v[i] for v in x))
            loss=F.binary_cross_entropy_with_logits(s,.04+.92*y[i].float())+.35*F.softplus(s[:half,None]-s[None,half:]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            total+=loss.item()
        history.append(total/batches)
        if e in epochs:
            model.fit_margin(x,y)
            snapshots[e]=model.score(tuple(v[target] for v in data)).numpy().copy()
    return model,snapshots,history
