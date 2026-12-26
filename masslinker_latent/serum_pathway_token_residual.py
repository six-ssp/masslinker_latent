"""Source-trained low-rank pathway-to-latent adaptation of a pretrained serum Transformer."""
import torch
from torch import nn
from torch.nn import functional as F
from masslinker_latent.serum_token_readout import SerumTokenReadout


class PathwayTokenResidual(SerumTokenReadout):
    def __init__(self, rank=12):
        super().__init__()
        self.register_buffer("path_center",torch.zeros(256,32))
        self.register_buffer("path_scale",torch.ones(256,32))
        self.query_down=nn.Linear(256,rank,bias=False)
        self.key_down=nn.Linear(32,rank,bias=False)
        self.value_down=nn.Linear(32,rank,bias=False)
        self.query_ids=nn.Parameter(torch.randn(32,rank)*.1)
        self.path_ids=nn.Parameter(torch.randn(256,rank)*.1)
        self.up=nn.Linear(rank,256,bias=False)
        nn.init.zeros_(self.up.weight)

    @torch.no_grad()
    def fit_stats(self,base,paths):
        super().fit_normalizer(base)
        self.path_center.copy_(paths.mean(0))
        std=paths.std(0,unbiased=False)
        self.path_scale.copy_(std.clamp_min(max(.10*std.median().item(),1e-5)))

    def adapt(self,base,paths):
        measured=((paths-self.path_center)/self.path_scale).clamp(-6,6)
        normalized=((base-self.center)/self.scale).clamp(-6,6)
        q=self.query_down(normalized)+self.query_ids
        k=self.key_down(measured)+self.path_ids
        logits=(q @ k.transpose(1,2))*(q.shape[-1]**-.5)
        if self.training:
            unavailable=torch.rand((len(base),1,logits.shape[-1]),device=base.device)<.15
            unavailable[:,:,0] &= ~unavailable.all(-1)
            logits=logits.masked_fill(unavailable,-1e4)
        vals=self.value_down(measured)
        update=self.up(logits.softmax(-1) @ vals)
        return base+self.scale*update

    def forward(self,pair):
        return super().forward(self.adapt(*pair))


def fit_residual(data,train,test,labels,epochs):
    torch.manual_seed(42)
    model=PathwayTokenResidual()
    x,p=(array[train] for array in data)
    model.fit_stats(x,p)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    classes=[(labels==k).nonzero().flatten() for k in (0,1)]
    per_class=min(24,max(4,(len(labels)+1)//2))
    batches=(len(labels)+2*per_class-1)//(2*per_class)
    snapshots={}
    history=[]
    for epoch in range(1,max(epochs)+1):
        model.train()
        total=0.
        for _ in range(batches):
            j=torch.cat([a[torch.randint(len(a),(per_class,))] for a in classes])
            logits=model((x[j],p[j]))
            bce=F.binary_cross_entropy_with_logits(logits,.04+.92*labels[j].float())
            rank=F.softplus(logits[:per_class,None]-logits[None,per_class:]).mean()
            loss=bce+.35*rank
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            total+=loss.item()
        history.append(total/batches)
        if epoch in epochs:
            model.fit_margin((x,p),labels)
            snapshots[epoch]=model.score(tuple(array[test] for array in data)).numpy().copy()
    return model,snapshots,history
