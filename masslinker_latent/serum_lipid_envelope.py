"""A clinical neural readout for class-structured, isotope-supported native lipid candidate peaks."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LipidEnvelopeHead(nn.Module):
    def __init__(self,families,composition):
        super().__init__()
        self.register_buffer("families",families.long())
        self.register_buffer("chemistry",composition.float())
        self.register_buffer("center",torch.zeros(len(families),8))
        self.register_buffer("scale",torch.ones(len(families),8))
        self.register_buffer("offset",torch.zeros(()))
        self.register_buffer("spread",torch.ones(()))
        self.family_identity=nn.Embedding(int(families.max())+1,5)
        self.peak=nn.Sequential(nn.Linear(15,24),nn.GELU(),nn.Linear(24,16),nn.GELU())
        self.weight=nn.Linear(16,1)
        self.shape=nn.Linear(16,3)
        self.named=nn.Linear(len(families)*3,24)
        self.group=nn.Linear((int(families.max())+1)*16,24)
        self.head=nn.Sequential(nn.LayerNorm(24),nn.GELU(),nn.Dropout(.22),nn.Linear(24,12),
                                nn.GELU(),nn.Dropout(.15),nn.Linear(12,1))

    def forward(self,values):
        x=((values-self.center)/self.scale).clamp(-5,5)
        static=torch.cat([self.family_identity(self.families),self.chemistry],-1).expand(len(x),-1,-1)
        encoded=self.peak(torch.cat([x,static],-1))
        score=self.weight(encoded).squeeze(-1)
        classes=[]
        for k in range(self.family_identity.num_embeddings):
            f=self.families==k
            reliable=values[:,f,7]>0
            w=score[:,f].masked_fill(~reliable,-1e4).softmax(1)*reliable
            classes.append((w[:,:,None]*encoded[:,f]).sum(1))
        prof=F.dropout(self.shape(encoded),.18,self.training)
        latent=self.named(prof.flatten(1))+self.group(torch.cat(classes,1))
        return self.head(latent).squeeze(-1)

    @torch.no_grad()
    def normalize(self,x):
        self.center.copy_(x.mean(0))
        floors=torch.tensor([.30,.18,.40,.06,.08,.20,.40,.15])
        self.scale.copy_(torch.maximum(x.std(0,unbiased=False),floors))

    @torch.inference_mode()
    def calibrate(self,x,y):
        self.eval()
        v=self(x)
        a,b=(v[y==k].quantile(.5) for k in (0,1))
        self.offset.copy_((a+b)/2)
        self.spread.copy_(torch.maximum(v.std(unbiased=False),(b-a).abs()/2).clamp_min(1e-5))

    @torch.inference_mode()
    def score(self,x):
        self.eval()
        return (self(x)-self.offset)/self.spread


def fit(x,y,test,families,chemistry,epochs):
    torch.manual_seed(42)
    model=LipidEnvelopeHead(families,chemistry)
    model.normalize(x)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.045)
    groups=[(y==k).nonzero().flatten() for k in (0,1)]
    per_class=min(20,max(4,(len(y)+1)//2))
    batches=int(np.ceil(len(y)/(2*per_class)))
    scores,losses={},[]
    for epoch in range(1,max(epochs)+1):
        model.train()
        total=0.
        for _ in range(batches):
            j=torch.cat([g[torch.randint(len(g),(per_class,))] for g in groups])
            v=model(x[j])
            disease=F.binary_cross_entropy_with_logits(v,.04+.92*y[j].float())
            ordering=F.softplus(v[:per_class,None]-v[None,per_class:]).mean()
            loss=disease+.35*ordering
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
            total+=loss.item()
        losses.append(total/batches)
        if epoch in epochs:
            model.calibrate(x,y)
            scores[epoch]=model.score(test).numpy().copy()
    return model,scores,losses
