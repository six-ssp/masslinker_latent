"""Window-coordinate residual serum embedding and its independent clinical neural readout."""
import torch
from torch import nn
from torch.nn import functional as F


class RepeatWindowEncoder(nn.Module):
    def __init__(self,center,scale,usable):
        super().__init__()
        self.register_buffer("center",center.clone())
        self.register_buffer("scale",scale.clone())
        self.register_buffer("usable",usable.clone())
        self.window=nn.Linear(center.numel(),32,bias=False)
        self.residual=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
        self.norm=nn.LayerNorm(32)

    def forward(self,x):
        x=(((x-self.center)/self.scale).clamp(-6,6)*self.usable).flatten(1)
        u=self.window(F.dropout(x,.08,training=self.training))
        return self.norm(u+.35*self.residual(u))


class RepeatClinicalHead(nn.Module):
    def __init__(self,center,scale,hidden,drop):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.readout=nn.Sequential(nn.Linear(32,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(drop),
                                   nn.Linear(hidden,16),nn.GELU(),nn.Linear(16,1))
        self.shortcut=nn.Linear(32,1,bias=False)

    def forward(self,z):
        features=((z-self.center)/self.scale).clamp(-6,6)
        return (self.readout(features)+self.shortcut(features)).flatten()
