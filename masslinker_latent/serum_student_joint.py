"""A learned 32D bottleneck on top of two single-spectrum clinical feature extractors."""
import torch
from torch import nn
from torch.nn import functional as F


class FormalBranch(nn.Module):
    def __init__(self,population,clinical,window_model):
        super().__init__()
        self.population=population
        self.clinical=clinical
        self.window_model=window_model

    def forward(self,values):
        a,descriptor,stats=values
        net=self.clinical
        code=self.population(descriptor)
        if self.window_model:
            w=net.features(a)
            z=net.window_layer(w)+.15*net.pathway_layer(((code-net.code_mean)/net.code_scale).clamp(-5,5))
            return z+.25*net.mixer(z)
        return net(a,code,stats)[1]


class ResidualFusion(nn.Module):
    def __init__(self,reference):
        super().__init__()
        self.register_buffer("center",reference.mean(0))
        sd=reference.std(0,unbiased=False)
        floors=torch.repeat_interleave(torch.stack([sd[:32].median(),sd[32:].median()]).clamp_min(.001)*.15,32)
        self.register_buffer("scale",sd.maximum(floors))
        self.skip=nn.Linear(64,32)
        self.mixer=nn.Sequential(nn.Linear(64,48),nn.GELU(),nn.Dropout(.10),nn.Linear(48,32))
        self.head=nn.Sequential(nn.Linear(32,24),nn.GELU(),nn.Dropout(.10),nn.Linear(24,1))
        if len(reference)>1:
            with torch.no_grad():
                x=((reference-self.center)/self.scale).clamp(-6,6)
                _,s,v=torch.linalg.svd(x,full_matrices=False)
                n=min(int((s>s.max()*1e-5).sum()),32)
                self.skip.weight[:n].copy_(v[:n]);self.skip.bias.zero_()

    def forward(self,x):
        u=((x-self.center)/self.scale).clamp(-6,6)
        z=self.skip(u)+.35*self.mixer(u)
        return self.head(z).flatten(),z


class Joint(nn.Module):
    def __init__(self,formal,student,fusion):
        super().__init__()
        self.formal=formal;self.student=student;self.fusion=fusion

    def features(self,formal,student,windows=None):
        a=self.formal(formal)
        if windows is None:
            b=self.student(student)[1]
        else:
            b=self.student(student,windows)[1]
        return torch.cat((a,b),1)

    def forward(self,formal,student,windows=None):
        return self.fusion(self.features(formal,student,windows))
