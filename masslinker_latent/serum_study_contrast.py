"""Neural serum encoder trained to distinguish samples measured in the same study."""
import torch
from torch import nn
from torch.nn import functional as F


class StudyContrastEncoder(nn.Module):
    def __init__(self, membership):
        super().__init__()
        self.register_buffer("membership", membership.to_sparse().coalesce(), persistent=False)
        self.register_buffer("sizes", membership.sum(1).clamp_min(1), persistent=False)
        windows = membership.shape[1]
        self.windows = nn.Sequential(nn.Linear(3*windows,96),nn.LayerNorm(96),nn.GELU())
        self.paths = nn.Sequential(nn.Linear(3*len(membership),64),nn.LayerNorm(64),nn.GELU())
        self.content = nn.Sequential(nn.Linear(160,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48))
        self.technical = nn.Sequential(nn.Linear(5,24),nn.GELU(),nn.Linear(24,8))
        self.contrast = nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,32))
        self.decoder = nn.Linear(56,windows)
        self.tech_decoder = nn.Linear(8,5)

    def encode(self, curves):
        area,rms = curves.unbind(-1)
        seen = (rms>0).to(rms.dtype)
        n = seen.sum(1,keepdim=True).clamp_min(1)
        mean = rms.sum(1,keepdim=True)/n
        relative = (rms-mean)*seen
        deviation = (relative.square().sum(1,keepdim=True)/n).clamp_min(1e-4).sqrt()
        shape = (area.abs()-rms)*seen
        sketch = torch.cat([seen, relative/2, shape.clamp(-8,8)/3],1)/n.sqrt()
        def pool(x):
            return torch.sparse.mm(self.membership,x.T.contiguous()).T
        counts = pool(seen)
        pathways = torch.cat([counts/self.sizes,pool(relative)/counts.clamp_min(1)/2,
                              pool(shape)/counts.clamp_min(1)/3],1)
        content = self.content(torch.cat([self.windows(sketch),self.paths(pathways)],1))
        tech = torch.cat([n.log()/5,mean/6,deviation/2,shape.sum(1,keepdim=True)/n/3,
                          (area<0).sum(1,keepdim=True)/n],1)
        return torch.cat([content,self.technical(tech)],1),relative,seen,tech

    def forward(self, x):
        return self.encode(x)[0]


def corrupt(x, support, generator):
    """Thin only truly detected windows, using a foreign reference study's empirical coverage."""
    shape = x.shape[:2]
    random = lambda size: torch.rand(size,generator=generator,device=x.device)
    # min_keep bounds the influence of a poorly overlapping reference instrument.
    min_keep = .35+.45*random((len(x),1))
    keep = random(shape)<(min_keep+(1-min_keep)*support)
    seen = x[:,:,1]>0
    # Retain the best-supported window for a nonempty input even on a sparse instrument.
    strongest = x[:,:,1].argmax(1,keepdim=True)
    keep.scatter_(1,strongest,True)
    gain = (2*random((len(x),1))-1)*.85+(random(shape)-.5)*.24
    scaled = x.sign()*torch.log1p(torch.expm1(x.abs().clamp_max(40))*gain.exp()[:,:,None])
    return scaled*(seen&keep)[:,:,None]


def contrast_loss(za,zb,studies,groups):
    """Only different source groups measured in the same study contribute negative pairs."""
    scores = F.normalize(za)@F.normalize(zb).T/.13
    allowed = (studies[:,None]==studies)&(groups[:,None]!=groups)
    allowed.fill_diagonal_(True)
    masked = scores.masked_fill(~allowed,-1e4)
    truth = torch.arange(len(scores),device=scores.device)
    return (F.cross_entropy(masked,truth,reduction="none")+
            F.cross_entropy(masked.T,truth,reduction="none"))/2


def pretrain_loss(net,x,studies,groups,support,generator):
    _,reference,seen,tech = net.encode(x)
    a = corrupt(x,support[torch.randint(len(support),(len(x),),generator=generator)],generator)
    b = corrupt(x,support[torch.randint(len(support),(len(x),),generator=generator)],generator)
    rep,_,_,_ = net.encode(torch.cat((a,b)))
    za,zb = rep.chunk(2)
    contrast = contrast_loss(net.contrast(za[:,:48]),net.contrast(zb[:,:48]),studies,groups)
    signal = reference.detach().clamp(-6,6)
    def reconstruction(z,view):
        weights = seen*(.25+.75*(view[:,:,1]==0))
        error = F.smooth_l1_loss(net.decoder(z),signal,reduction="none")
        return (error*weights).sum(1)/weights.sum(1).clamp_min(1)
    recovery = (reconstruction(za,a)+reconstruction(zb,b))/2
    auxiliary = F.mse_loss(net.tech_decoder(rep[:,48:]),tech.repeat(2,1),reduction="none")
    auxiliary = auxiliary.reshape(2,len(x),-1).mean((0,2))
    return contrast,recovery,auxiliary
