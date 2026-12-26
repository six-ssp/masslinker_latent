"""A single fused 32-token serum representation trained using paired MassLinker encodings."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pathway_measurements(descriptors, membership):
    """Retain coverage and abundance separately for each pathway of one serum."""
    x = np.asarray(descriptors,dtype=np.float32).reshape(-1,1828,5)
    def pool(v):
        return (membership @ np.ascontiguousarray(v.T)).T
    n = pool(x[:,:,3])
    size = np.asarray(membership.sum(1)).ravel()
    means = [pool(x[:,:,i])/np.maximum(n,1.) for i in (0,1,2,4)]
    return np.stack([n/np.maximum(1.,size)]+means,axis=-1)


class PairedSerumTokens(nn.Module):
    def __init__(self,n_pathways):
        super().__init__()
        for name in ("input_center","input_scale","old_center","old_scale"):
            self.register_buffer(name,torch.ones(32,256) if "scale" in name else torch.zeros(32,256))
        self.register_buffer("path_center",torch.zeros(n_pathways,5))
        self.register_buffer("path_scale",torch.ones(n_pathways,5))
        self.measurement = nn.Sequential(nn.Flatten(),nn.Linear(n_pathways*5,96),nn.LayerNorm(96),
                                         nn.GELU(),nn.Dropout(.15),nn.Linear(96,128))
        self.channel = nn.Sequential(nn.Linear(256,64),nn.GELU(),nn.Dropout(.10),nn.Linear(64,256))
        self.slot = nn.Parameter(torch.randn(32,128)*.1)
        self.measurement_to_token = nn.Linear(128,256,bias=False)
        self.teacher = nn.Linear(256,256)
        nn.init.eye_(self.teacher.weight)
        nn.init.zeros_(self.teacher.bias)
        self.reconstruct = nn.Sequential(nn.Linear(256,96),nn.GELU(),nn.Linear(96,n_pathways*5),
                                         nn.Unflatten(1,(n_pathways,5)))

    @torch.no_grad()
    def fit_references(self,inputs,teacher,paths):
        for x,prefix,minimum in [(inputs,"input",.02),(teacher,"old",.02),(paths,"path",.04)]:
            getattr(self,prefix+"_center").copy_(x.mean(0))
            getattr(self,prefix+"_scale").copy_(x.std(0,unbiased=False).clamp_min(minimum))

    def encode(self,inputs,paths):
        token = ((inputs-self.input_center)/self.input_scale).clamp(-8,8)
        coords = ((paths-self.path_center)/self.path_scale).clamp(-8,8)
        if self.training:
            coords = coords.masked_fill(torch.rand_like(coords[:,:,:1])<.18,0.)
        measurement = self.measurement(coords).unsqueeze(1)
        correction = self.measurement_to_token(measurement*(1+self.slot))
        return token + self.channel(token) + correction

    def objective(self,inputs,truth,paths):
        latent=self.encode(inputs,paths)
        expected=((truth-self.old_center)/self.old_scale).clamp(-8,8)
        estimate=self.teacher(latent)
        alignment=F.smooth_l1_loss(estimate,expected)
        features=((paths-self.path_center)/self.path_scale).clamp(-8,8)
        measurement=F.smooth_l1_loss(self.reconstruct(latent.mean(1)),features)
        similarity=F.normalize(estimate.mean(1),dim=1) @ F.normalize(expected.mean(1),dim=1).T /.12
        ids=torch.arange(len(similarity),device=inputs.device)
        retrieval=(F.cross_entropy(similarity,ids)+F.cross_entropy(similarity.T,ids))*.5
        # Subtract log(batch) in the recorded objective so a short final training batch has equal baseline.
        return alignment+.7*measurement+.12*(retrieval-np.log(len(ids))), (alignment,measurement,retrieval)


def train_adapter(new,old,paths,fit,valid,epochs):
    torch.manual_seed(42)
    model=PairedSerumTokens(paths.shape[1])
    model.fit_references(new[fit],old[fit],paths[fit])
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.03)
    records={}
    fit=torch.as_tensor(fit)
    for epoch in range(1,max(epochs)+1):
        model.train()
        for idx in fit[torch.randperm(len(fit))].split(42):
            loss,_=model.objective(new[idx],old[idx],paths[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if epoch in epochs and len(valid):
            model.eval()
            with torch.inference_mode():
                loss,terms=model.objective(new[valid],old[valid],paths[valid])
                estimate=model.teacher(model.encode(new[valid],paths[valid])).mean(1)
                target=((old[valid]-model.old_center)/model.old_scale).clamp(-8,8).mean(1)
                nearest=(F.normalize(estimate,dim=1) @ F.normalize(target,dim=1).T).argmax(1)
                records[epoch]=dict(objective=loss.item(),huber_alignment=terms[0].item(),
                    huber_measurements=terms[1].item(),retrieval_ce=terms[2].item(),
                    top1_correct=int((nearest==torch.arange(len(valid))).sum()),n=len(valid))
    return model.eval(),records
