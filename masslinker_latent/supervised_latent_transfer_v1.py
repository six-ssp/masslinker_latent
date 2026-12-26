"""Label-supervised latent adaptation; never represented as unlabeled pretraining."""
import torch
from torch import nn
from torch.nn import functional as F

def source_contrastive(z, labels, source_ids, temperature=.2):
    if z.ndim!=2 or labels.shape!=(len(z),) or source_ids.shape!=(len(z),) or temperature<=0:
        raise ValueError('Aligned latent, labels and source identities required')
    if len(z)<2:return z.sum()*0
    same_source=source_ids[:,None]==source_ids[None,:]
    positives=(labels[:,None]==labels[None,:])&~same_source
    valid=positives.any(1)
    if not valid.any():return z.sum()*0
    normalized=F.normalize(z.float(),dim=1)
    logits=normalized@normalized.T/temperature
    # Technical repeats of an anchor cannot become positives or negatives.
    selected=logits[valid].masked_fill(same_source[valid],-torch.inf)
    logp=selected-torch.logsumexp(selected,dim=1,keepdim=True)
    positive=positives[valid]
    return -(logp.masked_fill(~positive,0).sum(1)/positive.sum(1)).mean()

class SupervisedLatentTransfer(nn.Module):
    def __init__(self, backbone, mean, scale):
        super().__init__();self.backbone=backbone
        self.backbone.requires_grad_(True)
        for name,p in self.backbone.named_parameters():
            if name.startswith(('legacy.decoder_queries','legacy.decode_block.','legacy.output.','qc_output.')):p.requires_grad_(False)
        self.register_buffer('mean',mean.clone().float());self.register_buffer('scale',scale.clone().float())
        if mean.ndim!=1 or scale.shape!=mean.shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Finite training-only standardization required')
        self.head=nn.Linear(len(mean),1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,batch):
        latent=self.backbone.encode_batch(batch).flatten(1).float()
        standardized=(latent-self.mean)/self.scale
        return self.head(standardized).flatten(),latent,standardized

def objective(model,batch,labels,source_ids,initial_latent,contrastive_weight=.1,anchor_weight=.05):
    logits,latent,z=model(batch)
    classification=F.binary_cross_entropy_with_logits(logits,labels.float())
    contrastive=source_contrastive(z,labels,source_ids)
    anchor=((latent-initial_latent.detach())/model.scale).square().mean()
    loss=classification+contrastive_weight*contrastive+anchor_weight*anchor
    return loss,dict(classification=classification.detach(),contrastive=contrastive.detach(),anchor=anchor.detach())
