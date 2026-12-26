"""Neural serum representation with acquisition drift estimated inside each source class."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TemporalContrast(nn.Module):
    def __init__(self, center, scale, nuisance, n_window):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("nuisance", nuisance)
        self.n_window = n_window
        self.window = nn.Linear(n_window, 32, bias=False)
        self.pathway = nn.Sequential(nn.Linear(len(center)-n_window, 48), nn.LayerNorm(48),
                                     nn.GELU(), nn.Linear(48, 32))
        self.mixer = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 48), nn.GELU(),
                                   nn.Dropout(.15), nn.Linear(48,32))
        self.head = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        self.skip = nn.Linear(32, 1, bias=False)

    def standardize(self, x):
        x = ((x-self.center)/self.scale).clamp(-5,5)
        return x - .8 * ((x @ self.nuisance.T) @ self.nuisance)

    def classify(self, x):
        z = self.window(x[:, :self.n_window])+self.pathway(x[:, self.n_window:])
        z = z + .25*self.mixer(z)
        return (self.head(z)+self.skip(z)).squeeze(1), z

    def forward(self, x):
        return self.classify(self.standardize(x))


def source_groups(order, y):
    """Split each diagnosis in a fitting set by its actual within-source acquisition order."""
    groups = []
    for label in (0,1):
        indices = np.flatnonzero(y == label)
        indices = indices[np.argsort(order[indices],kind="stable")]
        if len(indices)<2:
            raise ValueError("At least two source specimens per class required for within-class contrasts")
        groups.extend(np.array_split(indices,2))
    return groups


def fit_model(features, source, query, labels, order, n_window, stable, steps):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x, y = features[source], labels[source]
    groups = source_groups(order[source], y)
    center = x.mean(0)
    variation = x.std(0, unbiased=False)
    # Exclude coordinates unseen or constant throughout this fit from every later inference.
    scale = torch.where(variation > 1e-5, variation.clamp_min(.18), torch.full_like(variation, torch.inf))
    standardized = ((x-center)/scale).clamp(-5,5)
    shift = torch.stack([standardized[groups[k+1]].mean(0)-standardized[groups[k]].mean(0)
                         for k in (0,2)])
    if stable:
        _,singular,vt = torch.linalg.svd(shift,full_matrices=False)
        nuisance = vt[singular>1e-4].contiguous()
    else:
        nuisance = shift[:0]
    net = TemporalContrast(center,scale,nuisance,n_window)
    fit_x = net.standardize(x)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.06)
    truth = torch.tensor([0.,0.,1.,1.]).repeat_interleave(8)
    estimates = {}
    for step in range(1,max(steps)+1):
        net.train()
        idx = np.concatenate([rng.choice(g,8,replace=len(g)<8) for g in groups])
        scores,z = net.classify(F.dropout(fit_x[idx],.13,training=True))
        risk = F.binary_cross_entropy_with_logits(scores,.04+.92*truth,reduction="none").reshape(4,8).mean(1)
        pair = F.softplus(scores[:16,None]-scores[None,16:]).mean()
        loss = risk.mean()+.3*pair
        if stable:
            # Pair an early specimen with the same diagnosis late, and the opposite diagnosis early;
            # repeat symmetrically for both labels and periods. All pairs are within the source.
            groups_z = F.normalize(z).reshape(4,8,-1)
            pos = (groups_z-groups_z[[1,0,3,2]]).square().sum(2)
            neg = (groups_z-groups_z[[2,3,0,1]]).square().sum(2)
            loss = loss+.22*F.relu(.3+pos-neg).mean()+.25*(risk.max()-risk.mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step in steps:
            net.eval()
            with torch.inference_mode():
                fit_scores = net.classify(fit_x)[0].numpy()
                lo,hi = (np.median(fit_scores[y==c]) for c in (0,1))
                offset = float((hi+lo)/2)
                spread = max(float(fit_scores.std()),abs(float(hi-lo))/2,1e-7)
                held = ((net(features[query])[0].numpy()-offset)/spread).copy()
                estimates[step] = held
    return estimates, net, offset, spread, [(source[g]).tolist() for g in groups]
