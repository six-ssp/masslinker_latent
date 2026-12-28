"""Position-preserving, unlabelled metric learning on 512 physical tokens."""
import torch
from torch import nn
from torch.nn import functional as F

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import v2_model


class Encoder(v2_model.Model):
    def __init__(self, graphs, k=4):
        super().__init__(graphs, d=128, depth=4, fine=True, fix_mim=True,
                         gamma=.1, drop_path=.1)
        if k not in (2, 4):
            raise ValueError('two or four coordinates per token')
        self.k = k
        self.retrieve = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, k))
        self.band_reconstruct = v2_model.decoder(self.d, 2)
        # Retain the old fine-grid decoder solely for the historic audit.
        self.reconstruct.requires_grad_(False)
        del self.subbands

    def project(self, z):
        """Return raw ordered coordinates. Centering belongs to the pair loss."""
        return self.retrieve(z).flatten(1).float()

    def coarse(self, z):
        return torch.cat((self.path_reconstruct(z[:, :256]),
                          self.band_reconstruct(z[:, 256:])), dim=1).float()

    def targets(self, x, sign, hide, paths):
        """Average visible cells only. Never train on a partially unmasked token."""
        with torch.autocast(x.device.type, enabled=False):
            seen = (x[:, :, 2:] > 0).float()
            values = x[:, :, :2].float() * seen
            edges = self.edges[sign]
            pcount = edges @ seen.index_select(1, self.bins)
            pmean = (edges @ values.index_select(1, self.bins)) / pcount.clamp_min(1)
            exposed = edges @ (~hide).index_select(1, self.bins).float().unsqueeze(-1)
            pvalid = paths & (exposed.squeeze(-1) == 0) & (pcount.squeeze(-1) > 0)
            bcount = seen.view(len(x), 256, 32, 1).sum(2)
            bmean = values.view(len(x), 256, 32, 2).sum(2) / bcount.clamp_min(1)
            bvalid = hide.reshape(len(x), 256, 32).all(2) & (bcount.squeeze(-1) > 0)
            return torch.cat((pmean, bmean), 1), torch.cat((pvalid, bvalid), 1)

    def mim(self, z, x, sign, group, hide, paths):
        y, valid = self.targets(x, sign, hide, paths)
        same = (group[:, None] == group).float()
        return v2_model.centered_loss(self.coarse(z), y, valid, same)


def _mine(dist, allowed, margin):
    """Union of nearest three valid negatives and closest semi-hard negative."""
    def nearest(mask, k):
        ix = dist.masked_fill(~mask, torch.inf).topk(min(len(dist), k), largest=False).indices
        return torch.zeros_like(mask).scatter_(1, ix, True) & mask
    gap = dist - dist.diagonal()[:, None]
    semi = allowed & (gap > 0) & (gap < margin)
    return nearest(allowed, 3) | nearest(semi, 1)


def _direction(dist, allowed, kind, margin):
    chosen = _mine(dist, allowed, margin)
    delta = dist.diagonal()[:, None] - dist + margin
    cost = delta.relu() if kind == 'hinge' else F.softplus(delta, beta=6.)
    return (cost * chosen).sum(1) / chosen.sum(1).clamp_min(1)


def contrast(u, v, group, donor, kind='hinge', margin=.25, valid=None):
    """Symmetric cross-view loss. Groups pin both endpoint protocols.

    Invalid rows enter neither batch centering nor the negative pool. Repeated
    subjects cannot be negatives. Each active pair has equal weight.
    """
    if kind not in ('hinge', 'soft', 'nce') or margin <= 0:
        raise ValueError('unknown contrast mode or invalid margin')
    with torch.autocast(u.device.type, enabled=False):
        same = group[:, None] == group
        if valid is not None:
            same = same & valid[:, None] & valid[None, :]
        weights = same.float() / same.sum(1, keepdim=True).clamp_min(1)
        a, b = (F.normalize(x.float() - weights @ x.float(), dim=1) for x in (u, v))
        allowed = same & (donor[:, None] != donor)
        active = allowed.any(1)
        sim = a @ b.T
        if kind == 'nce':
            eye = torch.eye(len(u), device=u.device, dtype=torch.bool)
            score = (sim / .15).masked_fill(~(allowed | eye), -1.e4)
            row = .5 * (score.logsumexp(1) + score.logsumexp(0)) - score.diagonal()
        else:
            # Exact squared distance even for zero vectors in a constant group.
            dist = (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2*sim).clamp_min(0.)
            row = .5 * (_direction(dist, allowed, kind, margin)
                        + _direction(dist.T, allowed, kind, margin))
        count = active.sum()
        return (row * active).sum() / count.clamp_min(1), count
