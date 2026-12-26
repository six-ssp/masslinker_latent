"""Compact curve encoder and paired-acquisition reconstruction controls.

Polarity 0 is positive, 1 is negative. The exported latent has no copied input
coordinates; both decoders read only that latent. Clinical labels are unused.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class PairedCurveConfig:
    windows: int = 1828
    hidden: int = 512
    latent: int = 256

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()) or self.windows < 2:
            raise ValueError('Positive integer dimensions and at least two windows required')


class PairedCurveEncoder(nn.Module):
    def __init__(self, mean, scale, config=None):
        super().__init__()
        self.config = config or PairedCurveConfig()
        shape = (2, self.config.windows, 2)
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        scale = torch.as_tensor(scale, dtype=torch.float32).clone()
        if mean.shape != shape or scale.shape != shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale < 1).any():
            raise ValueError('Finite polarity-specific normalization and scales >= 1 required')
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.encoder = nn.Sequential(nn.Linear(self.config.windows*3, self.config.hidden),
            nn.GELU(), nn.Linear(self.config.hidden, self.config.latent))
        self.decoder = nn.Linear(self.config.latent, 2*self.config.windows*2)

    def architecture(self):
        return asdict(self.config)

    def normalize(self, x, polarity):
        if x.ndim != 3 or x.shape[1:] != (self.config.windows, 2) or not torch.isfinite(x).all():
            raise ValueError('Finite per-window curve area/RMS inputs required')
        if polarity.shape != (len(x),) or polarity.dtype != torch.long or ((polarity < 0) | (polarity > 1)).any():
            raise ValueError('Polarity must be integer 0=positive or 1=negative')
        return (x-self.mean[polarity])/self.scale[polarity]

    def encode(self, x, polarity, masked=None):
        normalized = self.normalize(x, polarity)
        if masked is None:
            masked = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        if masked.shape != x.shape[:2] or masked.dtype != torch.bool:
            raise ValueError('Boolean whole-window mask required')
        visible = normalized.masked_fill(masked[..., None], 0)
        return self.encoder(torch.cat([visible.flatten(1), masked.to(visible.dtype)], dim=1))

    def decode(self, latent):
        if latent.ndim != 2 or latent.shape[1] != self.config.latent:
            raise ValueError('Expected the exported compact latent')
        return self.decoder(latent).reshape(len(latent), 2, self.config.windows, 2)

    def forward(self, x, polarity, masked=None):
        latent = self.encode(x, polarity, masked)
        return dict(latent=latent, normalized_predictions=self.decode(latent))


def validate_pair_records(rows, split=None):
    if not rows:
        raise ValueError('Pair records required')
    keys, acquisitions = set(), set()
    for row in rows:
        study, source = row.get('study_id'), row.get('source_group')
        if not study or not source or source.startswith('unresolved') or row.get('label'):
            raise ValueError('Reviewed unlabeled specimen-pair identities required')
        if split is not None and row.get('split') != split:
            raise ValueError('Unexpected pair split')
        if (study, source) in keys:
            raise ValueError('Duplicate pair source')
        keys.add((study, source))
        for polarity in ('positive', 'negative'):
            part = row.get(polarity, {})
            sample = part.get('sample_id')
            if not sample or sample in acquisitions or part.get('label'):
                raise ValueError('Distinct unlabeled paired acquisitions required')
            acquisitions.add(sample)
    return keys


class StudyPairSampler:
    """Uniform study, then distinct specimen pairs without replacement per batch.

Independent batches may revisit sources; presentation count is not an epoch.
The cyclic derangement is drawn in every arm, including reconstruction-only.
"""
    def __init__(self, rows, batch_size):
        validate_pair_records(rows, 'train')
        if type(batch_size) is not int or batch_size < 2:
            raise ValueError('At least two pairs per batch required')
        self.studies = sorted({r['study_id'] for r in rows})
        self.groups = [torch.tensor([i for i, r in enumerate(rows) if r['study_id'] == study], dtype=torch.long)
                       for study in self.studies]
        self.batch_size = batch_size
        if min(len(g) for g in self.groups) < batch_size:
            raise ValueError('Every training study must support a distinct-pair batch')

    def draw(self, generator):
        study_index = int(torch.randint(len(self.groups), (), generator=generator))
        group = self.groups[study_index]
        indices = group[torch.randperm(len(group), generator=generator)[:self.batch_size]]
        shift = int(torch.randint(1, self.batch_size, (), generator=generator))
        permutation = torch.arange(self.batch_size).roll(shift)
        return indices, permutation, study_index


def paired_losses(model, batch, masked, permutation, objective):
    if objective not in ('self_reconstruction', 'paired_prediction', 'shuffled_prediction'):
        raise ValueError('Unknown paired-curve objective')
    if batch.ndim != 4 or batch.shape[1:] != (2, model.config.windows, 2):
        raise ValueError('Expected paired positive/negative curve arrays')
    n = len(batch)
    if masked.shape != batch.shape[:3] or masked.dtype != torch.bool:
        raise ValueError('Expected independent whole-window masks for both acquisitions')
    if permutation.shape != (n,) or permutation.dtype != torch.long:
        raise ValueError('Expected a within-study pair derangement')
    order = torch.arange(n, device=permutation.device)
    if not torch.equal(permutation.sort().values, order) or (permutation == order).any():
        raise ValueError('Shuffled-pair permutation must have no fixed points')
    polarity = torch.arange(2, device=batch.device).repeat(n)
    flat = batch.reshape(2*n, model.config.windows, 2)
    target = model.normalize(flat, polarity).reshape_as(batch)
    output = model(flat, polarity, masked.reshape(2*n, model.config.windows))
    pred = output['normalized_predictions'].reshape(n, 2, 2, model.config.windows, 2)
    own = .5*(F.mse_loss(pred[:, 0, 0], target[:, 0])+F.mse_loss(pred[:, 1, 1], target[:, 1]))
    paired = .5*(F.mse_loss(pred[:, 0, 1], target[:, 1])+F.mse_loss(pred[:, 1, 0], target[:, 0]))
    shuffled = .5*(F.mse_loss(pred[:, 0, 1], target[permutation, 1])+
                     F.mse_loss(pred[permutation, 1, 0], target[:, 0]))
    loss = own if objective == 'self_reconstruction' else .5*(own+(paired if objective == 'paired_prediction' else shuffled))
    return dict(loss=loss, self_loss=own, paired_loss=paired, shuffled_loss=shuffled,
                latent=output['latent'].reshape(n, 2, model.config.latent))
