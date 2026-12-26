"""Fixed SciBERT field queries; targets and source IDs enter only the loss."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .typed_demographics_v1 import FIELDS


class TypedSciBertReader(nn.Module):
    def __init__(self, frozen_queries, scales, latent_dim=256, heads=8):
        super().__init__()
        if frozen_queries.ndim != 2 or len(frozen_queries) != len(FIELDS):
            raise ValueError('Exactly one frozen query per field required')
        if not torch.isfinite(frozen_queries).all():
            raise ValueError('Finite query states required')
        self.register_buffer('frozen_queries', frozen_queries.detach().clone())
        self.query = nn.Linear(frozen_queries.shape[1], latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.cross = nn.MultiheadAttention(latent_dim, heads, batch_first=True, dropout=0.)
        self.outputs = nn.ModuleList(nn.Linear(latent_dim, 1) for _ in FIELDS)
        centers, widths = [], []
        for field, head in zip(FIELDS, self.outputs):
            scale = scales[field]
            if (not math.isfinite(scale['std']) or scale['std'] <= 0
                    or not math.isfinite(scale['mean']) or scale['mean'] < 0):
                raise ValueError('Nonconstant finite training calibration required')
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            if field in ('sex', 'gender'):
                p = float(scale['mean'])
                if not 0 < p < 1:
                    raise ValueError('Both training categories required')
                with torch.no_grad():
                    head.bias.fill_(torch.logit(torch.tensor(p)))
                centers.append(0.)
                widths.append(1.)
            else:
                centers.append(float(scale['mean']))
                widths.append(float(scale['std']))
        self.register_buffer('centers', torch.tensor(centers))
        self.register_buffer('widths', torch.tensor(widths))

    def forward(self, latents, use_signal=True):
        if latents.ndim != 3 or not torch.isfinite(latents).all():
            raise ValueError('Finite batch by tokens by dim latents required')
        query = self.query(self.frozen_queries).unsqueeze(0).expand(len(latents), -1, -1)
        values = self.norm(latents)
        if not use_signal:
            values = torch.zeros_like(values)
        attended = self.cross(query, values, values, need_weights=False)[0]
        return torch.cat([head(attended[:, i]) for i, head in enumerate(self.outputs)], dim=1)

    def physical_values(self, predictions):
        """Age/BMI in physical units; categorical fields remain logits."""
        return predictions * self.widths + self.centers


def typed_loss(predictions, targets, available, study_ids, source_ids, centers, widths,
               pair_weight=.5):
    """Average acquisitions per source, sources per study, then fields.

    Pair terms compare different sources within the same study. Missing targets
    may be NaN and are not used in arithmetic. Target values do not choose pairs.
    """
    if predictions.shape != targets.shape or targets.shape != available.shape:
        raise ValueError('Aligned predictions, targets and availability required')
    if predictions.ndim != 2 or predictions.shape[1] != len(FIELDS):
        raise ValueError('Four typed fields required')
    if len(study_ids) != len(predictions) or len(source_ids) != len(predictions):
        raise ValueError('Aligned study/source identities required')
    if not 0 <= pair_weight <= 1:
        raise ValueError('Pair weight must be in [0,1]')
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets[available]).all():
        raise ValueError('Finite predictions and observed targets required')
    if not torch.isfinite(widths).all() or not (widths > 0).all():
        raise ValueError('Positive finite target scales required')
    zero = predictions.sum() * 0
    absolute, pair_terms, fields = [], [], {}
    for field_index, field in enumerate(FIELDS):
        groups = {}
        for i in torch.nonzero(available[:, field_index], as_tuple=False).flatten().tolist():
            groups.setdefault((study_ids[i], source_ids[i]), []).append(i)
        study_groups = {}
        for (study, source), indices in groups.items():
            target = targets[indices, field_index]
            if not torch.equal(target, target[0].expand_as(target)):
                raise ValueError('Conflicting source targets must be quarantined')
            pred = predictions[indices, field_index]
            if field in ('sex', 'gender'):
                if not ((target == 0) | (target == 1)).all():
                    raise ValueError('Binary categorical targets required')
                loss = F.binary_cross_entropy_with_logits(pred, target)
                normalized = target[0]
            else:
                normalized = (target[0] - centers[field_index]) / widths[field_index]
                loss = F.smooth_l1_loss(pred, normalized.expand_as(pred))
            study_groups.setdefault(study, []).append((pred.mean(), normalized, loss))
        if not study_groups:
            continue
        abs_loss = torch.stack([torch.stack([x[2] for x in values]).mean()
                                for values in study_groups.values()]).mean()
        absolute.append(abs_loss)
        pair_by_study = []
        pairs = 0
        if field in ('age', 'bmi'):
            for values in study_groups.values():
                if len(values) < 2:
                    continue
                p = torch.stack([v[0] for v in values])
                y = torch.stack([v[1] for v in values])
                ix = torch.triu_indices(len(p), len(p), offset=1, device=p.device)
                pair_by_study.append(F.smooth_l1_loss(p[ix[0]] - p[ix[1]], y[ix[0]] - y[ix[1]]))
                pairs += ix.shape[1]
        pair_loss = torch.stack(pair_by_study).mean() if pair_by_study else zero
        if pair_by_study:
            pair_terms.append(pair_loss)
        fields[field] = dict(absolute=abs_loss, pair=pair_loss, pairs=pairs,
                             sources=len(groups), studies=len(study_groups))
    absolute_loss = torch.stack(absolute).mean() if absolute else zero
    pair_loss = torch.stack(pair_terms).mean() if pair_terms else zero
    return dict(loss=absolute_loss + pair_weight * pair_loss,
                absolute=absolute_loss, pair=pair_loss, fields=fields)
