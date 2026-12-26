"""Matched pathway encoders testing whether visible curve shape aids a latent.

Both arms have the same parameters, 66-feature targets and latent bottleneck.
Only exposed input features differ. Window-specific query seeds still use the
two original summaries, so adding 64 probes does not multiply their parameter
count. No study identifiers or text enter the encoder.
"""
import numpy as np
import torch
from torch import nn
from .curve_pathway_inputs import fit_balanced_normalizer
from .curve_seeded_pathway import SeededCurvePathwayModel

FEATURE_DIM = 66
FEATURE_SPEC = 'area_rms_plus64_gaussian_midpoint_probes_width28.125_v1'


def fit_probe_normalizer(features, rows):
    """Apply the existing training-only balanced estimator to each feature pair."""
    x = np.asarray(features)
    if x.ndim != 3 or x.shape[-1] != FEATURE_DIM:
        raise ValueError('66 curve features per window required')
    means, scales, weights = [], [], None
    for first in range(0, FEATURE_DIM, 2):
        mean, scale, current = fit_balanced_normalizer(x[..., first:first+2], rows)
        if weights is not None: np.testing.assert_array_equal(current, weights)
        weights = current; means.append(mean); scales.append(scale)
    return np.concatenate(means, axis=-1), np.concatenate(scales, axis=-1), weights


class ProbeCurvePathwayModel(SeededCurvePathwayModel):
    def __init__(self, schema, mean, scale, config=None, input_mode='summaries_and_probes'):
        if input_mode not in {'summaries_only', 'summaries_and_probes'}:
            raise ValueError('Explicit matched input arm required')
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        scale = torch.as_tensor(scale, dtype=torch.float32).clone()
        expected = (2, len(schema['groups']), FEATURE_DIM)
        if (mean.shape != expected or scale.shape != expected or not torch.isfinite(mean).all()
                or not torch.isfinite(scale).all() or (scale < 1).any()):
            raise ValueError('Finite training-only 66-feature polarity normalizer with scale>=1 required')
        super().__init__(schema, mean[..., :2], scale[..., :2], config)
        self.feature_dim = FEATURE_DIM
        self.feature_spec = FEATURE_SPEC
        self.input_mode = input_mode
        self.mean = mean; self.scale = scale
        self.input_net[0] = nn.Linear(FEATURE_DIM, self.config.dim)
        self.reconstruction_head = nn.Linear(self.config.dim, FEATURE_DIM)
        exposed = torch.ones(FEATURE_DIM, dtype=torch.bool)
        if input_mode == 'summaries_only': exposed[2:] = False
        self.register_buffer('exposed_features', exposed)

    def normalize(self, x, polarity):
        if x.ndim != 3 or x.shape[1:] != (self.n_signals, FEATURE_DIM):
            raise ValueError('Schema-ordered 66-feature curve input required')
        if polarity.shape != (len(x),) or polarity.dtype != torch.long or ((polarity < 0) | (polarity > 1)).any():
            raise ValueError('Polarity0=positive,1=negative required')
        # Targets are always all66 features, including in the summaries-only arm.
        return (x - self.mean[polarity]) / self.scale[polarity]

    def encode_pathways(self, x, valid, polarity, masked=None):
        if valid.shape != x.shape[:2] or valid.dtype != torch.bool:
            raise ValueError('Boolean observation mask required')
        if masked is None: masked = torch.zeros_like(valid)
        if masked.shape != valid.shape or masked.dtype != torch.bool:
            raise ValueError('Boolean whole-window hidden mask required')
        hidden = masked | ~valid
        hidden_features = hidden[..., None] | ~self.exposed_features[None, None, :]
        visible = x.masked_fill(hidden_features, 0)
        normalized = self.normalize(visible, polarity).masked_fill(hidden_features, 0)
        # Keep the same two-summary sample-conditioned query route in both arms.
        signed = torch.einsum('bnf,nfd->bnd', normalized[..., :2], self.window_seed_projection)
        h = self.input_net(normalized)
        h = torch.where(hidden[..., None], self.mask_token, h)
        h = h + self.signal_id + self.polarity(polarity)[:, None, :]
        local = h[:, self.pathway_indices]
        allow = valid[:, self.pathway_indices] & self.pathway_present[None]
        observed = (~hidden)[:, self.pathway_indices] & self.pathway_present[None]
        projected = signed[:, self.pathway_indices] * observed[..., None]
        degree = self.pathway_present.sum(-1).clamp_min(1).to(normalized.dtype)
        seed = projected.sum(2) / degree.sqrt()[None, :, None]
        b, d = len(x), self.config.dim
        p, length = self.pathway_indices.shape
        local = local.reshape(b*p, length, d); allow = allow.reshape(b*p, length)
        local = torch.cat([local, self.null_token.expand(b*p, 1, d)], dim=1)
        allow = torch.cat([allow, ~allow.any(-1, keepdim=True)], dim=1)
        query = (self.pathway_query[None] + seed).reshape(b*p, 1, d)
        hpath = self.local(query, local, allow).reshape(b, p, d)
        for layer in self.pathway_blocks: hpath = layer(hpath, hpath)
        return hpath


def probe_reconstruction_terms(masked_prediction, clean_prediction, target, masked, permutation):
    if (target.ndim != 3 or len(target) < 2 or target.shape[-1] != FEATURE_DIM
            or masked_prediction.shape != target.shape or clean_prediction.shape != target.shape):
        raise ValueError('Matching 66-feature predictions for at least two acquisitions required')
    if (masked.shape != target.shape[:2] or masked.dtype != torch.bool
            or not torch.equal(masked, masked[:1].expand_as(masked)) or not masked.any() or masked.all()):
        raise ValueError('Shared whole-window mask with hidden and visible windows required')
    order = torch.arange(len(target), device=target.device)
    if (permutation.dtype != torch.long or permutation.shape != (len(target),)
            or not torch.equal(permutation.sort().values, order) or (permutation == order).any()):
        raise ValueError('Source derangement required')
    residual = masked_prediction.float() - target.float()
    tensors = dict(masked=residual[masked], clean=clean_prediction.float()-target.float(),
                   difference=(residual-residual[permutation])[masked])
    terms = {}
    for name, value in tensors.items():
        terms[name+'_summary_mse'] = value[..., :2].square().mean()
        terms[name+'_probe_mse'] = value[..., 2:].square().mean()
        # Each block has equal weight regardless of its feature count.
        terms[name+'_mse'] = terms[name+'_summary_mse'] + terms[name+'_probe_mse']
    return terms


def probe_losses(model, x, polarity, masked, permutation, difference_weight=1.):
    if difference_weight not in (0., 1.) or not torch.isfinite(x).all():
        raise ValueError('Finite targets and predeclared difference weight required')
    if not torch.equal(polarity, polarity[:1].expand_as(polarity)):
        raise ValueError('Within-polarity source microbatch required')
    valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    hidden = model(x, valid, polarity, masked)['reconstruction']
    clean = model(x, valid, polarity)['reconstruction']
    terms = probe_reconstruction_terms(hidden, clean, model.normalize(x, polarity), masked, permutation)
    terms['loss'] = terms['masked_mse'] + terms['clean_mse'] + difference_weight*terms['difference_mse']
    return terms
