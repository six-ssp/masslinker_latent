"""A training-only linear PCA readout for sample-preserving pathway latents.

The frozen PCA must be fitted on unlabelled training curves. Its coordinates
are a learning target, never an encoder input or an exported latent bypass.
This module does not fit a PCA, load clinical labels or launch training.
"""
import torch
from torch import nn

from .curve_seeded_pathway import SeededCurvePathwayModel
from .model import ModelConfig
from .curve_pathway_difference import reconstruction_terms


class LinearTeacherPathwayModel(nn.Module):
    def __init__(self, schema, initial, center, components, variance):
        super().__init__()
        if (initial.get('format') != 'curve_seeded_pathway_encoder_v1'
                or initial.get('stage') != 'pretrain' or initial.get('classes') != {}
                or initial.get('schema_id') != schema['schema_id']):
            raise ValueError('Fresh matching pure metabolic encoder required')
        state = initial['model']
        self.backbone = SeededCurvePathwayModel(schema, state['mean'], state['scale'],
                                               ModelConfig(**initial['model_config']))
        self.backbone.load_state_dict(state, strict=True)
        n = self.backbone.n_signals * 2
        center = torch.as_tensor(center, dtype=torch.float32).clone()
        components = torch.as_tensor(components, dtype=torch.float32).clone()
        variance = torch.as_tensor(variance, dtype=torch.float32).clone()
        if (center.shape != (n,) or components.ndim != 2 or components.shape[1] != n
                or not 0 < components.shape[0] <= n or variance.shape != (len(components),)
                or not all(torch.isfinite(v).all() for v in [center, components, variance])
                or (variance <= 0).any()):
            raise ValueError('Finite compatible training PCA and positive variances required')
        self.register_buffer('teacher_center', center)
        self.register_buffer('teacher_components', components)
        self.register_buffer('teacher_scale', variance.sqrt().clamp_min(1e-3))
        cfg = self.backbone.config
        self.teacher_head = nn.Linear(cfg.latent_tokens * cfg.dim, len(components))
        # A zero head starts without arbitrary large PCA predictions; both
        # paired arms use the same initialization and optimizer parameter set.
        nn.init.zeros_(self.teacher_head.weight)
        nn.init.zeros_(self.teacher_head.bias)

    def encode(self, x, polarity, masked=None):
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return self.backbone.encode(x, valid, polarity, masked)

    @torch.no_grad()
    def teacher_target(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.backbone.n_signals, 2) or not torch.isfinite(x).all():
            raise ValueError('Finite raw signed-log curve summaries required')
        # Teacher coordinates are deliberately computed in FP32 even when
        # the trainable encoder runs in BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return ((x.float().flatten(1) - self.teacher_center) @ self.teacher_components.T) / self.teacher_scale

    def losses(self, x, polarity, masked, permutation, teacher_weight):
        if teacher_weight not in (0., 1.):
            raise ValueError('Predeclared paired teacher weight0 or1 required')
        if not torch.isfinite(x).all() or not torch.equal(polarity, polarity[:1].expand_as(polarity)):
            raise ValueError('Finite within-polarity training microbatch required')
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        hidden = self.backbone(x, valid, polarity, masked)
        clean = self.backbone(x, valid, polarity)
        target = self.backbone.normalize(x, polarity)
        terms = reconstruction_terms(hidden['reconstruction'], clean['reconstruction'], target, masked, permutation)
        projected = self.teacher_head(clean['latents'].flatten(1)).float()
        teacher = self.teacher_target(x)
        terms['teacher_mse'] = (projected - teacher).square().mean()
        terms['teacher_zero_baseline'] = teacher.square().mean()
        terms['loss'] = terms['masked_mse'] + terms['clean_mse'] + teacher_weight * terms['teacher_mse']
        return terms

    def export_backbone(self):
        """Only the metabolic encoder is exported; no PCA buffers or teacher head."""
        return {k: v.detach().cpu().clone() for k, v in self.backbone.state_dict().items()}
