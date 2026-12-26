"""Add a training-only PCA target directly to the mean of metabolic tokens."""
import torch
from torch import nn
from .curve_linear_teacher import LinearTeacherPathwayModel
from .curve_pathway_difference import reconstruction_terms


class PooledTeacherPathwayModel(LinearTeacherPathwayModel):
    def __init__(self, schema, initial, center, components, variance):
        super().__init__(schema, initial, center, components, variance)
        self.pooled_components = min(self.backbone.config.dim, len(components))
        # The extra zero-initialized head must not shift the backbone dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.pooled_teacher_head = nn.Linear(self.backbone.config.dim, self.pooled_components)
            nn.init.zeros_(self.pooled_teacher_head.weight)
            nn.init.zeros_(self.pooled_teacher_head.bias)

    def losses(self, x, polarity, masked, permutation, teacher_weight, pooled_teacher_weight):
        if teacher_weight not in (0., 1.) or pooled_teacher_weight not in (0., 1.):
            raise ValueError('Predeclared binary teacher weights required')
        if not torch.isfinite(x).all() or not torch.equal(polarity, polarity[:1].expand_as(polarity)):
            raise ValueError('Finite within-polarity microbatch required')
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        hidden = self.backbone(x, valid, polarity, masked)
        clean = self.backbone(x, valid, polarity)
        terms = reconstruction_terms(hidden['reconstruction'], clean['reconstruction'],
                                     self.backbone.normalize(x, polarity), masked, permutation)
        target = self.teacher_target(x)
        full_prediction = self.teacher_head(clean['latents'].flatten(1)).float()
        pooled_prediction = self.pooled_teacher_head(clean['latents'].mean(1)).float()
        pooled_target = target[:, :self.pooled_components]
        terms['teacher_mse'] = (full_prediction - target).square().mean()
        terms['teacher_zero_baseline'] = target.square().mean()
        terms['pooled_teacher_mse'] = (pooled_prediction - pooled_target).square().mean()
        terms['pooled_teacher_zero_baseline'] = pooled_target.square().mean()
        terms['loss'] = (terms['masked_mse'] + terms['clean_mse']
                         + teacher_weight * terms['teacher_mse']
                         + pooled_teacher_weight * terms['pooled_teacher_mse'])
        return terms
