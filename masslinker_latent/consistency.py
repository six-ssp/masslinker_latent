"""Two masked views with within-study/polarity VICReg-style regularization.

No disease labels, sample identities or technical metadata enter the encoder.
Grouping controls batch composition only. There are no negative identity pairs.
"""
from collections import defaultdict
import math

import torch
from torch import nn
from torch.nn import functional as F


class StudyPolarityBatchSampler:
    """Visit every training row once; shuffle pure study/polarity batches.

All randomness comes from the caller's checkpointed generator. Rewinding that
generator reconstructs the same batch order and supports exact cursor replay.
"""
    def __init__(self, records, batch_size, generator):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('Positive integer batch size required')
        groups = defaultdict(list)
        for i, row in enumerate(records):
            if (row['split'] != 'train' or not row['study_id']
                    or row['polarity'] not in ('positive', 'negative')):
                raise ValueError('Reviewed training study and polarity required')
            groups[(row['study_id'], row['polarity'])].append(i)
        if not groups:
            raise ValueError('Empty grouped training set')
        self.groups = [groups[key] for key in sorted(groups)]
        self.batch_size, self.generator = batch_size, generator

    def __len__(self):
        return sum(math.ceil(len(group)/self.batch_size) for group in self.groups)

    def __iter__(self):
        batches = []
        for group in self.groups:
            permutation = torch.randperm(len(group), generator=self.generator).tolist()
            indices = [group[i] for i in permutation]
            batches.extend(indices[i:i+self.batch_size] for i in range(0, len(indices), self.batch_size))
        for i in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[i]


def projector(dim, output_dim=64):
    if not isinstance(output_dim, int) or output_dim < 2:
        raise ValueError('Consistency projection dimension must be an integer >=2')
    return nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, output_dim))


def vicreg_loss(a, b):
    """VICReg's 25*agreement + 25*variance + covariance, single-device FP32.

The unbiased covariance uses the actual (possibly short) batch size. Single-row
batches retain reconstruction training but cannot supply a variance estimate.
The projector is used only for training; exports contain the metabolic encoder.
Reference: https://arxiv.org/abs/2105.04906 (v3).
"""
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] < 2 or len(a) < 1:
        raise ValueError('Matched nonempty [batch,features>=2] views required')
    with torch.autocast(device_type=a.device.type, enabled=False):
        a, b = a.float(), b.float()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError('Nonfinite consistency features')
        if len(a) < 2:
            zero = (a.sum()+b.sum())*0
            return zero, dict(agreement=zero.detach(), variance=zero.detach(), covariance=zero.detach())
        agreement = F.mse_loss(a, b)
        centered_a, centered_b = a-a.mean(0), b-b.mean(0)
        std_a = torch.sqrt(centered_a.var(0, unbiased=True)+1e-4)
        std_b = torch.sqrt(centered_b.var(0, unbiased=True)+1e-4)
        variance = (F.relu(1-std_a).mean()+F.relu(1-std_b).mean())/2
        covariance = a.new_zeros(())
        off_diagonal = ~torch.eye(a.shape[1], dtype=torch.bool, device=a.device)
        for centered in (centered_a, centered_b):
            cov = centered.T@centered/(len(a)-1)
            covariance = covariance+cov[off_diagonal].square().sum()/a.shape[1]
        return 25*agreement+25*variance+covariance, dict(
            agreement=agreement.detach(), variance=variance.detach(), covariance=covariance.detach())
