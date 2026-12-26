"""Streaming held-study diagnostics for the two equally weighted feature blocks.

All acquisitions contribute with source-balanced weights. Difference diagnostics
use a fixed, label-free representative of every recorded source in each stratum.
Only one donor prediction is retained, avoiding a full stratum prediction tensor.
"""
from collections import defaultdict
import numpy as np
import torch
from .model import sample_mask


def batch_tensor(values, indices, device):
    return torch.from_numpy(np.array(values[indices], copy=True)).to(device)


def block_errors(value):
    return {'summary': value[..., :2].square().mean((-2, -1)),
            'probe': value[..., 2:].square().mean((-2, -1))}


@torch.no_grad()
def validate(model, values, rows, device, amp, config):
    model.eval()
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row['study_id'], row['polarity'])].append(i)
    generator = torch.Generator().manual_seed(config['seed'] + 10000)
    result = []
    for (study, polarity), ids in sorted(groups.items()):
        sources = defaultdict(list)
        for i in ids: sources[rows[i]['source_group']].append(i)
        representatives = {min(part, key=lambda i: rows[i]['sample_id']) for part in sources.values()}
        hidden = sample_mask(torch.ones(1, model.n_signals, dtype=torch.bool), config['mask_ratio'], generator).to(device)
        h = hidden[0]
        totals = defaultdict(float)
        first = previous = None
        pairs = 0

        def add_pair(a, b):
            nonlocal pairs
            prediction, target = a
            donor_prediction, donor_target = b
            residual = (prediction - donor_prediction) - (target - donor_target)
            for prefix, value in [('difference', residual), ('difference_zero', target-donor_target),
                                  ('donor', donor_prediction-target)]:
                for block, error in block_errors(value).items():
                    totals[prefix+'_'+block+'_mse'] += float(error)
            pairs += 1

        for start in range(0, len(ids), config['batch_size']):
            ix = ids[start:start+config['batch_size']]
            x = batch_tensor(values, ix, device)
            pol = torch.full((len(ix),), 0 if polarity == 'positive' else 1, device=device, dtype=torch.long)
            valid = torch.ones(x.shape[:2], device=device, dtype=torch.bool)
            with amp():
                masked = model(x, valid, pol, hidden.expand(len(ix), -1))
                clean = model(x, valid, pol)
            target = model.normalize(x, pol).float()
            prediction = masked['reconstruction'].float()
            weights = torch.tensor([1/(len(sources)*len(sources[rows[i]['source_group']])) for i in ix], device=device)
            for prefix, value in [('masked', (prediction-target)[:, h]),
                                  ('clean', clean['reconstruction'].float()-target), ('mean_baseline', target[:, h])]:
                for block, error in block_errors(value).items():
                    totals[prefix+'_'+block+'_mse'] += float((error*weights).sum())
            for j, i in enumerate(ix):
                if i not in representatives: continue
                current = (prediction[j, h].cpu(), target[j, h].cpu())
                for block, error in block_errors(current[0]-current[1]).items():
                    totals['own_'+block+'_mse'] += float(error)/len(sources)
                if previous is not None: add_pair(current, previous)
                else: first = current
                previous = current
        if len(sources) > 1:
            add_pair(first, previous)
            assert pairs == len(sources)
            for key in list(totals):
                if key.startswith(('difference_', 'donor_')): totals[key] /= pairs
        for prefix in ('masked', 'clean', 'mean_baseline', 'own', 'difference', 'difference_zero', 'donor'):
            if prefix+'_summary_mse' in totals:
                totals[prefix+'_mse'] = totals[prefix+'_summary_mse'] + totals[prefix+'_probe_mse']
        if not all(np.isfinite(v) for v in totals.values()): raise ValueError('Nonfinite validation metrics')
        result.append(dict(study_id=study, polarity=polarity, acquisitions=len(ids),
                           source_groups=len(sources), metrics=dict(totals)))
    studies = {}
    for study in sorted({item['study_id'] for item in result}):
        part = [r['metrics'] for r in result if r['study_id'] == study]
        studies[study] = {k: sum(r[k] for r in part if k in r)/sum(k in r for r in part)
                          for k in set().union(*(r.keys() for r in part))}
    keys = set().union(*(r.keys() for r in studies.values()))
    return dict(per_stratum=result, per_study=studies,
                study_balanced={k:sum(r[k] for r in studies.values() if k in r)/sum(k in r for r in studies.values()) for k in keys},
                metric_study_counts={k:sum(k in r for r in studies.values()) for k in keys},
                clinical_labels_used=False, acquisitions=len(rows), studies=len(studies),
                interpretation='Reconstruction and source variation diagnostics, not latent biological utility. Full latent geometry is evaluated separately.')
