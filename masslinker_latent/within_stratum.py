"""Label-free paired-source sampling and cross-view discrimination within strata."""
import collections
import math

import torch
from torch.nn import functional as F


class PairSampler:
    def __init__(self, records):
        if not records:
            raise ValueError('Records are required')
        grouped = collections.defaultdict(lambda: collections.defaultdict(list))
        for i, row in enumerate(records):
            if not row.get('study_id') or not row.get('subject_id') or row.get('polarity') not in ('positive', 'negative'):
                raise ValueError('Reviewed source, study and polarity are required')
            if row.get('label'):
                raise ValueError('Contrastive sampler must not use labeled records')
            grouped[(row['study_id'], row['polarity'])][row['subject_id']].append(i)
        strata = {key:i for i,key in enumerate(sorted(grouped))}
        sources = {key:i for i,key in enumerate(sorted({(r['study_id'], r['subject_id']) for r in records}))}
        self.stratum_ids = torch.tensor([strata[(r['study_id'], r['polarity'])] for r in records])
        self.source_ids = torch.tensor([sources[(r['study_id'], r['subject_id'])] for r in records])
        self.groups = [[grouped[key][s] for s in sorted(grouped[key])] for key in sorted(grouped) if len(grouped[key]) >= 2]
        if not self.groups:
            raise ValueError('At least one stratum with two distinct sources is required')
        self.eligible_indices = torch.tensor(sorted(i for group in self.groups for ids in group for i in ids))

    def draw(self, batch_size, generator):
        if type(batch_size) is not int or batch_size < 2 or batch_size % 2:
            raise ValueError('An even paired batch size is required')
        indices = []
        for _ in range(batch_size//2):
            group = self.groups[int(torch.randint(len(self.groups), (), generator=generator))]
            pair = torch.randperm(len(group), generator=generator)[:2]
            for source_index in pair.tolist():
                choices = group[source_index]
                indices.append(choices[int(torch.randint(len(choices), (), generator=generator))])
        return torch.tensor(indices, dtype=torch.long)


def negative_mask(strata, sources):
    if strata.ndim != 1 or sources.shape != strata.shape or len(strata) < 2:
        raise ValueError('Aligned source/stratum vectors with at least two rows required')
    negative = (strata[:, None] == strata[None, :]) & (sources[:, None] != sources[None, :])
    if not negative.any(1).all():
        raise ValueError('Every anchor requires a different-source negative in its stratum')
    return negative


def contrastive_loss(a, b, strata, sources, temperature=.2):
    if a.ndim != 2 or a.shape != b.shape or len(a) != len(strata) or a.shape[1] < 1:
        raise ValueError('Two aligned matrices of context vectors required')
    if not math.isfinite(temperature) or temperature <= 0 or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Finite embeddings and positive temperature required')
    negative = negative_mask(strata, sources)
    cosine = F.normalize(a.float(), dim=1, eps=1e-8) @ F.normalize(b.float(), dim=1, eps=1e-8).T
    eye = torch.eye(len(a), dtype=torch.bool, device=a.device)
    logits = (cosine/temperature).masked_fill(~(negative | eye), float('-inf'))
    positive = logits.diagonal()
    per_anchor = .5*(logits.logsumexp(1)-positive+logits.logsumexp(0)-positive)
    targets = torch.arange(len(a), device=a.device)
    accuracy = .5*((logits.argmax(1) == targets).float()+(logits.argmax(0) == targets).float())
    competitors = cosine.masked_fill(~negative, float('-inf'))
    margin = cosine.diagonal()-.5*(competitors.max(1).values+competitors.max(0).values)
    return dict(loss=per_anchor.mean(), per_anchor_loss=per_anchor, retrieval_accuracy=accuracy,
                cosine_margin=margin, negative_count=negative.sum(1))


@torch.no_grad()
def retrieval(model, x, polarity, records, device, amp, config):
    """Held-out within-stratum retrieval, averaged first within source groups."""
    metadata = PairSampler(records)
    if len(metadata.eligible_indices) != len(records):
        raise ValueError('Retrieval validation requires eligible negatives for every record')
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        model.eval()
        from .model import sample_mask
        generator = torch.Generator(device=device).manual_seed(config['seed']+2000)
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
        masks = [sample_mask(valid, config['mask_ratio'], generator=generator) for _ in range(2)]
        contexts = []
        for mask in masks:
            parts = []
            for start in range(0, len(x), config['batch_size']):
                end = min(start+config['batch_size'], len(x))
                with amp():
                    output = model(x[start:end].to(device), valid[start:end], polarity[start:end].to(device), mask[start:end])
                parts.append(output['context'].flatten(1).float())
            contexts.append(torch.cat(parts))
        metrics = contrastive_loss(*contexts, metadata.stratum_ids.to(device), metadata.source_ids.to(device), config['temperature'])
        sources = metadata.source_ids.to(device)
        def mean_source(values):
            return float(torch.stack([values[sources == s].mean() for s in torch.unique(sources)]).mean())
        return dict(within_stratum_retrieval_accuracy=mean_source(metrics['retrieval_accuracy']),
                    within_stratum_cosine_margin=mean_source(metrics['cosine_margin']),
                    within_stratum_contrastive_loss=mean_source(metrics['per_anchor_loss']),
                    retrieval_sources=int(len(torch.unique(sources))),
                    minimum_negative_candidates=int(metrics['negative_count'].min()))
