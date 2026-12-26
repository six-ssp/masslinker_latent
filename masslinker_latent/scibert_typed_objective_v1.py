"""Pinned joins and source-distinct subbatches for the typed text candidate."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from .typed_demographics_v1 import FIELDS, QUERIES
from .scibert_typed_reader_v1 import TypedSciBertReader, typed_loss


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class PairedTyped:
    def __init__(self, corpus, data):
        root = Path(corpus); meta = read(root / 'results.json')
        if meta['status'] != 'typed_candidate_prepared_not_trained':
            raise ValueError('Reviewed typed candidate required')
        for name, digest in meta['output_sha256'].items():
            if sha(root / name) != digest:
                raise ValueError('Typed targets changed')
        records = [json.loads(line) for line in (root / 'targets.jsonl').open()]
        self.initialize(records, data, meta['scales'], sha(root / 'results.json'))

    def initialize(self, records, data, scales, pin):
        self.pin = pin; self.scales = scales; self.records = records
        bank = {r['sample_id']: (i, r) for i, r in enumerate(records)}
        if len(bank) != len(records):
            raise ValueError('Repeated typed sample identity')
        self.ids = {}; self.eligible = {}; self.contexts = {}; used = set()
        for split, rows in data.rows.items():
            ids, eligible, contexts = [], [], []
            for row in rows:
                index, other = bank[row['sample_id']]
                if other['split'] != split or any(row[k] != other[k] for k in ['study_id', 'source_group', 'source_sha256']):
                    raise ValueError('Metabolic/typed source or split differs')
                used.add(row['sample_id']); ids.append(index); eligible.append(bool(other['targets']))
                contexts.append((row['study_id'], row['polarity'], row['source_group']))
            self.ids[split] = torch.tensor(ids, dtype=torch.long)
            self.eligible[split] = torch.tensor(eligible, dtype=torch.bool)
            self.contexts[split] = contexts
        if used != set(bank):
            raise ValueError('Typed targets and signal scope differ')

    def select(self, split, indices, max_records=8, generator=None):
        if max_records < 2 or max_records % 2:
            raise ValueError('Even auxiliary subbatch size of at least two required')
        # Only use samples already drawn by the unchanged full signal sampler.
        pool = sorted({int(i) for i in indices if self.eligible[split][int(i)]})
        groups = defaultdict(lambda: defaultdict(list))
        for i in pool:
            study, polarity, source = self.contexts[split][i]
            groups[(study, polarity)][source].append(i)
        selected = []; used_sources = set()
        keys = sorted(groups)
        order = torch.randperm(len(keys), generator=generator).tolist()
        for j in order:
            values = groups[keys[j]]
            sources = [s for s in sorted(values) if (keys[j][0], s) not in used_sources]
            if len(sources) < 2:
                continue
            choose = torch.randperm(len(sources), generator=generator)[:2].tolist()
            for k in choose:
                candidates = values[sources[k]]
                selected.append(candidates[int(torch.randint(len(candidates), (), generator=generator))])
                used_sources.add((keys[j][0], sources[k]))
            if len(selected) >= max_records:
                break
        # Fill spare slots without repeating a source within its study.
        used = {(self.contexts[split][i][0], self.contexts[split][i][2]) for i in selected}
        for j in torch.randperm(len(pool), generator=generator).tolist():
            if len(selected) >= max_records:
                break
            i = pool[j]; study, _, source = self.contexts[split][i]
            if (study, source) not in used:
                selected.append(i); used.add((study, source))
        ix = torch.tensor(selected, dtype=torch.long)
        return ix, self.ids[split][ix]


class TypedAuxiliary(nn.Module):
    def __init__(self, cache, paired, latent_dim=256, heads=8, pair_weight=.5):
        super().__init__()
        root = Path(cache); meta = read(root / 'results.json')
        if meta['status'] != 'fixed_typed_scibert_queries_cached':
            raise ValueError('Complete fixed-query cache required')
        for name, digest in meta['output_sha256'].items():
            if sha(root / name) != digest:
                raise ValueError('Fixed queries changed')
        corpus_pins = [h for p, h in meta['source_pins'].items()
                       if Path(p).name == 'results.json']
        if corpus_pins != [paired.pin]:
            raise ValueError('Typed targets and query cache differ')
        plan = read(root / 'queries.json')
        if plan['queries'] != list(QUERIES) or plan['fields'] != list(FIELDS):
            raise ValueError('Fixed query specification differs')
        queries = torch.from_numpy(np.load(root / 'queries.npy', allow_pickle=False).copy())
        self.initialize(paired, queries, latent_dim, heads, pair_weight)
        self.cache_pin = sha(root / 'results.json'); self.model_revision = meta['revision']

    def initialize(self, paired, queries, latent_dim, heads, pair_weight):
        self.reader = TypedSciBertReader(queries, paired.scales, latent_dim, heads)
        values = torch.full((len(paired.records), len(FIELDS)), float('nan'))
        for i, row in enumerate(paired.records):
            for field, value in row['targets'].items():
                values[i, FIELDS.index(field)] = value
        self.register_buffer('targets', values, persistent=False)
        self.register_buffer('available', torch.isfinite(values), persistent=False)
        self.studies = [r['study_id'] for r in paired.records]
        self.sources = [r['source_group'] for r in paired.records]
        self.corpus_pin = paired.pin; self.pair_weight = pair_weight
        self.field_names = list(FIELDS)

    def forward(self, latents, text_ids, use_signal=True):
        ids = torch.as_tensor(text_ids, dtype=torch.long, device=self.targets.device)
        if ids.ndim != 1 or len(ids) != len(latents) or (ids < 0).any() or (ids >= len(self.targets)).any():
            raise ValueError('Aligned typed record IDs required')
        predictions = self.reader(latents, use_signal=use_signal).float()
        index = ids.tolist(); target = self.targets[ids]; available = self.available[ids]
        result = typed_loss(predictions, target, available,
                            [self.studies[i] for i in index], [self.sources[i] for i in index],
                            self.reader.centers, self.reader.widths, self.pair_weight)
        categorical = available[:, 1:3]
        correct = (((predictions[:, 1:3] >= 0) == target[:, 1:3]) & categorical).sum()
        return dict(result, predictions=predictions, tokens=available.sum(), correct=correct,
                    categorical_targets=categorical.sum(),
                    pairs=sum(v['pairs'] for v in result['fields'].values()))
