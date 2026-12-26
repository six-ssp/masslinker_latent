"""Separate spectral join identity from deposited-sample text grouping.

The original acquisition/source IDs still bind data to spectra. Only auxiliary
calibration, selection, pair losses and validation use the verified sample key.
Deposited sample identity is not a claim of independent patient identity.
"""
from collections import defaultdict
from pathlib import Path
import json
import torch

from .typed_demographics_v1 import prepare_targets
from .scibert_typed_objective_v1 import PairedTyped, TypedAuxiliary, sha, read
from .scibert_typed_validation_v1 import evaluate_text, summarize


def prepare_sample_grouped_targets(records, mapping):
    if len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Repeated acquisition identity')
    eligible = {r['sample_id'] for r in records if r['auxiliary_eligible']}
    if set(mapping) != eligible:
        raise ValueError('Exact eligible-sample mapping required; no silent fallback')
    remapped=[]
    for r in records:
        item=mapping.get(r['sample_id'])
        if item is not None:
            if any(item[k]!=r[k] for k in ['sample_id','study_id','split']):
                raise ValueError('Sample grouping identity/split mismatch')
            if not item.get('auxiliary_group') or item.get('auxiliary_group_basis') not in {'deposited_sample_name','official_factor_record'}:
                raise ValueError('Explicit verified deposited sample key required')
        key=item['auxiliary_group'] if item else 'ineligible:'+r['sample_id']
        remapped.append(dict(r,source_group=key))
    prepared=prepare_targets(remapped)
    for original,row in zip(records,prepared['rows']):
        assert original['sample_id']==row['sample_id']
        item=mapping.get(row['sample_id'])
        row.update(source_group=original['source_group'],
                   auxiliary_group=item['auxiliary_group'] if item else None,
                   auxiliary_group_basis=item['auxiliary_group_basis'] if item else None)
    prepared.update(source_key=['study_id','auxiliary_group'],spectral_join_key_unchanged=True,
                    patient_identity_verified=False,format='sample_grouped_typed_targets_v2')
    return prepared


class PairedSampleGrouped(PairedTyped):
    def __init__(self,corpus,data):
        root=Path(corpus);meta=read(root/'results.json')
        if meta.get('status')!='sample_grouped_typed_candidate_prepared_v2':
            raise ValueError('Versioned sample-grouped corpus required')
        for name,digest in meta['output_sha256'].items():
            if sha(root/name)!=digest:raise ValueError('Sample-grouped targets changed')
        records=[json.loads(line) for line in (root/'targets.jsonl').open()]
        self.initialize(records,data,meta['scales'],sha(root/'results.json'))

    def initialize(self,records,data,scales,pin):
        # Keep the original exact spectral identity checks in the parent.
        super().initialize(records,data,scales,pin)
        splits=defaultdict(set);values=defaultdict(set)
        for row in records:
            key=row.get('auxiliary_group')
            if row['targets'] and not key:raise ValueError('Eligible target has no deposited sample group')
            if key:
                splits[(row['study_id'],key)].add(row['split'])
                for field,value in row['targets'].items():values[(row['study_id'],key,field)].add(value)
        if any(len(v)>1 for v in splits.values()):raise ValueError('Deposited sample crosses train/validation')
        if any(len(v)>1 for v in values.values()):raise ValueError('Conflicting sample targets not quarantined')
        for split,indices in self.ids.items():
            self.contexts[split]=[(data.rows[split][i]['study_id'],data.rows[split][i]['polarity'],
                                   records[j].get('auxiliary_group')) for i,j in enumerate(indices.tolist())]


class SampleGroupedAuxiliary(TypedAuxiliary):
    def initialize(self,paired,queries,latent_dim,heads,pair_weight):
        if not isinstance(paired,PairedSampleGrouped):
            raise TypeError('Sample-grouped pairing required')
        super().initialize(paired,queries,latent_dim,heads,pair_weight)
        self.sources=[r.get('auxiliary_group') for r in paired.records]


def validation_plan(data,paired,auxiliary,seed=10000):
    if not isinstance(paired,PairedSampleGrouped):raise TypeError('Sample-grouped pairing required')
    groups=defaultdict(lambda:defaultdict(list))
    eligible=paired.eligible['val'].nonzero().flatten().tolist()
    for i in eligible:
        study,pole,sample=paired.contexts['val'][i]
        if not sample:raise ValueError('Validation sample grouping missing')
        key=(study,pole,int(data.legacy.domains['val'][i]));groups[key][sample].append(i)
    rng=torch.Generator().manual_seed(seed);targets=[];donors=[];excluded=0
    for key in sorted(groups):
        samples=groups[key]
        if len(samples)<2:
            excluded+=sum(map(len,samples.values()));continue
        selected=[ids[int(torch.randint(len(ids),(),generator=rng))] for _,ids in sorted(samples.items())]
        order=torch.randperm(len(selected),generator=rng).tolist();selected=[selected[i] for i in order]
        targets.extend(selected);donors.extend(selected[1:]+selected[:1])
    return dict(indices=targets,donors=donors,eligible_acquisitions=len(eligible),
                comparable_source_context_records=len(targets),unshufflable_acquisitions=excluded,seed=seed,
                grouping='verified_deposited_sample_v2',
                scope='One acquisition per deposited sample/context; donors differ in sample within study/polarity/domain; final metrics average each sample. Patient identity unverified.')
