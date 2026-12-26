"""Versioned full-corpus joins and a cached SciBERT auxiliary objective.

The existing metabolic trainer is not modified. Its original loss can be added
to weight * result['loss']; full signal batches and sampling remain unchanged.
Only a bounded eligible subbatch needs an additional metabolic forward pass.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn

from .scibert_auxiliary_v1 import SciBertLatentReader


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


class PairedDemographics:
    def __init__(self, corpus, data):
        root=Path(corpus);receipt=read(root/'results.json')
        if receipt['status']!='full_corpus_demographic_text_prepared_not_yet_jointly_trained':
            raise ValueError('Reviewed demographic corpus required')
        for n,h in receipt['output_sha256'].items():
            if sha(root/n)!=h:raise ValueError('Paired text changed')
        records=[json.loads(line) for line in (root/'paired_records.jsonl').open()]
        bank={r['sample_id']:r for r in records}
        if len(bank)!=len(records):raise ValueError('Repeated text sample identity')
        self.ids={};self.eligible={};consumed=set()
        for split,rows in data.rows.items():
            ids=[];allowed=[]
            for row in rows:
                other=bank[row['sample_id']]
                if (other['split']!=split or any(row[k]!=other[k] for k in ['study_id','source_group','source_sha256'])):
                    raise ValueError('Metabolic/text source or split differs')
                consumed.add(row['sample_id']);ids.append(other['text_id']);allowed.append(other['auxiliary_eligible'])
            self.ids[split]=torch.tensor(ids,dtype=torch.long)
            self.eligible[split]=torch.tensor(allowed,dtype=torch.bool)
            if (self.eligible[split] & (self.ids[split]<0)).any():raise ValueError('Eligible sample without text')
        if consumed!=set(bank):raise ValueError('Text and current full corpus scopes differ')
        self.pin=sha(root/'results.json')

    def select(self, split, indices, max_records=8, generator=None):
        if max_records<1:raise ValueError('Positive auxiliary subbatch cap required')
        ix=torch.as_tensor(indices,dtype=torch.long,device='cpu')
        chosen=ix[self.eligible[split][ix]]
        if len(chosen)>max_records:
            chosen=chosen[torch.randperm(len(chosen),generator=generator)[:max_records]]
        return chosen,self.ids[split][chosen]


class FrozenMLMProjection(nn.Module):
    """Retain only SciBERT's trained MLM head; cached encoder is not on the GPU."""
    def __init__(self, pretrained):
        super().__init__();self.config=pretrained.config;self.cls=pretrained.cls


class CachedSciBertAuxiliary(nn.Module):
    def __init__(self, cache, model_directory, latent_dim=256, heads=8):
        super().__init__()
        from transformers import BertForMaskedLM
        root=Path(cache);receipt=read(root/'results.json');plan=read(root/'plan.json')
        if receipt['status']!='frozen_masked_SciBERT_query_cache_complete':raise ValueError('Complete query cache required')
        for n,h in receipt['output_sha256'].items():
            if sha(root/n)!=h:raise ValueError('Masked query cache changed')
        download_path=Path(model_directory).parent/'model_download.json';download=read(download_path)
        if (download['model'],download['revision'])!=(plan['model'],plan['revision']):
            raise ValueError('Cached query and MLM model revisions differ')
        for n,item in download['files'].items():
            if sha(Path(model_directory)/n)!=item['sha256']:raise ValueError('Pretrained language weights changed')
        pretrained=BertForMaskedLM.from_pretrained(str(model_directory),local_files_only=True)
        self.reader=SciBertLatentReader(FrozenMLMProjection(pretrained),latent_dim,heads)
        with np.load(root/'tokens.npz',allow_pickle=False) as arrays:
            for name in ['labels','field_ids','query_id']:
                self.register_buffer(name,torch.from_numpy(arrays[name].copy()),persistent=False)
            masked=torch.from_numpy(arrays['masked_ids'].copy())
            # Tokenizer mask is verified at cache construction; non-target positions
            # must remain unlabelled and every example must have value targets.
            selected=self.labels!=-100
            if not selected.any(1).all() or not torch.equal(selected,self.field_ids>=0):
                raise ValueError('Invalid target/field mask')
            mask_values=masked[selected].unique()
            if len(mask_values)!=1:raise ValueError('Targets must all be replaced by the single mask token')
        hidden=np.load(root/'query_hidden.npy',allow_pickle=False)
        if not np.isfinite(hidden).all():raise ValueError('Nonfinite frozen text states')
        self.register_buffer('query_hidden',torch.from_numpy(hidden.copy()),persistent=False)
        self.field_names=receipt['field_names'];self.cache_pin=sha(root/'results.json')
        self.corpus_pin=plan['corpus_results_sha256'];self.model_revision=download['revision']

    def forward(self,latents,text_ids,use_signal=True):
        ix=torch.as_tensor(text_ids,dtype=torch.long,device=self.labels.device)
        if ix.ndim!=1 or len(ix)!=len(latents) or (ix<0).any() or (ix>=len(self.labels)).any():
            raise ValueError('Valid aligned eligible text IDs required')
        return self.reader(latents,self.labels[ix],hidden=self.query_hidden[self.query_id[ix]],use_signal=use_signal)


def auxiliary_loss(model,data,paired,auxiliary,indices,*,split='train',max_records=8,generator=None):
    if paired.pin!=auxiliary.corpus_pin:raise ValueError('Paired records and query cache differ')
    selected,text_ids=paired.select(split,indices,max_records,generator)
    if not len(selected):
        return dict(loss=next(model.parameters()).sum()*0,records=0,tokens=0)
    device=next(model.parameters()).device
    latent=model.encode_batch(data.batch(split,selected.numpy(),device))
    result=auxiliary(latent,text_ids)
    return dict(result,records=len(selected))
