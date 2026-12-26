"""Train-only targets and auxiliary heads for within-group sample variation.

The canonical encoder never receives identities, group indices or targets.
The auxiliary heads live outside its state dict and are absent from inference.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .array_io import load_array
from .schema import fingerprint


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


class SampleTeacherTargets:
    def __init__(self, path, root, info, normalizer, allow_subset=False):
        if not isinstance(allow_subset,bool):
            raise ValueError('allow_subset must be an explicit boolean')
        self.path=Path(path)
        meta=json.loads((self.path/'teacher.json').read_text())
        expected_id=meta['teacher_id']
        if fingerprint({k:v for k,v in meta.items() if k!='teacher_id'})!=expected_id:
            raise ValueError('Teacher metadata fingerprint differs')
        if meta['format_version']!=1 or meta['schema_id']!=info['schema']['schema_id']:
            raise ValueError('Teacher format or schema differs')
        if meta.get('labels_used') is not False or not meta.get('source_disjoint_splits'):
            raise ValueError('Teacher requires label-free, source-disjoint fitting')
        if meta['dataset_id']!=info['dataset_id'] and not allow_subset:
            raise ValueError('Teacher subset transfer requires explicit allow_subset')
        for name,value in meta['files'].items():
            if Path(name).name!=name or file_sha(self.path/name)!=value:
                raise ValueError(f'Teacher file checksum differs: {name}')
        norm=torch.load(self.path/'normalizer.pt',map_location='cpu',weights_only=False)
        for key in ('mean','std','count'):
            if not np.array_equal(normalizer[key],norm[key]):
                raise ValueError('Teacher and encoder normalizers differ')
        self.records={r['sample_id']:r for r in meta['records']}
        if len(self.records)!=len(meta['records']):
            raise ValueError('Repeated teacher sample identity')
        splits={}
        for r in meta['records']:
            if r['split'] not in ('train','val'):
                raise ValueError('Teacher pack must not contain test targets')
            if splits.setdefault((r['study_id'],r['subject_id']),r['split'])!=r['split']:
                raise ValueError('Teacher source crosses splits')
        for r in info['records']:
            if r['split'] not in ('train','val'):
                continue
            expected=self.records.get(r['sample_id'])
            if expected is None or any(r[k]!=expected[k] for k in ('study_id','subject_id','polarity','split')):
                raise ValueError('Student record identity/split differs from teacher')
            if (Path(root)/r['cache']).resolve() != Path(expected['cache']).resolve():
                raise ValueError('Student cache differs from teacher input')
        self.ids={r['sample_id']:i for i,r in enumerate(meta['records'])}
        self.targets=load_array(self.path/'targets.npy')
        self.active=load_array(self.path/'active.npy')
        self.group_index=load_array(self.path/'group_index.npy')
        self.dimension=int(meta['dimension'])
        self.n_groups=len(meta['groups'])
        n=len(meta['records'])
        if (self.targets.shape!=(n,self.dimension) or self.active.shape!=self.targets.shape
                or self.active.dtype!=np.bool_ or self.group_index.shape!=(n,)
                or self.group_index.dtype!=np.int64 or not np.isfinite(self.targets).all()
                or (self.group_index<0).any() or (self.group_index>=self.n_groups).any()):
            raise ValueError('Invalid teacher arrays')
        self.teacher_id=expected_id
        for i,r in enumerate(meta['records']):
            group=meta['groups'][int(self.group_index[i])]
            if (group['study_id'],group['polarity'])!=(r['study_id'],r['polarity']):
                raise ValueError('Teacher group mapping differs from record metadata')
        for group in meta['groups']:
            for i in group.get('reference_indices',[]):
                r=meta['records'][i]
                if r['split']!='train' or (r['study_id'],r['polarity'])!=(group['study_id'],group['polarity']):
                    raise ValueError('Teacher PCA reference is not from its training group')

    def batch(self, sample_ids, device):
        try:
            indices=np.array([self.ids[s] for s in sample_ids],np.int64)
        except KeyError as e:
            raise ValueError('Sample absent from teacher pack') from e
        return (torch.as_tensor(np.array(self.targets[indices]),device=device),
                torch.as_tensor(np.array(self.active[indices]),device=device),
                torch.as_tensor(np.array(self.group_index[indices]),device=device))


class GroupedTeacherHead(nn.Module):
    def __init__(self, groups, input_dim, output_dim):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(groups,output_dim,input_dim))
        self.bias=nn.Parameter(torch.zeros(groups,output_dim))
        nn.init.normal_(self.weight,std=.02)

    def forward(self, pooled, groups):
        # Elementwise multiply/reduce is the same grouped linear map, without
        # PyTorch's optional Triton bmm-outer-product backward dependency.
        return (self.weight[groups]*pooled[:,None,:]).sum(-1)+self.bias[groups]


def teacher_loss(head, pooled, targets, sample_ids):
    target,active,groups=targets.batch(sample_ids,pooled.device)
    with torch.autocast(device_type=pooled.device.type,enabled=False):
        prediction=head(pooled.float(),groups)
        count=active.sum(-1)
        usable=count>0
        squared=(prediction-target.float()).square().masked_fill(~active,0)
        baseline=target.float().square().masked_fill(~active,0)
        if usable.any():
            loss=(squared.sum(-1)/count.clamp_min(1))[usable].mean()
            mean_baseline=(baseline.sum(-1)/count.clamp_min(1))[usable].mean()
        else:
            loss=prediction.sum()*0
            mean_baseline=loss.detach()
    return loss,dict(samples=int(usable.sum()),mean_baseline=mean_baseline.detach())
