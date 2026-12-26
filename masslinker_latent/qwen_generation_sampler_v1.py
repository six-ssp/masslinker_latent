"""Checkpointable source-group sampler for supervised generation."""
import hashlib

class GroupedTextSampler:
    """Cycle through source groups and their acquisitions, with task balancing."""
    def __init__(self,records,clinical_probability=.25):
        import json,collections
        self.records=records;self.probability=clinical_probability
        grouped=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in records:
            if r['split']=='train':grouped[r['target_kind']][r['source_group']].append(r['index'])
        if set(grouped)!={'clinical','demographic'}:raise ValueError('Both generation target kinds required')
        self.groups={kind:[ids for _,ids in sorted(values.items())] for kind,values in grouped.items()}
        self.pending={kind:[] for kind in self.groups};self.acquisitions={kind:[[] for _ in groups] for kind,groups in self.groups.items()}
        self.signature=hashlib.sha256(json.dumps([(r['index'],r['source_group'],r['split'],r['target_kind']) for r in records]).encode()).hexdigest()
    def draw(self,n,generator):
        import torch
        result=[]
        for _ in range(n):
            kind='clinical' if float(torch.rand((),generator=generator))<self.probability else 'demographic'
            if not self.pending[kind]:self.pending[kind]=torch.randperm(len(self.groups[kind]),generator=generator).tolist()
            group=self.pending[kind].pop();ids=self.groups[kind][group];pending=self.acquisitions[kind][group]
            if not pending:pending.extend(torch.randperm(len(ids),generator=generator).tolist())
            result.append(ids[pending.pop()])
        return result
    def state_dict(self):
        import copy
        return copy.deepcopy(dict(signature=self.signature,probability=self.probability,pending=self.pending,acquisitions=self.acquisitions))
    def load_state_dict(self,state):
        import copy
        if state['signature']!=self.signature or state['probability']!=self.probability:raise ValueError('Sampler inputs changed')
        for kind,groups in self.groups.items():
            q=state['pending'][kind]
            assert len(q)==len(set(q)) and all(type(i)is int and 0<=i<len(groups) for i in q)
            assert len(state['acquisitions'][kind])==len(groups)
            for ids,q in zip(groups,state['acquisitions'][kind]):assert len(q)==len(set(q)) and all(type(i)is int and 0<=i<len(ids) for i in q)
        self.pending=copy.deepcopy(state['pending']);self.acquisitions=copy.deepcopy(state['acquisitions'])


def paired_control_map(records,strata,indices):
    """Source-balanced within-stratum derangement; every chosen latent used once."""
    from collections import defaultdict
    buckets=defaultdict(dict)
    for i in sorted(indices):
        row=records[i]
        if row['split']!='val':raise ValueError('Generation controls require validation rows')
        buckets[tuple(strata[str(i)])].setdefault(row['source_group'],i)
    partners={}
    for groups in buckets.values():
        # One acquisition per source in this stratum, fixed order independent of targets.
        ids=[i for _,i in sorted(groups.items(),key=lambda pair:hashlib.sha256(pair[0].encode()).hexdigest())]
        if len(ids)<2:continue
        for a,b in zip(ids,ids[1:]+ids[:1]):partners[a]=b
    assert set(partners)==set(partners.values())
    return partners
