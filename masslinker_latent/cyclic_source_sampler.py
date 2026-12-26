"""Coverage candidate: unchanged study/polarity weighting, cyclic source queues.

Not enabled in an existing trainer. Checkpointing must save this sampler state
as well as the caller's torch Generator state before a future training run.
"""
import copy
import hashlib
import json
import torch
from .curve_pathway_difference import StudySourceSampler


class CyclicSourceSampler(StudySourceSampler):
    """Shuffle source groups and their acquisitions without replacement.

    Study and available polarity are still selected uniformly. Within a stratum,
    each source appears once per shuffled cycle; each source's acquisitions do
    likewise. At a cycle boundary, defer any source already in the microbatch.
    This retains distinct-source comparisons and source-balanced long-run
    weighting. It changes temporal correlations, so it is a separate protocol.
    """
    def __init__(self, rows, batch_size):
        super().__init__(rows, batch_size)
        signature = [(r['sample_id'], r['study_id'], r['polarity'], r['source_group']) for r in rows]
        self.signature = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.source_pending = {key: [] for key in self.groups}
        self.acquisition_pending = {key: [[] for _ in groups] for key, groups in self.groups.items()}

    def draw_within(self, key, generator):
        groups = self.groups[key]; pending = self.source_pending[key]
        selected = []; deferred = []
        while len(selected) < min(self.batch_size, len(groups)):
            if not pending:
                assert not deferred, 'A full cycle must not be reset with deferred entries'
                pending.extend(torch.randperm(len(groups), generator=generator).tolist())
            source = pending.pop()
            if source in selected: deferred.append(source)
            else: selected.append(source)
        pending.extend(reversed(deferred))
        indices = []
        for source in selected:
            queue = self.acquisition_pending[key][source]
            if not queue: queue.extend(torch.randperm(len(groups[source]), generator=generator).tolist())
            indices.append(int(groups[source][queue.pop()]))
        ids = torch.tensor(indices, dtype=torch.long)
        shift = int(torch.randint(1, len(ids), (), generator=generator))
        return ids, torch.arange(len(ids)).roll(shift), key

    def draw(self, generator):
        study = self.studies[int(torch.randint(len(self.studies), (), generator=generator))]
        poles = self.polarities[study]
        polarity = poles[int(torch.randint(len(poles), (), generator=generator))]
        return self.draw_within((study, polarity), generator)

    def state_dict(self):
        return copy.deepcopy(dict(format='cyclic_source_sampler_v1', signature=self.signature, batch_size=self.batch_size,
            source_pending=self.source_pending, acquisition_pending=self.acquisition_pending))

    def load_state_dict(self, state):
        if state.get('format') != 'cyclic_source_sampler_v1' or state.get('signature') != self.signature or state.get('batch_size') != self.batch_size:
            raise ValueError('Identical ordered training rows and batch size required')
        sources = state['source_pending']; acquisitions = state['acquisition_pending']
        if set(sources) != set(self.groups) or set(acquisitions) != set(self.groups):
            raise ValueError('Sampler strata changed')
        def check(queue, size):
            if not isinstance(queue, list) or any(type(i) is not int or not 0 <= i < size for i in queue) or len(queue) != len(set(queue)):
                raise ValueError('Invalid remaining permutation')
        for key, groups in self.groups.items():
            check(sources[key], len(groups))
            if len(acquisitions[key]) != len(groups): raise ValueError('Source layout changed')
            for queue, group in zip(acquisitions[key], groups): check(queue, len(group))
        self.source_pending = copy.deepcopy(sources)
        self.acquisition_pending = copy.deepcopy(acquisitions)
