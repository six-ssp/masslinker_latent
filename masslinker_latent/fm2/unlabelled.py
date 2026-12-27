"""Sampling, grouping and within-site controls. Only technical keys enter this module."""
from collections import defaultdict
import json
import numpy as np
import torch
from torch.nn import functional as F

from .dual import columns
from .pack import verify

RECEIPT = '392d607b86be7b527d298e0cdd2e37d257ccb3ef7e8d2a1afc839636a7e1fd4a'
SEED = 261227
BATCH = 96
EPOCHS = 30


def identities(values):
    lookup = {}
    return np.array([lookup.setdefault(v, len(lookup)) for v in values], dtype=np.int64)


def group_indices(values):
    d = defaultdict(list)
    for i, v in enumerate(values):
        d[v].append(i)
    return [np.array(v) for v in d.values()]


def dataset(root):
    if verify(root, RECEIPT) != (6509, 1666):
        raise ValueError('corpus version')
    loaded = []
    for split, expected in [('train', (2964, 700)), ('val', (309, 0))]:
        records = [json.loads(v) for v in (root/(split+'.jsonl')).read_text().splitlines()]
        with np.load(root/(split+'.npz'), allow_pickle=False) as f:
            data = Pool(f['area'], records)
        if (len(data.cross), len(data.assay)) != expected:
            raise ValueError('pair registry')
        loaded.append(data)
    return loaded


class Pool:
    def __init__(self, area, records):
        self.n = len(records)
        self.pol = np.array([int(x['polarity'] == 'positive') for x in records], dtype=np.int64)
        self.study = identities(r['study'] for r in records)
        self.person = identities((r['study'], r.get('subject_key') or r['specimen_key']) for r in records)
        self.group = identities((r['study'], r['polarity'], r['omics']) for r in records)
        self.cross, self.assay = [], []
        self.retrieval = []
        buckets = defaultdict(lambda: defaultdict(list))
        across = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(records):
            s, k, a = r['study'], r['specimen_key'], r['omics']
            buckets[s, a][k].append(i)
            across[s, k][a].append(i)
        for by_key in buckets.values():
            pairs = [(i, j) for v in by_key.values() for i in v if self.pol[i]
                     for j in v if not self.pol[j]]
            self.cross.extend(pairs)
            if pairs:
                self.retrieval.append(np.array(pairs, dtype=np.int64))
        # One cross-assay pair per specimen. Prefer equal positive ionization.
        for by_assay in across.values():
            if len(by_assay) > 1:
                choices = [(i, j) for i in by_assay['metabolomics'] for j in by_assay['lipidomics']
                           if self.pol[i] == self.pol[j]]
                self.assay.append(max(choices, key=lambda v: int(self.pol[v[0]])))
        self.log = torch.from_numpy(np.log1p(area).astype(np.float32))
        self.groups = group_indices(self.group)
        rng = np.random.default_rng(SEED)
        self.mismatch = np.arange(self.n)
        for ix in self.groups:
            if len(ix) > 1:
                for _ in range(1024):
                    p = rng.permutation(ix)
                    if (self.person[p] != self.person[np.roll(p, 1)]).all():
                        self.mismatch[p] = np.roll(p, 1)
                        break
                else:
                    raise ValueError('cannot form mismatched controls')

    def prepare(self, device):
        self.log = self.log.to(device)
        self.sign, self.strata, self.donor = (torch.as_tensor(x, device=device) for x in
                                              (self.pol, self.group, self.person))
        self.swap = torch.as_tensor(self.mismatch, device=device)
        self.dev = torch.empty((*self.log.shape, 2), device=device)
        for ix in self.groups:
            i = torch.as_tensor(ix, device=device)
            x = columns(self.log[i])
            mean = x[:, :, :2].sum(0)/x[:, :, 2:].sum(0).clamp_min(1)
            self.dev[i] = (x[:, :, :2]-mean)*x[:, :, 2:]


def schedules(pool, epochs=EPOCHS, batch=BATCH):
    """Cyclic queues, shuffled once, consumed at per-study sqrt(n) rates.

    Both ends of a real pair form one sampling unit. Otherwise two individual
    injections share a unit but never contribute to the real-pair loss.
    """
    rng = np.random.default_rng(SEED+3)
    groups = group_indices(pool.study)
    paired = {i for pair in pool.cross+pool.assay for i in pair}
    sizes = np.sqrt([len(ix) for ix in groups])
    target = np.rint(sizes/sizes.sum()*pool.n/2).astype(int)
    queues = []
    for ix, budget in zip(groups, target):
        s = pool.study[ix[0]]
        pieces = [[(i, j, t) for i, j in seq if pool.study[i] == s]
                  for t, seq in enumerate((pool.cross, pool.assay), 1)]
        single = [int(i) for i in rng.permutation(ix) if i not in paired]
        if len(single) % 2:
            single.append(int(ix[0]))
        pieces.append([(i, j, 0) for i, j in zip(single[::2], single[1::2])])
        pieces = [x for x in pieces if x]
        total = sum(map(len, pieces))
        for part in pieces:
            rng.shuffle(part)
            quota = max(1, round(budget*len(part)/total))
            queues.append((np.array(part, dtype=np.int64), quota))
    plan = []
    for ep in range(epochs):
        blocks = []
        for part, quota in queues:
            rows = part[(ep*quota+np.arange(quota)) % len(part)]
            for start in range(0, len(rows), batch//4):
                blocks.append(rows[start:start+batch//4])
        rng.shuffle(blocks)
        rows = np.concatenate(blocks)
        # Complete the last minibatch with another slice of the same balanced schedule.
        rows = np.concatenate((rows, rows[:(-len(rows)) % (batch//2)]))
        plan.append(rows.reshape(-1, batch//2, 3))
    return np.stack(plan)


def centered(x, group):
    weights = (group[:, None] == group).float()
    return F.normalize(x - (weights/weights.sum(1, keepdim=True)) @ x, dim=1)


def nce(u, v, group, donor, valid=None, temperature=.10):
    """Bidirectional, no out-of-group negatives; no same-subject false negatives."""
    x, y = centered(u, group), centered(v, group)
    allowed = (group[:, None] == group) & (donor[:, None] != donor)
    eye = torch.eye(len(u), device=u.device, dtype=torch.bool)
    active = allowed.any(1)
    if valid is not None:
        active = active & valid
    score = ((x @ y.T)/temperature).masked_fill(~(allowed | eye), -1.e4)
    term = (score.logsumexp(0)+score.logsumexp(1))*.5 - score.diagonal()
    return (term*active).sum()/active.sum().clamp_min(1), active.sum()


def ranks(pairs, values):
    a, b = (values[ix].astype(np.float64) for ix in pairs.T)
    def norm(x):
        x -= x.mean(0)
        return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)
    s = norm(a) @ norm(b).T
    def rr(z):
        correct = np.diag(z)[:, None]
        return 1./(1+(z > correct).sum(1)+.5*((z == correct).sum(1)-1))
    return (rr(s)+rr(s.T))/2


def physical_rr(pool, x):
    parts = []
    for pairs in pool.retrieval:
        if any(len(np.unique(col)) != len(pairs) for col in pairs.T):
            raise ValueError('ambiguous validation pairs')
        parts.append(ranks(pairs, x))
    return np.concatenate(parts)
