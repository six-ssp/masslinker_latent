"""Branch B fallback when there is no eligible frozen disease readout.

This is a descriptive, unlabelled retrieval decomposition of the 16-study
scaling replay only. Nothing here scores disease or changes candidate selection.
"""
import numpy as np
import torch

from .dual import columns
from .unlabelled import BATCH
from .v2_flow import _wrong
from .v2_metrics import _amp, _norm, _rr


def _tokens(model, pool):
    # Preallocate a single dense array. No head, augmentation or imputation.
    for start in range(0, pool.n, BATCH):
        ix = slice(start, start+BATCH)
        with _amp(pool.log.device):
            block = model(pool.log[ix], pool.sign[ix])
        if not start:
            if block.ndim != 3 or block.size(1) <= 256:
                raise ValueError('expected pathway and band tokens')
            out = torch.empty((pool.n, *block.shape[1:]), device=block.device,
                              dtype=torch.float32)
        out[ix] = block
    return out


def _intensity(pool):
    return columns(pool.log)[:, :, :2].flatten(1).float()


def _variance(x):
    return x.var(0, correction=0).double().sum()


def _train_pca(train, val, k, with_train=False):
    """Dual linear PCA, unwhitened. Only train enters the eigensystem."""
    if not 0 < k <= min(len(train)-1, train.size(1)):
        raise ValueError('infeasible PCA dimension')
    mu = train.mean(0)
    centered = train - mu
    gram = centered @ centered.T
    # Eigenvectors of X X^T yield the right singular basis X^T U / sqrt(L).
    eig, u = torch.linalg.eigh(gram.double())
    leading = eig[-k:].flip(0)
    if not torch.isfinite(leading).all() or leading[-1] <= 0:
        raise ValueError('degenerate training Gram')
    dual = u[:, -k:].flip(1) / leading.sqrt()
    cross = (val - mu) @ centered.T
    result = cross.double() @ dual, leading / gram.diag().double().sum()
    if with_train:
        return *result, u[:, -k:].flip(1) * leading.sqrt()
    return result


def _metrics(pool, vectors):
    """Repeat the fixed validation ranking and raw-cosine donor gap."""
    scores, gaps = [], []
    out = {'dim': int(vectors.shape[1])}
    for j, pairs in enumerate(pool.retrieval):
        left, right = pairs.T
        if (any(len(np.unique(i)) != len(pairs) for i in (left, right))
                or not np.array_equal(pool.person[left], pool.person[right])
                or len(np.unique(pool.study[pairs])) != 1):
            raise ValueError('invalid paired study')
        a, b = [vectors.index_select(0, torch.as_tensor(ix, device=vectors.device)).double()
                for ix in (left, right)]
        # Relative ranks are centered within each validation polarity, as in
        # Stage 1. This evaluation statistic is never used for PCA or scaling.
        rr = _rr(a, b)
        scores.append(rr)
        suffix = {94: '12058', 215: '2319'}.get(len(pairs), f'group{j}')
        out['mrr_full_' + suffix] = float(rr.mean())
        other = pool.person[left, None] != pool.person[right][None, :]
        if not other.any(1).all():
            raise ValueError('no independent negative')
        mask = torch.as_tensor(other, device=vectors.device)
        sim = _norm(a) @ _norm(b).T
        neg = ((sim + sim.T) * mask).sum(1) / (2 * mask.sum(1))
        gaps.append(sim.diag() - neg)
    out.update(mrr_full=float(torch.cat(scores).mean()), donor_gap=float(torch.cat(gaps).mean()))
    return out


def _pairs(pool, pairs):
    """The regression always uses real positive-to-negative specimen pairs."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError('paired spectra required')
    a, b = pairs.T
    if (not np.array_equal(pool.study[a], pool.study[b])
            or not np.array_equal(pool.person[a], pool.person[b])
            or not (pool.pol[a] == 1).all() or not (pool.pol[b] == 0).all()):
        raise ValueError('invalid training or validation pairs')
    return pairs


def _paired_center(x, indices, group):
    """Subset before centering. A training singleton supplies no information."""
    def index(ix):
        return torch.as_tensor(ix, device=x.device, dtype=torch.long)
    out = x.index_select(0, index(indices))
    groups = group[indices]
    for value in np.unique(groups):
        rows = index(np.flatnonzero(groups == value))
        out[rows] -= out.index_select(0, rows).mean(0)
    return out


def _energy(x):
    # Compute from squared row norms to avoid a second dense training array.
    e = x.norm(dim=1).double().square().mean()
    if not torch.isfinite(e) or e <= 0:
        raise ValueError('no paired training variance')
    return e


def _ridge_predict(inputs, target, train, val, fit_ix, query_ix):
    """Multi-output Ridge via the training pair Gram. No validation fit.

    The cross-kernel uses only query sources. The opposite-polarity validation
    targets never enter this function. A two-block input averages two kernels
    normalized on the training pairs, equivalent to equal-energy concatenation.
    """
    a, b = fit_ix.T
    gram = cross = None
    for fit, query in inputs:
        x = _paired_center(fit, a, train.group)
        q = _paired_center(query, query_ix, val.group)
        scale = _energy(x) * len(inputs)
        g = (x @ x.T).double() / scale
        c = (q @ x.T).double() / scale
        gram = g if gram is None else gram + g
        cross = c if cross is None else cross + c
        del x, q
    y = _paired_center(target, b, train.group)
    sy = _energy(y).sqrt()
    gram.diagonal().add_(1.)  # alpha = 1 for every readout and direction
    # Use the smaller RHS of 309 queries, avoiding a 2964 x 16384 FP64 solve.
    weights = torch.cholesky_solve(cross.T, torch.linalg.cholesky(gram))
    return weights.T @ (y.double() / sy), sy


def _direction_scores(pred, target, wrong):
    """Rank predicted sources against all targets of this study and polarity."""
    sim = _norm(pred) @ _norm(target).T
    null = target.square().sum()
    if not torch.isfinite(null) or null <= 0:
        raise ValueError('no paired validation variance')
    out = {}
    for suffix, ix in [('', slice(None)), ('_wrong', torch.as_tensor(wrong, device=sim.device))]:
        s = sim[ix]
        correct = s.diag()[:, None]
        rank = 1 + (s > correct).sum(1) + .5 * ((s == correct).sum(1).double() - 1)
        out['mrr' + suffix] = float(rank.reciprocal().mean())
        out['r2' + suffix] = float(1 - (pred[ix] - target).square().sum() / null)
    return out


def _ridge(inputs, raw_train, raw_val, train, val):
    """Physical cross-polarity prediction, with no disease readout."""
    fit = _pairs(train, train.cross)
    groups = [_pairs(val, pairs) for pairs in val.retrieval]
    query = np.concatenate(groups)
    keys = ('mrr', 'mrr_wrong', 'r2', 'r2_wrong')
    out = dict(alpha=1., train_pairs=len(fit), val_pairs=len(query))
    for j, name in enumerate(('pos_to_neg', 'neg_to_pos')):
        pred, sy = _ridge_predict(inputs, raw_train, train, val, fit[:, ::-1].copy() if j else fit,
                                  query[:, j])
        y = _paired_center(raw_val, query[:, 1-j], val.group).double() / sy
        by_study = {}
        start = 0
        for i, pairs in enumerate(groups):
            if any(len(np.unique(val.group[ix])) != 1 for ix in pairs.T):
                raise ValueError('mixed validation protocols')
            n = len(pairs)
            tag = {94: '12058', 215: '2319'}.get(n, f'group{i}')
            ix = slice(start, start+n)
            perm = _wrong(val.person[pairs[:, j]])
            by_study[tag] = dict(n=n, **_direction_scores(pred[ix], y[ix], perm))
            start += n
        out[name] = {key: sum(g[key] * g['n'] for g in by_study.values()) / len(query)
                     for key in keys}
        out[name]['by_study'] = by_study
    out['mean'] = {k: .5 * (out['pos_to_neg'][k] + out['neg_to_pos'][k]) for k in keys}
    return out


@torch.inference_mode()
def diagnose(model, train, val, ks=(256, 512)):
    """Fixed seven readouts with optionality restricted to synthetic test ranks.

    Direct retrieval uses training population variances. Cross-polarity Ridge
    uses paired group deviations and training-pair energies. The only regression
    target is the other ion mode's measured two-column intensity representation.
    """
    if train is val or train.log is val.log:
        raise ValueError('separate partitions required')
    model.eval()
    query = _tokens(model, val)
    full = query.flatten(1)
    rows = {name: _metrics(val, z.flatten(1)) for name, z in [
        ('full', query), ('pathways', query[:, :256]), ('bands', query[:, 256:])]}
    fitted = _tokens(model, train)
    fit = fitted.flatten(1)
    full_energy = _variance(fit)
    pca, fraction, pca_train = _train_pca(fit, full, max(ks), with_train=True)
    inputs = {'full': [(fit, full)],
              'pathways': [(fitted[:, :256].flatten(1), query[:, :256].flatten(1))],
              'bands': [(fitted[:, 256:].flatten(1), query[:, 256:].flatten(1))]}
    for k in ks:
        if k <= 0:
            raise ValueError('invalid PCA dimension')
        rows[f'pca{k}'] = dict(_metrics(val, pca[:, :k]),
                               train_explained=float(fraction[:k].sum()))
        inputs[f'pca{k}'] = [(pca_train[:, :k], pca[:, :k])]
    raw_train = _intensity(train)
    raw_energy = _variance(raw_train)
    energy = torch.stack((raw_energy, full_energy))
    if not torch.isfinite(energy).all() or not (energy > 0).all():
        raise ValueError('invalid train energy')
    raw = _intensity(val)
    rows['raw'] = _metrics(val, raw)
    joint = torch.cat((raw / (2 * raw_energy).sqrt(), full / (2 * full_energy).sqrt()), 1)
    rows['raw_full'] = _metrics(val, joint)
    del joint
    inputs['raw'] = [(raw_train, raw)]
    inputs['raw_full'] = inputs['raw'] + inputs['full']
    for name, data in inputs.items():
        rows[name]['ridge'] = _ridge(data, raw_train, raw, train, val)
    return dict(rows=rows, train_n=int(train.n), val_n=int(val.n),
                val_pairs=sum(map(len, val.retrieval)),
                train_energy=dict(raw=float(raw_energy), full=float(full_energy)),
                raw_weight=.5, scope='unlabelled_scaling_replay_only')
