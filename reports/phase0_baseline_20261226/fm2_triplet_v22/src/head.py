"""Source-only supervised triplet readout. No target labels or model selection."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit

from masslinker_latent.fm.evaluation import _labels, _weights

SEED = 261227
DIM, WIDTH, STEPS = 256, 64, 32


def pca(gram, train, query):
    """Unweighted fit-row SVD via the centered Gram, no query-dependent fit."""
    t, q = np.asarray(train), np.asarray(query)
    if (t.ndim != 1 or q.ndim != 1 or len(t) < 2 or not len(q)
            or t.dtype.kind not in 'iu' or q.dtype.kind not in 'iu'
            or min(t.min(), q.min()) < 0 or max(t.max(), q.max()) >= len(gram)
            or len(np.unique(np.r_[t, q])) != len(t)+len(q)
            or gram.shape != (len(gram), len(gram))):
        raise ValueError('non-disjoint fold')
    g = np.asarray(gram[np.ix_(t, t)], np.float64)
    mu = g.mean(0)
    g = g - mu[None] - mu[:, None] + mu.mean()
    eig, u = eigh((g + g.T)*.5, driver='evd', overwrite_a=True)
    keep = np.flatnonzero(eig > max(eig[-1], 1.e-12)*1.e-10)[-DIM:][::-1]
    if not len(keep):
        raise ValueError('no training variance')
    v, sd = u[:, keep], np.sqrt(eig[keep])
    # Orient consistently so a fixed-seed projection does not depend on SVD signs.
    v *= np.sign(v[np.argmax(np.abs(v), axis=0), np.arange(len(keep))])
    cross = np.asarray(gram[np.ix_(q, t)], np.float64)
    centered = cross - cross.mean(1)[:, None] - mu + mu.mean()
    return v*sd, centered @ (v/sd)


def triplets(y, site, weights, rng):
    """Prefer cross-study positives. Renal directions have a single source."""
    groups, group = np.unique(site, return_inverse=True)
    group = group.reshape(-1)
    if len(groups) == 1:
        # With no auxiliary site, both members must be distinct source rows.
        cells = [np.flatnonzero(y == c) for c in (0, 1)]
        if min(map(len, cells)) < 1 or max(map(len, cells)) < 2:
            raise ValueError('insufficient single-source subjects')
        allowed = np.isin(y, [c for c, ix in enumerate(cells) if len(ix) > 1])
        w = weights * allowed
        anchors = rng.choice(len(y), size=(STEPS, 192), p=w/w.sum())
        pos, neg = np.empty_like(anchors), np.empty_like(anchors)
        for c, ix in enumerate(cells):
            loc = y[anchors] == c
            if loc.any():
                start = np.searchsorted(ix, anchors[loc])
                pos[loc] = ix[(start + rng.integers(1, len(ix), size=len(start))) % len(ix)]
                neg[loc] = rng.choice(cells[1-c], size=len(start))
        return anchors, pos, neg
    anchors = rng.choice(len(y), size=(STEPS, 192), p=weights)
    pos, neg = np.empty_like(anchors), np.empty_like(anchors)
    for a in range(len(groups)):
        for b in [0, 1]:
            loc = (group[anchors] == a) & (y[anchors] == b)
            same = np.flatnonzero((group != a) & (y == b))
            other = np.flatnonzero((group == a) & (y != b))
            if not len(other) or not len(same):
                raise ValueError('incomplete hospital strata')
            pos[loc] = rng.choice(same, size=loc.sum(), p=weights[same]/weights[same].sum())
            neg[loc] = rng.choice(other, size=loc.sum())
    return anchors, pos, neg


def unit(x):
    return x/np.maximum(1.e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def derivative(w, x, a, p, n):
    z = x @ w
    size = np.maximum(1.e-10, np.linalg.norm(z, axis=1, keepdims=True))
    e = z/size
    i, j, k = e[a], e[p], e[n]
    delta = .25 + 2*(i*(k-j)).sum(1)
    factor = 2*expit(6*delta[:, None])/len(a)
    grad = np.zeros_like(z)
    np.add.at(grad, a, factor*(k-j))
    np.add.at(grad, p, -factor*i)
    np.add.at(grad, n, factor*i)
    dw = x.T @ ((grad - e*(grad*e).sum(1, keepdims=True))/size)
    return np.logaddexp(0, 6*delta).mean()/6, dw


def score(grams, train, query, y, studies, main, refs=None):
    """Source-only standardized cosine scores with the same M1 reference layout."""
    if len(grams) != 1:
        raise ValueError('one block')
    y = _labels(y, len(train))
    site = np.asarray(studies)
    weights = _weights(site, y, main)
    fit, held = pca(grams[0], train, query)
    rng = np.random.default_rng(SEED)
    w = rng.standard_normal((fit.shape[1], WIDTH))/np.sqrt(fit.shape[1])
    m, v = np.zeros_like(w), np.zeros_like(w)
    batches = triplets(y, site, weights, rng)
    x = unit(fit)
    # Fixed Adam steps, no validation-selected early stopping.
    for step, index in enumerate(zip(*batches), 1):
        _, g = derivative(w, x, *index)
        m = .9*m+.1*g
        v = .999*v+.001*g*g
        w -= .003 * (m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
    e = unit(x @ w)
    proto = unit(np.stack([(weights[y == c] @ e[y == c]) for c in (0, 1)]))
    axis = proto[1] - proto[0]
    fit_score = e @ axis
    mean = weights @ fit_score
    sd = max(1.e-6, np.sqrt(weights @ (fit_score-mean)**2))
    z = held @ w
    result = {0: (unit(z) @ axis-mean)/sd}
    if refs is not None:
        r = np.asarray(refs)
        if (r.ndim != 3 or r.shape[1:] != (len(query), 10) or r.dtype.kind not in 'iu'
                or r.min() < 0 or r.max() >= len(query)
                or np.any(r == np.arange(len(query))[None, :, None])
                or (np.diff(np.sort(r, axis=-1), axis=-1) == 0).any()):
            raise ValueError('reference roster')
        for budget in (5, 10):
            # The PCA projection and head are linear before the cosine.
            # This is exactly subtracting the unlabelled panel mean in input space.
            centered = z[None] - z[r[..., :budget]].mean(2)
            result[budget] = (unit(centered) @ axis-mean)/sd
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('nonfinite prediction')
    return result
