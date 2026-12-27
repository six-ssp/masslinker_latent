"""Pure frozen-rule arithmetic and shape-preserving prediction controls."""
import numpy as np
from masslinker_latent.fm.evaluation import lung_release as lr
from masslinker_latent.fm.evaluation.spectrum_controls import swap_values


def references(keys, *, n_followup=None):
    """Release order is lexicographic by unique SHA even for unsorted input."""
    order = np.argsort(keys)
    n = len(keys)
    assert n == len(set(keys)) and n >= 6
    rng = np.random.default_rng([962261, 0, 0])
    width = 10 if n >= 11 else 5
    if n_followup is not None:
        assert n_followup > 0
        # Same 20 baseline permutations, before leave-one-out: technical
        # follow-ups have no established subject correspondence to these rows.
        lists = np.stack([order[rng.permutation(n)][:width] for _ in range(20)])
        out = np.repeat(lists[:, None, :], n_followup, axis=1)
        assert np.all(np.diff(np.sort(out, axis=-1), axis=-1) > 0)
        return out
    out = np.empty((20, n, width), int)
    for rnd in out:
        p = order[rng.permutation(n)]
        for i in range(n):
            rnd[i] = p[p != i][:out.shape[2]]
    assert not np.any(out == np.arange(n)[None, :, None])
    assert np.all(np.diff(np.sort(out, axis=-1), axis=-1) > 0)
    return out


def swap_front(rows, seed):
    """Move complete fitted W/C/B within-window, hold raw scan support fixed."""
    x = np.stack([r["x"] for r in rows])
    fit = np.stack([r["high"] for r in rows])
    assert fit.any(1).all()
    i, w = np.nonzero(fit)
    rng = np.random.default_rng([12071, seed, 92213])
    order = np.lexsort((rng.random(len(w)), w))
    boundaries = np.r_[0, np.flatnonzero(np.diff(w[order])) + 1, len(w)]
    donor = np.empty_like(order)
    donor[order] = np.roll(order, -1)
    donor[order[boundaries[1:]-1]] = order[boundaries[:-1]]
    np.testing.assert_array_equal(w, w[donor])
    movable = np.bincount(w)[w] > 1
    np.testing.assert_array_equal(i != i[donor], movable)
    new_x = x.copy()
    new_x[i, w] = x[i[donor], w]
    assert np.array_equal((new_x[:, :, :20] != 0).any(2), (x[:, :, :20] != 0).any(2))
    area = np.stack([r["area"] for r in rows])
    new_area, _ = swap_values(area, np.zeros_like(area), np.zeros(len(rows), int),
                              seed=12270700 + seed)
    mask = area > 0
    np.testing.assert_array_equal(new_area > 0, mask)
    assert np.array_equal(np.sort(area, axis=0), np.sort(new_area, axis=0))
    audit = dict(window_hits=len(w), window_movable=int(movable.sum()),
                 window_changed=int((new_x[i, w] != x[i, w]).any(1).sum()),
                 bin_hits=int(mask.sum()), bin_movable=int(mask[:, mask.sum(0) > 1].sum()),
                 bin_changed=int((new_area != area).sum()))
    return [dict(r, x=a, area=b) for r, a, b in zip(rows, new_x, new_area, strict=True)], audit


def margins(box, gate, area, refs, pool_area=None):
    """Unpaired follow-ups never enter the baseline reference pool."""
    g = np.asarray(gate)
    zg, zb, single = box.combine(g, area)
    x = lr.intensity(area)
    pool = lr.intensity(pool_area) if pool_area is not None else x
    ans = dict(z_g=zg, z_b_single=zb, a0_single=single)
    for m in (5, 10):
        if m > refs.shape[-1]:
            continue
        raw = box.head.qc_scores((x,), (pool,), refs[:, :, :m])
        b = (raw - box.params["c_b"]) / box.params["sd_source_b"]
        assert b.shape == (20, len(g)) and np.isfinite(b).all()
        tag = "ref" + str(m)
        ans["draws_" + tag] = b
        ans["z_b_" + tag] = b.mean(0)
        ans["a0_" + tag] = .5 * (zg + b.mean(0))
        if m == 10 and pool_area is None:
            _, b0, a0 = box.combine(g, area, refs)
            np.testing.assert_allclose([b0, a0], [b.mean(0), ans["a0_ref10"]], rtol=0, atol=2.e-12)
    return ans


def bin_effects(box, area, refs, scores):
    """Mean of 20 independently normalized residuals, one contribution per cell."""
    x = lr.intensity(area).astype(float)
    head = box.head
    s = box.params["sd_source_b"]
    c = ((head.intercept - head.mu) / head.sd - box.params["c_b"]) / s
    weight = head.coefficient / (s * head.sd)
    x0 = x - head.means[0]
    x0 /= np.linalg.norm(x0, axis=1, keepdims=True)
    q = np.zeros_like(x)
    assert refs.shape == (20, len(x), 10)
    for ix in refs:
        for i in range(0, len(x), 32):
            z = slice(i, i + 32)
            d = x[z] - x[ix[z]].mean(1)
            q[z] += d / np.linalg.norm(d, axis=1, keepdims=True) / 20
    out = [{} for _ in area]
    for tag, block in (("single", x0), ("ref10", q)):
        effect = (block * weight).reshape(len(x), 8192, 2).sum(2)
        np.testing.assert_allclose(effect.sum(1) + c, scores["z_b_" + tag], rtol=0, atol=1.e-10)
        for row, vec, a in zip(out, effect, area, strict=True):
            idx = np.argsort(-abs(vec), kind="stable")[:10]
            row[tag] = [(int(j), float(vec[j]), bool(a[j] > 0)) for j in idx]
    return out


def appearance(area):
    nonempty = area > 0
    left = .5 * nonempty.argmax(1)
    right = .5 * (8192 - nonempty[:, ::-1].argmax(1))
    return nonempty.sum(1), left, right


def unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


def quality(source, area, desc):
    """Gate: 3 primary LODO reference P95. Full: 254 leave-one-out P99."""
    gate = source["desc"].reshape(254, -1).astype(float)
    u = unit(gate)
    v = np.asarray(desc, float).reshape(len(area), -1)
    v /= np.maximum(np.linalg.norm(v, axis=1)[:, None], 1.e-30)
    gate_dist = 1 - u @ u.T
    site = source["site"]
    gate_dist[site[:, None] == site[None, :]] = np.inf
    thresh = np.quantile(gate_dist.min(1), .95)
    assert 0 < thresh < np.inf
    gr = np.maximum(0, (1 - v @ u.T).min(1)) / thresh
    tu = unit(lr.intensity(source["area"]).astype(float))
    tv = unit(lr.intensity(area).astype(float))
    dist = 1 - tu @ tu.T
    np.fill_diagonal(dist, np.inf)
    thresh = np.quantile(dist.min(1), .99)
    assert 0 < thresh < np.inf
    br = np.maximum(0, (1 - tv @ tu.T).min(1)) / thresh
    c, l, r = appearance(source["area"])
    count, left, right = appearance(area)
    low = count < np.quantile(c, .01)
    short = right - left < np.quantile(r - l, .01)
    return [dict(gate_source_ratios=[float(gr[i])], fullspec_source_ratio=float(br[i]),
                 low_bin_count=bool(low[i]), short_span=bool(short[i]),
                 cross_medium_shift=False) for i in range(len(gr))]
