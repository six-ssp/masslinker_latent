"""Exact T2 plus full-spectrum M1 margins and query-level contributions.

Only source labels enter the numerical model. For cross-cancer runs all fits,
source cuts, scales, QC limits and attributions exclude the held cancer.
"""
import numpy as np
from scipy.linalg import solve

from masslinker_latent.fm.evaluation import _weights, source_cut
from masslinker_latent.fm2 import eval_seven as seven, eval_spain as sp
from masslinker_latent.fm2.dual import dictionary
from .cards import BASE, ROOT, read, require, sha

BANK = BASE/'fm2_audit_t235/private/stage2'
EXPORT = '193845ad94d23c23682599af2f0740d20fe85d8691d82a6ec8eabeb8dbe3ef7d'
MODEL = 'T2_full'
PART = np.array([1, 1, 1, 2, 2, 3, 3, 2, 1])
MEDIA = np.array(['serum' if i in (0, 3, 4, 5, 8) else 'plasma' for i in range(9)])


def _inputs():
    index = read(BANK/'export.json', EXPORT)['index'][MODEL]

    def features(panel, name):
        root = BANK/MODEL/panel
        receipt = read(root/'features.json', index[panel])
        require(receipt['name'] == MODEL, 'changed encoder')
        seven.pin(root/name, receipt['outputs'][name])
        return np.load(root/name, allow_pickle=False, mmap_mode='r')

    z = np.vstack((features('seven', 'pretrained.npy')[:794], features('spain', 'z_real.npy')[:80]))
    require(z.shape == (874, 512*128), 'unexpected T2 features')
    roster = seven.load_roster(BASE)
    names = sp.baseline(BASE)
    selected, _, _, _ = sp.source(BASE, names)
    folder = BASE/'fm2_pretrain_v1/spain'
    raw = np.load(seven.pin(BASE/'full7_v1/encoded/area.npy'), allow_pickle=False)
    salt = read(folder/'areas.json', sp.AREAS)
    raw2 = np.load(seven.pin(folder/'real.npy', salt['real.npy']), allow_pickle=False)[:80]
    area = np.vstack((raw, raw2))
    site = np.r_[[seven.STUDIES.index(s) for s in roster.site], np.repeat(8, 80)].astype(int)
    valid = area > 0
    support = valid.sum(1)
    span = valid.shape[1]-valid.argmax(1)-valid[:, ::-1].argmax(1)
    groups = roster.groups+[np.arange(794, 874)]
    refs = roster.refs+[sp.refs(names['POLAR'])]
    meta = ROOT/'private/inputs/meta.npz'
    with np.load(meta, allow_pickle=False) as manifest:
        np.testing.assert_array_equal(site, manifest['study'])
        for q, r in zip(groups, refs, strict=True):
            np.testing.assert_array_equal(q[r[0]], manifest['refs'][q])
    return roster, groups, site, refs, (z, sp.intensity(area)), selected, (support, span)


def _raw_solution(grams, y, site, primary):
    """M1 dual, yielding coefficients on centered, unit-energy blocks."""
    w = _weights(site, y, primary)
    n = len(w)
    energy = [float(w @ np.diag(g)-w @ g @ w) for g in grams]
    require(min(energy) > 0, 'empty block')
    k = sum(g/e for g, e in zip(grams, energy))
    mu = k @ w
    ck = k-mu[:, None]-mu[None, :]+w @ mu
    norm = np.sqrt(np.maximum(0, np.diag(ck)))
    inv = np.divide(1., norm, out=np.zeros_like(norm),
                    where=norm**2 > np.maximum(1., np.diag(k)+w @ mu)*1.e-13)
    kernel = ck*inv[None, :]*inv[:, None]
    system = (kernel+kernel.T)/2+np.diag(1./(n*w))
    a, b = solve(system, np.column_stack((2.*y-1, np.ones(n))), assume_a='pos').T
    bias = a.sum()/b.sum()
    coef = a-bias*b
    fit = kernel @ coef+bias
    avg = w @ fit
    sd = max(.2, np.sqrt(w @ (fit-avg)**2))
    dual = coef*inv
    return np.asarray(energy), dual-dual.sum()*w, float((bias-avg)/sd), float(sd)


def _contributions(blocks, energy, dual, intercept, scale, fit, q, refs):
    """Direct primal check of the Gram solution, with T2 slot deletion.

    Hold the reference panel fixed. Deleting a centered pathway sets its 128
    coordinates to zero and recomputes the joint norm. Each raw bin combines
    its two exact additive numerator contributions at that same joint norm.
    """
    n = len(q)
    require(refs.shape == (20, n, 10) and refs.min() >= 0 and refs.max() < n
            and not np.any(refs == np.arange(n)[None, :, None])
            and (np.diff(np.sort(refs, axis=2), axis=2) > 0).all(), 'invalid reference rows')
    num, width, effect = [], [], []
    for data, e, k in zip(blocks, energy, (512, 8192), strict=True):
        direction = dual @ data[fit].astype('d')/e
        x = data[q].astype('d')
        contrib = np.einsum('ntf,tf->nt', x.reshape(n, k, -1), direction.reshape(k, -1))
        num.append(contrib)
        width.append(e)
        effect.append(x)
    first, second = num
    paths = np.zeros((n, 256))
    bins = np.zeros((n, 8192))
    both = np.empty((20, n))
    latent = np.zeros(n)
    for j, r in enumerate(refs):
        sets, labels = np.unique(r, axis=0, return_inverse=True)
        labels = labels.reshape(-1)
        # Split by identical reference roster. A set has at most 11 distinct
        # ten-row rosters in the registered leave-query-out panels.
        slot, full = np.empty((n, 256)), np.zeros(n)
        for x, e, k in zip(effect, width, (512, 8192)):
            for l, use in enumerate(sets):
                ix = np.flatnonzero(labels == l)
                d = x[ix]-x[use].mean(0)
                full[ix] += np.einsum('ij,ij->i', d, d)/e
                if k == 512:
                    sub = d.reshape(len(ix), 512, -1)[:, :256]
                    slot[ix] = np.einsum('ntf,ntf->nt', sub, sub)/e
        p = first-first[sets].mean(1)[labels]
        b = second-second[sets].mean(1)[labels]
        den = np.sqrt(full)
        require((den > 1.e-10).all() and (full[:, None] > slot).all(), 'zero query energy')
        z = p.sum(1)
        total = z+b.sum(1)
        both[j] = intercept+total/(den*scale)
        latent += intercept+2*z/(den*scale)
        paths += (total[:, None]/den[:, None]
                  -(total[:, None]-p[:, :256])/np.sqrt(full[:, None]-slot))/scale
        bins += b/(den[:, None]*scale)
    return both, latent/20, paths/20, bins/20


def _alarms(grams, fit, q, main, site, quality):
    def unusual(g):
        # Distance to the unweighted training centroid. Source-only 99th percentile.
        row = g[:, fit].mean(1)
        distance = g.diagonal()-2*row+row[fit].mean()
        return distance[q] > np.quantile(distance[fit], .99)
    support, span = quality
    checks = [unusual(g) for g in grams]
    checks += [v[q] < np.quantile(v[fit], .01) for v in (support, span)]
    checks.append(~np.isin(MEDIA[site[q]], MEDIA[site[fit[:main]]]))
    return np.stack(checks, 1)


def _fold(fit, primary, inner, site, allowed):
    require(set(fit) <= set(allowed) and len(np.unique(fit)) == len(fit)
            and 0 < primary <= len(fit), 'source outside permitted fold')
    for t, q, main in inner:
        require(set(t).isdisjoint(q) and set(t).union(q) == set(fit)
                and set(q) <= set(fit[:primary]) and set(t[main:]) == set(fit[primary:])
                and 0 < main <= len(t), 'inner source leakage')
    np.testing.assert_array_equal(np.sort(np.concatenate([q for _, q, _ in inner])),
                                  np.sort(fit[:primary]))
    return fit, primary, inner


def _lodo(roster, j, site, allowed):
    def limit(f):
        t, q, n = roster.folds[0, j, f]
        allowed_t = np.isin(t, allowed)
        require(allowed_t[:n].all(), 'primary source unexpectedly held out')
        return t[allowed_t], q, n
    fit, _, primary = limit(2)
    return _fold(fit, primary, [limit(0), limit(1)], site, allowed)


def _holdout(fit, primary, site, allowed):
    # Whole primary cohorts held out in turn, auxiliary sources never in calibration.
    inner = []
    for s in np.unique(site[fit[:primary]]):
        rows = site[fit] == s
        inner.append((fit[~rows], fit[rows], primary-int(rows.sum())))
    return _fold(fit, primary, inner, site, allowed)


def _compute(spec, queries, groups, refs, site, quality, roster, grams, blocks, standard=False):
    fit, primary, inner = spec
    source = seven.labels(BASE, roster, fit)
    labels = lambda t: np.asarray([source[i] for i in t])
    inner_scores = [(seven.score(grams, t, q, labels(t), site[t], m)[0], labels(q))
                    for t, q, m in inner]
    cut = source_cut(inner_scores)
    spread = float(np.concatenate([p for p, _ in inner_scores]).std()) if standard else 1.
    require(spread > 1.e-12, 'zero source dispersion')
    energy, dual, intercept, scale = _raw_solution([g[np.ix_(fit, fit)] for g in grams],
                                                   labels(fit), site[fit], primary)
    for j in queries:
        q, r = groups[j], refs[j]
        require(set(q).isdisjoint(fit), 'query overlap')
        margins = (seven.score(grams, fit, q, labels(fit), site[fit], primary, r)[10]-cut)/spread
        replay, latent, paths, bins = _contributions(
            blocks, energy, dual, (intercept-cut)/spread, scale*spread, fit, q, r)
        np.testing.assert_allclose(margins, replay, atol=1.e-7, rtol=0)
        yield j, (margins, latent, paths, bins, _alarms(grams, fit, q, primary, site, quality))


def _record(effect, names, allow):
    joint, g, path, bins, flags = effect
    b = 2*joint-g
    value = float(.5*(g+b))
    require(abs(value-joint) < 1.e-12 and (value >= 0) == (joint >= 0), 'decision drift')
    state = 'discordant' if (g >= 0) != (b >= 0) else 'concordant_positive' if g >= 0 else 'concordant_negative'
    qc = dict(z_g=float(g), z_b_ref10_mean=float(b), joint_a0_ref10=value, track_agreement=state,
              margin_band='low' if abs(value) < .25 else 'middle' if abs(value) < .5 else 'high')
    qc.update(zip(('gate_source_ood', 'fullspec_source_ood', 'low_coverage',
                   'possible_mz_truncation', 'cross_medium_shift'), map(bool, flags), strict=True))
    def direction(x):
        return 'positive' if x > 0 else 'negative'
    paths = [[names[j], direction(path[j])] for j in np.argsort(-np.abs(path), kind='stable')
             if names[j] in allow and path[j] != 0][:5]
    cells = [[float(j*.5), float(j*.5+.5), direction(bins[j])]
             for j in np.argsort(-np.abs(bins), kind='stable')[:10] if bins[j] != 0]
    return dict(qc=qc, pathways=paths, bins=cells)


def generate(allow):
    roster, groups, site, refs, features, selected, quality = _inputs()
    names = dictionary(ROOT.parents[2]/'assets/schema.json')[1]
    grams = tuple(seven.gram(x) for x in features)
    store = [[] for _ in range(4)]
    proof = dict(export=EXPORT, jobs=[], max_abs={}, flags=['centroid_p99','count_p01','span_p01'])
    for k in range(4):
        store[k] = [None]*874
    all_train = np.arange(693)
    allowed = [all_train]+[all_train[PART[site[:693]] != k] for k in (1, 2, 3)]
    old = BANK/MODEL
    seal = read(old/'seven/predictions.json')
    require(seal['features']['pretrained.npy'] == sha(old/'seven/pretrained.npy'), 'bank drift')
    with np.load(seven.pin(old/'seven/margins.npz', seal['margins']), allow_pickle=False) as z:
        reference = z['fm_raw_10'][0]
    signs = read(old/'spain/score_receipt.json')
    with np.load(seven.pin(old/'spain/frozen_scores.npz', signs['scores']), allow_pickle=False) as z:
        spain = z['POLAR_fm_raw_ref10']
    proof['history'] = [seal['margins'], signs['scores']]
    pending = {}

    def apply(spec, queries, folds, *, standard=False):
        fit = spec[0]
        for k in folds:
            require(set(fit) <= set(allowed[k]), 'held cancer contaminated numerical source')
        print('ridge', len(fit), queries, folds, flush=True)
        proof['jobs'].append(dict(n=len(fit), sites=np.unique(site[fit]).tolist(), panels=queries,
                                  folds=folds, scaled=standard))
        for j, (margins, latent, path, bins, qc) in _compute(
                spec, queries, groups, refs, site, quality, roster, grams, features, standard):
            for k in folds:
                pending.setdefault((k, j), []).append((margins, latent, path, bins, qc))

    for j in range(7):
        # The full M1 sources are safe for the kidney-held fold when j < 5.
        # Kidney tasks already have a single primary study without auxiliaries.
        if j in (3, 4):
            # Predictions on the independent plasma study use both directions.
            full = _lodo(roster, j, site, all_train)
            apply(full, [j], [0, 3])
            apply(full, [7], [0])
        else:
            apply(_lodo(roster, j, site, all_train), [j],
                  [0, 3] if j < 3 else [0, 1, 2])
        if j < 5:
            fold = 2 if j < 3 else 1
            apply(_lodo(roster, j, site, allowed[fold]), [j], [fold])

    # CV test cards. No held-cancer studies contribute any numerical parameters.
    pancreas = selected[254:]
    lung = selected[:254]
    apply(_holdout(pancreas, len(pancreas), site, allowed[1]), [0, 1, 2], [1])
    apply(_holdout(lung, len(lung), site, allowed[2]), [3, 4, 7], [2])
    release = _holdout(selected, 254, site, allowed[3])
    apply(release, [5, 6], [3])
    apply(release, [8], [0], standard=True)

    for (k, j), values in pending.items():
        rows = groups[j]
        blocks = list(zip(*values, strict=True))
        require(len(values) == 1+int(k == 0 and j == 7), 'direction count')
        m, g, path, bins = [np.mean(v, axis=0) for v in blocks[:4]]
        mask = np.any(blocks[4], axis=0)
        if k == 0:
            target = spain if j == 8 else reference[:, rows]
            actual = m.mean(0) if j == 8 else m
            np.testing.assert_allclose(actual, target, rtol=0, atol=1.e-7)
            np.testing.assert_array_equal(actual >= 0, target >= 0)
            proof['max_abs'][str(j)] = float(np.max(np.abs(actual-target)))
            # Exact released decision margins, no recalibration.
            joint = target if j == 8 else target.mean(0)
        else:
            joint = m.mean(0)
        for i, r in enumerate(rows):
            rec = _record((joint[i], g[i], path[i], bins[i], mask[i]), names, allow)
            store[k][r] = (rec, str(MEDIA[j]))
    for k, n in enumerate([874, 693, 794, 693]):
        require(sum(v is not None for v in store[k]) == n, 'missing fold cards')
    return store, proof
