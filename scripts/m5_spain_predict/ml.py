"""Private source-only (3 lungs + 2 auxiliary) selection and locked application."""
from common_a import *
lockdown()
import importlib.util
from threadpoolctl import threadpool_limits

peer = R / "path_peer_20261226/raw"
proof = load(peer / "fitted.json", "9c3cfc444ec5399d85e05d201f41d1eef0bd06e912190da8a7bcfa613d263b64")


def import_path(file, name, checksum):
    spec = importlib.util.spec_from_file_location(name, pin(file, checksum))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source():
    driver = import_path(P / "full7_v1/fit.py", "archive7",
        "4c479e2898ec4530bd413b15ed33698ecaafdc5a5ab44cf1d25d352dee3fbfb3")
    b = driver.old.roster()
    locked = load(P / "m2_lockin_v1/fit/locked.json",
        "56e83af13aa1d3cbcaee4c9c97a75191bf31f3875892db0bead3543dcfa86f9b")
    assert driver.digest_order(b) == locked["order_sha256"]
    primary = np.flatnonzero(b.site < 3)
    aux = b.folds[0, driver.SEVEN[0], 2][0][103:]
    sel = np.r_[primary, aux]
    assert len(set(sel)) == 526 and len(primary) == 254 and len(aux) == 272
    assert np.bincount(b.site[sel]).tolist() == [151, 63, 40, 17, 255]
    allowed = {}
    for s in driver.SEVEN[:3]:
        tr, val, _, n = b.folds[0, s, 2]
        assert set(tr) == set(sel) - set(val) and set(val) == set(b.groups[s])
        np.testing.assert_array_equal(tr[n:], aux)
        for i, y in driver.sources(b, 0, s).items():
            assert i in sel and y == allowed.get(i, y)
            allowed[i] = y
    assert set(allowed) == set(sel)
    y = np.array([allowed[i] for i in sel])
    ids = b.ids[sel]
    site = b.site[sel]
    # Original has the full measurement array. The scaled arm uses the fitted mask.
    wcb = np.zeros((526, 1828, 60), np.float32)
    file = R / "study_direction_pathways_20261205/studies.npz"
    with np.load(pin(file, proof["inputs"][str(file.relative_to(ROOT))]), allow_pickle=False) as f:
        ptr, idx, x = f["ptr"], f["windows"], f["values"]
        rev = {k: i for i, k in enumerate(f["sha"])}
        for j, key in enumerate(ids):
            i = rev[key]
            sl = slice(*ptr[i:i+2])
            wcb[j, idx[sl]] = x[sl]
    folder = R / "pathway_coverage_20261226/measure"
    meta = load(folder / "manifest.json", "6beff83b728b2d61777885419f2e6de33c620c2e6cec4f03e16ab0634c2ab7bf")
    with np.load(pin(folder / "clinical.npz", meta["outputs"]["clinical.npz"]), allow_pickle=False) as f:
        rev = {k: i for i, k in enumerate(f["ids"])}
        ix = np.array([rev[k] for k in ids])
        active, desc = f["fit"][ix], f["desc"][ix[:254]]
    assert active.dtype == bool and (active <= wcb[:, :, :20].any(2)).all()
    meta = load(driver.E / "verified.json", "a429354389d3f5c272b6193bd60a2f3ccd7b765b0d3c03161875e7d9ce07e859")
    assert meta["order_sha256"] == locked["order_sha256"]
    area = np.load(pin(driver.E / "area.npy", meta["outputs"]["area.npy"]),
                   mmap_mode="r", allow_pickle=False)[primary]
    return ids, site, y, wcb, active, {"area": area, "desc": desc, "site": site[:254]}


def tools():
    # Preserve the historical classifier and 20 settings. No legacy experiment main().
    pin(ROOT / "scripts/evaluate_wolrab_to_beijing_lipid49.py",
        "c88c4e6f90f51bf9da6949fcfe12187836dcf753c2fb826581ab03dcd35186ef")
    pin(ROOT / "scripts/evaluate_serum_common_ml.py",
        "9fbdc1a975fc51d424512fd24f9aab522943b21ce2232debc6616d94d70b2946")
    pin(ROOT / "scripts/breast_masslinker_baselines.py",
        "6bb5944968a55cd1d1455b5987b68d5526a78e94eaa335724dfc18cef9e31e76")
    from scripts.evaluate_wolrab_to_beijing_lipid49 import classifiers, GRID, MORE
    KEYS = (*GRID, *MORE)
    from scripts.breast_masslinker_baselines import _select
    assert len(KEYS) == 20 and len(set(a for a, _ in KEYS)) == 10
    import_path(peer / "common.py", "common",
        "7ac831d0ff34ae9be98f89ad3ac69e367583553fe6cfd5afa6cde4a3d476557d")
    fit = import_path(peer / "fit.py", "peer_rawfit",
        "8a05911a273a4cd5d21357a8856d3e7d9de0dd8ba7e157f1546bd962868c5b24")
    freeze = import_path(peer / "freeze.py", "peer_rawfreeze",
        "6540d7cb0b4ba5581cb9604bc8d66d7670dedbdfcdf8d808ba93cd3b289115e9")
    return classifiers, list(KEYS), _select, fit, freeze


def blind_scores(tools, ids, site, y, wcb, active, train, query, keys):
    """Source-fitted single and scaled batch score grids. Never use a query label."""
    classifiers, _, _, fit, _ = tools
    n = len(train)
    ix = np.r_[train, query]
    assert len(ix) == len(set(ix)) and set(site[train]).isdisjoint(site[query])
    truth = y[train]
    assert set(truth) == {0, 1}
    x = wcb[ix].reshape(len(ix), -1)
    keep = np.ptp(x[:n], axis=0) > 1.e-8
    z = np.ascontiguousarray(x[:, keep])
    del x
    single = classifiers(z, np.r_[truth, np.full(len(query), -1)], np.arange(n),
                         np.arange(n, len(ix)), keys)
    del z
    tasks = []
    for group in np.unique(site[ix]):
        group_rows = np.flatnonzero(site[ix] == group)
        order = group_rows[np.argsort(ids[ix[group_rows]])]
        if group >= 8:
            # Post-surgery rows are separate technical samples. They only
            # receive baseline references from the matching extraction.
            assert group in (8, 9, 10)
            baseline = np.flatnonzero(site[ix] == group - 3)
            assert len(baseline) >= 20 and (baseline >= n).all() and (order >= n).all()
            tasks.append((order, baseline))
            continue
        for flag in (0, 1):
            if len(order[flag::2]):
                tasks.append((order[flag::2], order[1-flag::2]))
    assert all(not set(a).intersection(b) for a, b in tasks)
    weights = np.zeros(n)
    st = site[train]
    for role, total in ((st < 3, .7), (st >= 3, .3)):
        groups = np.unique(st[role])
        for group in groups:
            for label in (0, 1):
                use = (st == group) & (truth == label)
                assert use.any()
                weights[use] = total * .5 / len(groups) / use.sum()
    assert abs(weights.sum()-1) < 1.e-10 and abs(weights @ truth - .5) < 1.e-10
    fit.wcb, fit.active = wcb, active
    scaled = fit.learn(fit.gram(ix, tasks, n)["scaled"], truth, weights)
    return single, scaled


def select(arch, src):
    ids, site, y, wcb, active, _ = src
    _, grid, select_one, fit, freeze = arch
    scores, peer_scores = [], []
    for j in range(3):
        query = np.flatnonzero(site == j)
        tr = np.flatnonzero(site != j)
        assert len(tr) + len(query) == 526
        full, batch = blind_scores(arch, ids, site, y, wcb, active, tr, query, grid)
        scores.append((y[query], full))
        peer_scores.append(batch[None])
    cv = {cfg: select_one([(t, f[cfg]) for t, f in scores]) for cfg in grid}
    cfg = max(grid, key=lambda key: cv[key]["selection_score"])
    # freeze.select equally averages two source folds. Repeating three LODO
    # folds directly requires changing only the fold count, not the penalty.
    shifts = np.arange(-16, 17, dtype=float) * .025
    costs, offsets = [], []
    for z, (target, _) in zip(peer_scores, scores, strict=True):
        label = target.astype(bool)
        gap = z[:, :, ~label, None] - z[:, :, None, :][:, :, :, label]
        costs.append(.55 * freeze.loss(z, label) + .45 * np.logaddexp(0, 2*gap).mean((-1, -2)))
        offsets.append(freeze.loss(z[:, :, None, :] - shifts[:, None], label))
    k = int(np.mean(costs, axis=0)[0].argmin())
    bias = float(shifts[(np.mean(offsets, axis=0)[0, k] + .2*shifts**2).argmin()])
    return dict(single=list(cfg), single_cut=float(cv[cfg]["cutoff"]), batch=list(fit.GRID[k]),
                batch_cut=bias, primary=254, auxiliary=272, selection="3-site lung LODO")


def main():
    # Source choices are sealed before the target feature packet is opened.
    preflight()
    folder = Path(sys.argv[1]).resolve(strict=True)
    src = source()
    arch = tools()
    with threadpool_limits(1):
        cfg = select(arch, src)
        save(folder / "ml_lock.json", cfg)
        ids, site, y, wcb, active, primary = src
        np.savez(folder / "reference.npz", **primary)
        with np.load(folder / "query.npz", allow_pickle=False) as f:
            assert set(f.files) == {"keys", "site", "x", "fit"}
            assert set(ids).isdisjoint(f["keys"]) and set(f["site"]) == set(range(5, 11))
            height = len(f["keys"])
            train = np.arange(len(ids))
            test = np.arange(len(ids), len(ids) + height)
            key = tuple(cfg["single"])
            single, batch = blind_scores(arch, np.r_[ids, f["keys"]], np.r_[site, f["site"]],
                y, np.concatenate([wcb, f["x"]]), np.concatenate([active, f["fit"]]),
                train, test, [key])
        k = arch[3].GRID.index(tuple(cfg["batch"]))
        out = dict(ml_single=np.asarray(single[key], dtype=np.float64) - cfg["single_cut"],
                   ml_batch=np.asarray(batch[k], dtype=np.float64) - cfg["batch_cut"])
        assert all(v.shape == (height,) and np.isfinite(v).all() for v in out.values())
        np.savez(folder / "ml_scores.npz", **out)


if __name__ == "__main__":
    main()
