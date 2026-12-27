"""Frozen FM2 four-study CPU evaluation.

`prepare` creates only unsigned spectra and polarities. Never open clinical
outcomes until the self-supervised checkpoint selection has been frozen.
No clock, study or patient token enters FM2. The readout has source-only folds.

Run `python -m masslinker_latent.fm2.eval_breast STAGE ROOT DATA` from the
repository root with CPU-only visibility. ROOT is a private export directory,
DATA the local phase-0 archive. After prepare and frozen feature export, run
evidence, MP, MPE, gate, then score with --audit pointing at the clock archive.
Only the auxiliary 1.0 comparator needs the local replay code and 32-slot
legacy tensor. Every FM2 feature uses the full flattened 384 × 256 state.
"""
import argparse
from pathlib import Path
import json
import os

import numpy as np

from masslinker_latent.fm.evaluation import source_cut
from masslinker_latent.fm.evaluation.fm2_breast_eval import (
    STUDIES, SIZES, METRICS, TRIALS, reference_panels, resample,
)
from masslinker_latent.fm.evaluation.lung_release import intensity
from masslinker_latent.fm.evaluation.readout_v2 import source_fit
from masslinker_latent.fm.evaluation.spectrum_controls import swap_values
from scripts.fm2_breast_eval import PINS, dates, digest, interval, validate

TRACKS = ("single", "ref5", "ref10")


def inputs(cache):
    if digest(cache) != PINS["area.npz"]:
        raise ValueError("unverified extraction")
    with np.load(cache, allow_pickle=False) as f:
        x, studies = f["area"], f["study"]
    if x.shape != (sum(SIZES), 8192) or not np.array_equal(studies, np.repeat(STUDIES, SIZES)):
        raise ValueError("study order mismatch")
    return x, studies


def exchange(x, studies, trial):
    # Match the locked baseline: new generator with the same seed per study.
    out = np.empty_like(x)
    if trial not in TRIALS or set(studies) != set(STUDIES):
        raise ValueError("exchange design")
    for name in STUDIES:
        at = studies == name
        a = x[at]
        out[at], _ = swap_values(a, np.zeros_like(a), studies[at], seed=12270700 + trial)
    if not np.array_equal(x > 0, out > 0):
        raise ValueError("exchange changed the support")
    return out


def prepare(cache, output):
    os.umask(0o077)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    x, studies = inputs(cache)
    arrays = dict(real=x, polarity=np.ones(len(x), dtype=np.int64))
    arrays.update({f"swap{i}": exchange(x, studies, i) for i in TRIALS})
    for name, a in arrays.items():
        with (output/(name+".npy")).open("xb") as f:
            np.save(f, a, allow_pickle=False)
    files = {name: digest(output/(name+".npy")) for name in arrays}
    (output/"input_receipt.json").write_text(json.dumps(files, sort_keys=True) + "\n")


def ref_margins(model, query, refs, cut):
    """Exactly the source-fit unit direction after query-specific centering.

    Compute the norms through the small target Gram matrix. Each matrix
    entry used for a query involves only that query and its own references.
    """
    x = np.hstack([np.asarray(v, dtype=float)*s for v, s in zip(query, model.scales, strict=True)])
    mu = np.concatenate([v*s for v, s in zip(model.means, model.scales, strict=True)])
    xx = x @ x.T
    xm = x @ mu
    mm = mu @ mu
    beta = x @ model.coefficient
    n, k = x.shape[0], len(refs)
    if (refs.shape != (20, n, 10) or np.any(refs == np.arange(n)[None, :, None])
            or refs.min() < 0 or refs.max() >= n or not np.all(np.diff(np.sort(refs, 2), axis=2))):
        raise ValueError("incorrect reference assignment")
    out = {"single": model.predict(query) - cut}
    for count in (5, 10):
        r = refs[:, :, :count]
        a = np.diag(xx) - 2 * xx[np.arange(n)[None, :, None], r].mean(axis=2)
        a += xx[r[:, :, :, None], r[:, :, None, :]].mean((2, 3))
        norm = np.sqrt(a.clip(min=0.))
        eps = np.sqrt(np.maximum(1., a + 2*(xm - xm[r].mean(2)) + 2*mm)*1e-13)
        pred = np.divide(beta - beta[r].mean(2), norm, out=np.zeros((k, n)), where=norm > eps)
        score = (pred + model.intercept - model.mu) / model.sd
        # Physical implementation of the same protocol, including the cutoff.
        check = model.qc_scores(tuple(v[:2] for v in query), query, r[:2, :2])
        np.testing.assert_allclose(score[:2, :2], check, atol=1e-8, rtol=0.)
        out[f"ref{count}"] = score.T - cut
    return out


def fold(studies, train_blocks, query_blocks, source_y, target, refs):
    """Accept labels only for the three training sources, in the fixed row order."""
    if set(source_y) != set(STUDIES) - {target} or set(studies) != set(STUDIES):
        raise ValueError("strict three-study training required")
    if target not in STUDIES or len(train_blocks) != len(query_blocks):
        raise ValueError("mismatched target or inputs")
    for a, b in zip(train_blocks, query_blocks, strict=True):
        if a.shape != b.shape or a.shape[0] != len(studies):
            raise ValueError("input shape")
    loc = {s: np.flatnonzero(studies == s) for s in STUDIES}
    if any(source_y[s].shape != loc[s].shape for s in source_y):
        raise ValueError("source label order")

    def fit(hold=None):
        source = [s for s in STUDIES if s not in (hold, target)]
        rows = np.concatenate([loc[s] for s in source])
        y = np.concatenate([source_y[s] for s in source])
        return source_fit(tuple(block[rows] for block in train_blocks), y, studies[rows], len(y), 1.)

    inner = []
    for s in STUDIES:
        if s != target:
            head = fit(s)
            # Always use a true validation query. A training-end intervention
            # never swaps either the inner validation or the final held-out row.
            pred = head.predict(tuple(a[loc[s]] for a in query_blocks))
            inner.append((pred, source_y[s]))
    cut = source_cut(inner)
    scale = float(np.std(np.concatenate([p for p, _ in inner])))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("collapsed source margin")
    model = fit()
    return model, cut, scale, ref_margins(model, tuple(a[loc[target]] for a in query_blocks), refs, cut)


def combine(margins, scale, gate):
    if scale <= 1e-12 or not np.isfinite(scale) or not np.isfinite(gate).all():
        raise ValueError("scale or margin invalid")
    return {track: .5*(x / scale + (gate if x.ndim == 1 else gate[:, None]))
            for track, x in margins.items()}


def write_views(out, studies, ids, y, x, embeddings, gate):
    """For each target, freeze all three reference budgets before scoring."""
    raw = (intensity(x),)
    z = (embeddings["real"],)
    arrays = {"raw": raw, "epoch0": (embeddings["epoch0"],), "fm2": z, "plus_raw": z + raw}
    rows = []
    audit = {}
    for index, s in enumerate(STUDIES):
        te = studies == s
        sy = {u: y[studies == u] for u in STUDIES if u != s}
        refs = reference_panels(ids[te], index)
        vals, params = {}, {}

        def append(tag, table):
            vals.update({tag+"_"+key: v for key, v in table.items()})

        for key, block in arrays.items():
            model, cut, scale, pred = fold(studies, block, block, sy, s, refs)
            params[key] = dict(cut=cut, scale=scale)
            append(key, pred)
            if key in ("fm2", "raw"):
                append("plus_gate" if key == "fm2" else "raw_gate", combine(pred, scale, gate[te]))
            if key == "fm2":
                for i in TRIALS:
                    changed = (embeddings[f"swap{i}"],)
                    _, c, sigma, p = fold(studies, changed, z, sy, s, refs)
                    append(f"train{i}", p)
                    params[f"train{i}"] = dict(cut=c, scale=sigma)
                    append(f"test{i}", ref_margins(model, (changed[0][te],), refs, cut))
        rows.append(vals)
        audit[s] = params
    pred = {k: np.concatenate([z[k] for z in rows]) for k in rows[0]}
    pred["gate"] = gate
    path = out/"frozen_margins.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **pred)
    return pred, dict(folds=audit, predictions=digest(path))


COMPARISONS = (
    ("fm2", "raw"), ("fm2", "epoch0"), ("plus_raw", "raw"), ("plus_raw", "epoch0"),
    ("plus_gate", "raw_gate"), ("plus_gate", "raw"), ("fm2", "train"), ("fm2", "test"),
)


def summary(studies, labels, pred, days, draws=5000):
    """Use the registered sample-level bootstrap for every contrast and day stratum."""
    all_groups = {}
    for i, s in enumerate(STUDIES):
        ix = studies == s
        margins = {k: v[ix] for k, v in pred.items()}
        all_groups[s] = resample(labels[ix], margins, i, days=days if i == 3 else None, draws=draws)
        for side in ("train", "test"):
            for track in TRACKS:
                name = f"{side}_{track}"
                a = all_groups[s]
                a[name] = np.mean([a.pop(f"{side}{j}_{track}") for j in TRIALS], axis=0)
    for key, weights in (("weighted", SIZES), ("macro", None)):
        all_groups[key] = {
            k: np.average([all_groups[s][k][:, :4] for s in STUDIES], axis=0, weights=weights)
            for k in all_groups[STUDIES[0]]}
    out = {}
    for group, data in all_groups.items():
        for track in TRACKS:
            for left, right in COMPARISONS:
                data[f"{left}_minus_{right}_{track}"] = data[f"{left}_{track}"] - data[f"{right}_{track}"]
        names = METRICS + ("same_day", "other_day") if group == STUDIES[-1] else METRICS
        out[group] = {k: {m: interval(x) for m, x in zip(names, values.T, strict=True)}
                      for k, values in data.items()}
    return out


def verify_baseline(result, path):
    if digest(path) != "69cf3b1162b7b5dd639eb89c0c7b46ba787c75c4a4c799711bef7751976e8d4d":
        raise ValueError("unverified baseline")
    baseline = json.loads(path.read_bytes())
    n = 0
    for g in result:
        for track in TRACKS:
            for name, item in result[g]["raw_"+track].items():
                old = baseline[g]["real_"+track][name]
                for field in item:
                    np.testing.assert_allclose(item[field], old[field], atol=1.e-10, rtol=0.)
                    n += 1
    return n

def path_predictions(h, panel, measurements, studies, ids, source_y, fit, pe):
    """Adapter over the archived heads_t/oof_f code. No auxiliary sites here."""
    from types import SimpleNamespace
    import torch

    train = np.flatnonzero(np.isin(studies, list(source_y)))
    test = np.flatnonzero(~np.isin(studies, list(source_y)))
    if not (len(test) and 1 <= len(source_y) <= 3 and set(source_y) < set(STUDIES)):
        raise ValueError("unexpected gate split")
    masked = np.full(len(studies), -1, int)
    for src, y in source_y.items():
        masked[studies == src] = y
    h.h.adj = np.arange(len(ids))
    h.learn.Read = h.Net
    h.learn.STEPS = (32, 96, 224)
    h.old.ds = h.old.b.ds = SimpleNamespace(
        ids=ids, y=masked, study=studies, rows=[dict(site=s) for s in studies],
        ptr=np.r_[0, np.cumsum(fit.sum(1))])
    eligible = fit[train].any(0)
    desc = np.stack([panel.summaries(*measurements[i], eligible)[2] for i in test])
    x = pe[test].clone()
    with torch.no_grad():
        p = panel.get_router("anchorp")(torch.tensor(desc))
        x[:, :, :8] = .5*(x[:, :, :8]+p)
    result = np.zeros((len(studies), 3, 2))
    for member in range(5):
        tr = h.learn.fit.choose(train, member)
        if not set(tr) <= set(train) or (masked[tr] < 0).any():
            raise ValueError("source head leakage")
        hist, states, loss = h.sm.run_fit(tr, test, np.array([], int), pe, "control", True)
        if not np.isfinite(loss).all() or len(loss) != 224:
            raise ValueError("gate training failed")
        for col, step in enumerate(h.learn.STEPS):
            net = h.Net("control")
            net.load_state_dict(states[step])
            net.eval()
            pars = hist[str(step)]
            if not member:
                result[test, col, 0] = pars["scores"]  # source policy uses full P
            with torch.no_grad():
                v = net(x).numpy().astype(float)
            result[test, col, 1] += (v - pars["center"]) / (5*pars["scale"])
    return result


def permuted_members(members, balance, ids, source_rows, y):
    """Train a member expert for one primary source, evaluate only other sources."""
    import torch

    tr = np.flatnonzero(source_rows)
    va = np.flatnonzero(~source_rows)
    bank = members.bank
    members.lookup = dict(zip(ids, range(len(ids)), strict=True))
    members.lab = dict(zip(ids[tr], y, strict=True))
    q = bank[tr]
    idx = torch.where((q.amax(0) != q.amin(0)).any(1))[0]
    model = members.fit_one((0, ids[tr].tolist(), idx))
    if not len(idx) or sum(balance.LENS) != 208:
        raise ValueError("missing permutation calibration")
    effects = balance.counter(bank[va], model)
    ans = np.zeros((len(ids), 5))
    ans[va, :4] = np.average(effects, axis=1, weights=balance.LENS)
    ans[va, 4] = bank[va][:, idx].any(2).any(1).numpy()
    return ans


def calibrated_gate(studies, source_y, query, paths, residuals, policy):
    """One outer or inner gate, estimated only on two or three source studies."""
    from masslinker_latent.fm.evaluation.lung_release import fit_adjustment

    sources = frozenset(source_y)
    if query in sources or len(sources) not in (2, 3) or not sources < set(STUDIES):
        raise ValueError("leaked or insufficient gate sources")
    inner = [s for s in STUDIES if s in sources]
    targets = [source_y[s] for s in inner]
    random = np.random.default_rng(6789)
    folds = [policy.sampling(y, studies[studies == s], random)
             for y, s in zip(targets, inner, strict=True)]
    logits = [paths[sources-{s}][studies == s, :, 0] for s in inner]
    grid = ("32", "96", "224")
    chosen = grid[policy.score(folds, logits)[0].argmax()]
    rules, _, _ = policy.policies(folds, targets, logits, chosen)
    index = int(rules["early"][0].argmax())
    cut = float(rules["early"][1])

    def features(train, held):
        if held in train:
            raise ValueError("in-sample gate")
        rows = studies == held
        base = paths[train][rows, index, 1] - cut
        experts = np.stack([residuals[s][rows] for s in inner if s in train])
        response = np.zeros((len(base), 8))
        response[:, :4] = experts[:, :, :4].mean(0)
        support = np.zeros_like(response)
        support[:, :4] = experts[:, :, 4].any(0)[:, None]
        # No auxiliary studies in breast LODO. Overlap and novel are absent.
        return base, response, support

    par = fit_adjustment([(*features(sources-{s}, s), source_y[s]) for s in inner])
    base, x, visible = features(sources, query)
    delta = np.clip((x-par["center"])/par["scale"], -3., 3.)*visible
    return base + .25 * (delta @ par["coef"]), dict(step=int(grid[index]), cut=cut)


def gate_fold(studies, source_y, query, paths, residuals, policy):
    if set(source_y) != set(STUDIES) - {query}:
        raise ValueError("strict three-study gate required")
    margin, audit = calibrated_gate(studies, source_y, query, paths, residuals, policy)
    inner = []
    for s in STUDIES:
        if s in source_y:
            sub = {k: v for k, v in source_y.items() if k != s}
            m, _ = calibrated_gate(studies, sub, s, paths, residuals, policy)
            inner.append(m)
    scale = float(np.std(np.concatenate(inner)))
    if not np.isfinite(scale) or scale <= 1.e-12:
        raise ValueError("collapsed gate")
    return margin / scale, dict(audit, scale=scale)

def validate_export(root, run, x):
    from .frozen import locked

    locked(run)
    manifest = digest(run/"frozen.json")
    r = json.loads((root/"export_receipt.json").read_bytes())
    if r["frozen"] != manifest:
        raise ValueError("wrong checkpoint selection")
    stems = ("real", "swap0", "swap1", "swap2")
    expected = {k+".npy": digest(root/(k+".npy")) for k in (*stems, "polarity")}
    source = json.loads((root/"input_receipt.json").read_bytes())
    if r["inputs"] != expected or expected != {k+".npy": v for k, v in source.items()}:
        raise ValueError("swapped or incomplete input")
    studies = np.repeat(STUDIES, SIZES)
    for k in stems:
        check = x if k == "real" else exchange(x, studies, int(k[-1]))
        np.testing.assert_array_equal(check, np.load(root/(k+".npy"), allow_pickle=False))
    np.testing.assert_array_equal(np.ones(len(x)), np.load(root/"polarity.npy", allow_pickle=False))
    features = {}
    for k in ("epoch0", *stems):
        f = root/f"z_{k}.npy"
        if digest(f) != r["outputs"][f.name]:
            raise ValueError("altered embeddings")
        v = np.load(f, mmap_mode="r", allow_pickle=False)
        if v.shape != (len(x), 384*256) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("wrong embedding shape")
        features[k] = v
    return features, manifest


def clinical(cache, label_file):
    x, studies = inputs(cache)
    digest(label_file)
    with np.load(cache, allow_pickle=False) as z, np.load(label_file, allow_pickle=False) as labels:
        ids = z["ids"]
        validate(x, ids, studies, labels)
        y = labels["y"].astype(int)
    return x, ids, studies, y


def score(root, data, audit):
    os.umask(0o077)
    run = root.parent/"run"
    cache = data/"fm2_corpus_v1/breast/area.npz"
    embeddings, manifest = validate_export(root, run, inputs(cache)[0])
    x, ids, studies, y = clinical(cache, data/"breast/four/labels.npz")
    gate_file = root/"gate.npz"
    if digest(gate_file) != json.loads((root/"gate_audit.json").read_bytes())["gate"]:
        raise ValueError("altered gate")
    with np.load(gate_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        if str(f["frozen"]) != manifest:
            raise ValueError("wrong protocol")
        gate = f["gate"]
    if (root/"frozen_margins.npz").is_file():
        info = json.loads((root/"prediction_receipt.json").read_bytes())
        if (info["predictions"] != digest(root/"frozen_margins.npz")
                or info["gate"] != digest(gate_file)
                or info["export"] != digest(root/"export_receipt.json")):
            raise ValueError("stale predictions")
        with np.load(root/"frozen_margins.npz", allow_pickle=False) as f:
            pred = dict(f)
    else:
        pred, info = write_views(root, studies, ids, y, x, embeddings, gate)
        info.update(export=digest(root/"export_receipt.json"), gate=digest(gate_file))
        (root/"prediction_receipt.json").write_text(json.dumps(info, indent=2))
    days = dates(audit, y[studies == STUDIES[-1]])
    stats = summary(studies, y, pred, days)
    matched = verify_baseline(stats, data/"fm2_corpus_v1/breval/aggregate.json")
    with (root/"aggregate.json").open("x") as out:
        json.dump(stats, out, indent=2, allow_nan=False)
    print("matched baseline entries", matched, "results", digest(root/"aggregate.json"))

def counts(row, windows):
    """Technical evidence for the 1.0 branch only. No retention-time feature."""
    from collections import Counter
    from . import area
    from .breast_extract import digest as stream_digest

    if "native_path" in row:
        path = row["native_path"]
        if stream_digest(path) != row["native_sha256"]:
            raise ValueError("unverified replay")
        n = row["scans"]
        with np.load(path, allow_pickle=False) as f:
            a = f["positive_scan_fraction"][[0, 3], :1828].astype(float)*n
        np.testing.assert_allclose(np.rint(a), a, atol=.003, rtol=0)
        return np.rint(a).astype("i4"), n
    c = np.zeros((2, len(windows)), dtype="i4")
    n = 0
    with Path(row["path"]).open("rb") as f:
        stream = area.DigestStream(f)
        groups = {}
        for mode, _, item in area.scans(stream, Counter(), groups):
            if mode != "positive":
                continue
            n += 1
            x, y = area.mzxml(item) if area.tag(item) == "scan" else area.mzml(item, groups)
            for k, threshold in enumerate((0, 1000)):
                a = np.sort(x[y > threshold].astype(float))
                c[k] += a.searchsorted(windows[:, 0], "right") < a.searchsorted(windows[:, 1], "left")
    if stream.hash.hexdigest() != row["sha256"] or n != row.get("scans", n):
        raise ValueError("raw receipt mismatch")
    return c, n


def technical(job):
    row, cache, key, windows, dest = job
    if digest(cache) != key:
        raise ValueError("RBF digest mismatch")
    with np.load(cache, allow_pickle=False) as f:
        x, valid = f["x"], f["valid"].astype(bool)
    (hits, strong), n = counts(row, windows)
    np.testing.assert_array_equal((x[:, :20] != 0).any(1) & valid, strong > 0)
    with dest.open("xb") as f:
        np.savez(f, x=x, valid=valid, coverage=valid.copy(), hits=hits, strong=strong,
                 seen=hits > 0, high=strong > 0, weak=(hits > 0) & (strong == 0),
                 raw_hits=hits, raw_strong=strong, scans=np.int32(n), sha=row["sha256"])


def evidence(root, data):
    from concurrent.futures import ProcessPoolExecutor

    manifest = data/"fm2_corpus_v1/breast/manifest.json"
    roster = data.parent/"breast_corrected_masslinker_20261202/roster.json"
    schema = Path("assets/schema.json")
    pins = {
        manifest: "6284e76cd197899452830bda696d6bf914a60bfd1d49d315dfef5cb781403297",
        roster: "5b45efd4b124238019af032a6593b817ce937732a229acb45dce09ad92a51961",
        schema: "469d76f65d776c767d75e9f1a6993e1273806aa5a0b1f8fab7124068f0becc4a",
    }
    if any(digest(f) != h for f, h in pins.items()):
        raise ValueError("unexpected technical archive")
    windows = np.array([r["window"] for r in json.loads(schema.read_bytes())["groups"]], float)
    windows += 1.0072764665789
    rows = json.loads(manifest.read_bytes())
    cache_file = manifest.parent/"area.npz"
    inputs(cache_file)
    with np.load(cache_file, allow_pickle=False) as f:
        ids = f["ids"]
    np.testing.assert_array_equal(ids, [r["sha256"] for r in rows])
    caches = {r["source_sha256"]: (Path(r["cache"]), r["cache_sha256"])
              for r in json.loads(roster.read_bytes())["rows"] if r["source_sha256"] in ids}
    for p in (data/"breast/msv/encoded").glob("*.json"):
        r = json.loads(p.read_bytes())
        caches[r["raw_sha256"]] = p.parent/r["cache"], r["cache_sha256"]
    (root/"gate").mkdir(mode=0o700)
    jobs = [(r, *caches[r["sha256"]], windows, root/"gate"/f"{i:03d}.npz") for i, r in enumerate(rows)]
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(technical, jobs))


def records(root, ids):
    for i, key in enumerate(ids):
        with np.load(root/"gate"/f"{i:03d}.npz", allow_pickle=False) as f:
            r = dict(f)
        if r.pop("sha").item() != key:
            raise ValueError("wrong gate row")
        yield r


def embed_legacy(root, data, stage):
    """Run each stage in a fresh CPU interpreter with local frozen adapters."""
    import sys
    import tempfile
    import torch

    torch.set_num_threads(1)
    cache_file = data/"fm2_corpus_v1/breast/area.npz"
    inputs(cache_file)
    with np.load(cache_file, allow_pickle=False) as f:
        ids = f["ids"]
    out = []
    rows = records(root, ids)
    if stage == "MP":
        sys.path.insert(0, str(data.parent/"path_geometry_20261226"))
        import single_g as sg

        tempfile.tempdir = os.environ["TMPDIR"] = str(root)
        with sg.api.backbone() as backbone, torch.no_grad():
            for row in rows:
                z, b = sg.generate(backbone, "positive", ("anchorp",), **{k: row[k] for k in sg.FIELDS})
                np.testing.assert_array_equal(sg.hist.decode(z, "student")["fit"], row["high"])
                out.append(sg.compose(z, b, "anchorp"))
    elif stage == "MPE":
        sys.path.insert(0, str(data.parent/"path_correction_20261226"))
        import export_c as ec

        tempfile.tempdir = os.environ["TMPDIR"] = str(root)
        with torch.no_grad():
            for z, row in zip(np.load(root/"MP.npy", allow_pickle=False), rows, strict=True):
                v, _ = ec.sr.quality_views(z, row["high"], row)
                z[:, 232:240] = .04*v[0, 0]
                z[:, 240:248] = .04*v[0, 1]
                out.append(z)
    a = np.stack(out)
    if a.shape != (sum(SIZES), 32, 256) or not np.isfinite(a).all():
        raise ValueError("invalid legacy features")
    with (root/(stage+".npy")).open("xb") as f:
        np.save(f, a, allow_pickle=False)


def refit_legacy(root, data):
    """Use the existing private CPU implementation of the expert networks."""
    from itertools import combinations
    import sys
    import tempfile
    import importlib.util
    import torch

    reports = data.parent
    torch.set_num_threads(1)
    sys.path[:0] = [str(reports/"path_fusion_20261226"), str(reports/"path_transfer_20261226")]
    import oof_f as oo
    import heads_t as h
    import balance_f as bf
    import members_f as mf

    spec = importlib.util.spec_from_file_location("aux_frozen_br", mf.AUX/"fit.py")
    mf.aux = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf.aux)
    tempfile.tempdir = os.environ["TMPDIR"] = str(root)
    _, ids, studies, y = clinical(data/"fm2_corpus_v1/breast/area.npz", data/"breast/four/labels.npz")
    rows, fits = [], []
    for r in records(root, ids):
        fits.append(r["high"])
        w = np.flatnonzero(r["high"])
        v, loc, ok = oo.pathpool.measurements(w, r["x"][w])
        if not ok.all():
            raise ValueError("invalid curve")
        rows.append((w, v, loc))
    fit = np.stack(fits)
    z = np.load(root/"MPE.npy", allow_pickle=False)
    pe = torch.tensor(z[:, :, 232:248]*25.)
    with np.load(reports/"path_reliability_20261226/tech/support.npz", allow_pickle=False) as f:
        order = f["order"]
    mf.bank = torch.from_numpy(z[:, :, :232].reshape(-1, 1856, 4)[:, order])
    np.testing.assert_array_equal(fit, mf.bank.numpy().any(2))
    paths, members = {}, {}
    for n in (1, 2, 3):
        for subset in combinations(STUDIES, n):
            sy = {s: y[studies == s] for s in subset}
            paths[frozenset(subset)] = path_predictions(h, oo.panel_i, rows, studies, ids, sy, fit, pe)
    for s in STUDIES:
        members[s] = permuted_members(mf, bf, ids, studies == s, y[studies == s])
    margins, audit = [], {}
    for s in STUDIES:
        sy = {u: y[studies == u] for u in STUDIES if u != s}
        g, audit[s] = gate_fold(studies, sy, s, paths, members, h.score)
        margins.append(g)
    frozen = digest(root.parent/"run/frozen.json")
    with (root/"gate.npz").open("xb") as f:
        np.savez(f, gate=np.concatenate(margins), ids=ids, frozen=frozen)
    saved = dict(settings=audit, gate=digest(root/"gate.npz"))
    (root/"gate_audit.json").write_text(json.dumps(saved))


def main():
    """Use prepare before GPU export, then evidence, MP, MPE, gate and score."""
    import sys
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "evidence", "MP", "MPE", "gate", "score"))
    cli.add_argument("root", type=Path, help="private breast export folder under the run parent")
    cli.add_argument("data", type=Path, help="private phase-0 receipts root")
    cli.add_argument("--audit", type=Path, help="private clock archive, for scoring only")
    args = cli.parse_args()
    root, data = args.root.resolve(), args.data.resolve()
    if args.stage == "prepare":
        return prepare(data/"fm2_corpus_v1/breast/area.npz", root)
    from .frozen import locked
    locked(root.parent/"run")
    os.environ["TMPDIR"] = str(root)
    if args.stage == "evidence":
        evidence(root, data)
    elif args.stage in ("MP", "MPE"):
        embed_legacy(root, data, args.stage)
    elif args.stage == "gate":
        refit_legacy(root, data)
    elif args.stage == "score":
        if not args.audit:
            cli.error("--audit is required for score")
        score(root, data, args.audit)


if __name__ == "__main__":
    main()
