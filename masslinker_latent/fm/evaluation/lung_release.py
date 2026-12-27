"""CPU scoring for the three-site lung development refit of Rule A0.

An input to the gate must use the *released* primary-window mask for its
half-reference pathway embedding. Never choose a historical held-out reader
by target identity. The two intensity channels need no retention times.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import source_cut
from .readout_v2 import SourceHead
from .spectrum_controls import encode


def intensity(area):
    """From 8192 nonnegative MS1 areas to interleaved log and local contrasts."""
    area = np.asarray(area)
    if area.ndim != 2 or not np.all((area > 0).any(1)):
        raise ValueError("missing spectrum")
    x = encode(area, np.zeros_like(area))
    return np.ascontiguousarray(x[:, ::2])


def calibration(folds):
    """Each row of each primary site must occur once, as an unseen query.

    Pass (query keys, fit keys, gate margins, raw intensity scores, labels)
    for each of three studies. Fit keys include the same auxiliary studies.
    """
    if len(folds) != 3:
        raise ValueError("three hospitals required")
    held = [set(v) for v, *_ in folds]
    union = set.union(*held)
    if len(union) != sum(len(v) for v, *_ in folds):
        raise ValueError("duplicate query")
    aux = set(folds[0][1]) - union
    if not aux:
        raise ValueError("missing auxiliary sources")
    pairs, gates = [], []
    for i, (q, tr, gate, raw, y) in enumerate(folds):
        if len(tr) != len(set(tr)) or set(tr) != (union - held[i]) | aux:
            raise ValueError("fold leakage or changed auxiliary roster")
        gate = np.asarray(gate, dtype=float)
        if gate.shape != (len(q),) or np.shape(raw) != gate.shape:
            raise ValueError("score alignment")
        gates.append(gate)
        pairs.append((raw, y))
    cb = source_cut(pairs)
    sg = float(np.std(np.concatenate(gates)))
    sb = float(np.std(np.concatenate([x for x, _ in pairs])))
    if not np.isfinite([sg, sb]).all() or min(sg, sb) <= 1e-12:
        raise ValueError("degenerate source spread")
    return dict(sd_source_g=sg, sd_source_b=sb, c_b=cb)


def fit_adjustment(folds):
    """Fit the eight balanced gate residuals with equal hospital weights.

    One tuple per hospital: base logit, features, presence flags, binary label.
    Two folds reproduce historical fits. Three folds are used for release.
    This function never optimizes the A0 weights or decision threshold.
    """
    if len(folds) not in (2, 3):
        raise ValueError("two or three source folds required")
    offsets, variances, groups = [], [], []
    for base, x, seen, labels in folds:
        y = np.asarray(labels)
        if (set(y.tolist()) != {0, 1} or np.shape(base) != y.shape
                or x.shape != (len(y), 8) or seen.shape != x.shape
                or not np.isin(seen, [0, 1]).all()
                or not np.isfinite(base).all() or not np.isfinite(x).all()):
            raise ValueError("invalid source data")
        center = .5 * (x[y == 0].mean(0) + x[y == 1].mean(0))
        offsets.append(center)
        variances.append(.5 * sum(((x[y == j] - center)**2).mean(0) for j in (0, 1)))
        groups.append((np.asarray(base), x, seen, y))
    mu = np.mean(offsets, axis=0)
    sd = np.sqrt(np.mean(variances, axis=0)).clip(.15)
    parts = [(base, np.clip((x-mu)/sd, -3., 3.)*seen, y)
             for base, x, seen, y in groups]

    def objective(w):
        value = .08 * (w @ w)
        grad = .16 * w
        for base, design, y in parts:
            z = base + design @ w
            p, n = z[y == 1], z[y == 0]
            gap = n[None, :] - p[:, None]
            scale = .25 / len(parts)
            value += scale * (np.logaddexp(0, -p).mean() + np.logaddexp(0, n).mean()
                              + 2 * np.logaddexp(0, gap).mean())
            prob = expit(gap)
            grad -= scale * design[y == 1].T @ (expit(-p) + 2*prob.mean(1)) / len(p)
            grad += scale * design[y == 0].T @ (expit(n) + 2*prob.mean(0)) / len(n)
        return value, grad

    sums = np.repeat(np.eye(2), 4, axis=1)
    opt = minimize(objective, np.zeros(8), method="SLSQP", jac=True,
                   bounds=[(0., .4)]*8, options=dict(ftol=1e-11, maxiter=100),
                   constraints=dict(type="ineq", fun=lambda w: .6-sums@w, jac=lambda w: -sums))
    if not opt.success or opt.fun > objective(np.zeros(8))[0] + 1e-9:
        raise ValueError("failed constrained fit")
    return dict(center=mu.tolist(), scale=sd.tolist(), coef=opt.x.tolist())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Release:
    """Apply only the fixed 50:50, zero-cut rule to matched input rows."""
    gate: dict
    head: SourceHead
    params: dict

    def combine(self, gate_margin, area, references=None):
        """One batch, one study. None for single. Otherwise [20, N, 10].

        Rows and reference indices must come from a de-duplicated, common
        measurement batch. Aliases must be resolved before this call.
        """
        x = intensity(area)
        zg = np.asarray(gate_margin, dtype=float) / self.params["sd_source_g"]
        if zg.shape != (len(x),) or not np.isfinite(zg).all():
            raise ValueError("unmatched gate scores")
        if references is None:
            raw = self.head.predict((x,))
        else:
            r = np.asarray(references)
            if r.shape != (20, len(x), 10) or (r == np.arange(len(x))[None, :, None]).any():
                raise ValueError("expected 20 lists of 10 non-self references per row")
            raw = self.head.qc_scores((x,), (x,), r).mean(0)
        zb = (raw - self.params["c_b"]) / self.params["sd_source_b"]
        return zg, zb, .5*(zg + zb)


def load_release(folder, manifest_sha256):
    """Verify a trusted manifest pin *before* reading any model tensors."""
    import torch

    root = Path(folder)
    manifest = root / "manifest.json"
    if manifest.is_symlink() or digest(manifest) != manifest_sha256:
        raise ValueError("manifest mismatch")
    data = json.loads(manifest.read_text())
    files = data["files"]
    expected = {"gate.pt", "intensity.npz", "settings.json", "gate_reader.py"}
    if set(files) != expected or data["format"] != "lung-a0-v1":
        raise ValueError("unsupported artifacts")
    for name in expected:
        if (root/name).is_symlink() or digest(root/name) != files[name]:
            raise ValueError("artifact mismatch")
    params = json.loads((root/"settings.json").read_text())
    with np.load(root/"intensity.npz", allow_pickle=False) as f:
        head = SourceHead(1., (f["mean"],), (1.,), f["coefficient"],
                          float(f["intercept"]), float(f["mu"]), float(f["sd"]), np.empty(0))
    gate = torch.load(root/"gate.pt", map_location="cpu", weights_only=True)
    return Release(gate, head, params)
