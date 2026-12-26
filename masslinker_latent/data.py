import csv
import json
from pathlib import Path

import numpy as np
import torch
from openpyxl import load_workbook
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit

from .schema import fingerprint, read_csv, save_json, write_csv


def read_manifest(path, require_splits=True, allowed_splits=("train", "val", "test")):
    rows = read_csv(path)
    required = {"sample_id", "study_id", "subject_id", "polarity", "encoded_path", "label"}
    if require_splits:
        required.add("split")
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest requires columns: {sorted(required)}")
    seen, groups, paths = set(), {}, {}
    for r in rows:
        for k in required:
            r[k] = r[k].strip()
        if not all(r[k] for k in required - {"label", "split"}):
            raise ValueError(f"Missing identity/path/polarity: {r['sample_id']}")
        if r["sample_id"] in seen:
            raise ValueError(f"Duplicate record sample_id: {r['sample_id']}")
        seen.add(r["sample_id"])
        if r["polarity"] not in {"positive", "negative"}:
            raise ValueError("Resolve alternating/missing polarity before training")
        group = (r["study_id"], r["subject_id"])
        feature_path = Path(r["encoded_path"])
        if not feature_path.is_absolute():
            feature_path = Path(path).resolve().parent / feature_path
        r["encoded_path"] = str(feature_path.resolve())
        if r["encoded_path"] in paths:
            raise ValueError(f"Repeated encoded_path: {r['encoded_path']}; resolve duplicate records")
        paths[r["encoded_path"]] = r["sample_id"]
        if require_splits:
            if r["split"] not in set(allowed_splits):
                raise ValueError(f"split must be one of {sorted(allowed_splits)}")
            if group in groups and groups[group] != r["split"]:
                raise ValueError(f"Subject leakage across splits: {group}")
            groups[group] = r["split"]
    if require_splits and {r["split"] for r in rows} != set(allowed_splits):
        raise ValueError(f"Explicit nonempty splits are required: {sorted(allowed_splits)}")
    return rows


def split_manifest(source, output, by="subject", seed=42, val_fraction=.15, test_fraction=.15):
    if min(val_fraction, test_fraction) <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Invalid validation/test fractions")
    rows = read_manifest(source, require_splits=False)
    groups = [r["study_id"] if by == "study" else f"{r['study_id']}::{r['subject_id']}" for r in rows]
    if len(set(groups)) < 5:
        raise ValueError("Need at least 5 independent split groups")
    indices = np.arange(len(rows))
    trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction,
                                          random_state=seed).split(indices, groups=groups))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=val_fraction/(1-test_fraction),
                                 random_state=seed+1).split(trainval, groups=np.asarray(groups)[trainval]))
    for split, ix in [("train", trainval[a]), ("val", trainval[b]), ("test", test)]:
        for i in ix:
            rows[i]["split"] = split
    write_csv(output, rows)
    read_manifest(output)
    return {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}


def read_xlsx(path, schema):
    """Match headers, never trust worksheet/column position. Preserve W,C,B blocks."""
    wanted = {}
    for i, r in enumerate(schema["rows"]):
        for channel, suffix in enumerate(("weights", "centers", "sigmas")):
            wanted[f"{r['pathway']}_{r['compound']}_{suffix}"] = (i, channel)
    n = schema["n_components"]
    result = np.full((len(schema["rows"]), 3, n), np.nan, dtype=np.float32)
    seen = set()
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in wb:
            it = sheet.iter_rows(values_only=True)
            header = next(it, ())
            selected = [(j, str(h)) for j, h in enumerate(header) if h is not None]
            if not selected:
                continue
            unknown = [h for _, h in selected if h not in wanted]
            if unknown:
                raise ValueError(f"Unexpected feature headers in {sheet.title}: {unknown[:3]}")
            values = list(it)
            # Formatting-only trailing rows are allowed.
            while values and all(v is None for v in values[-1]):
                values.pop()
            if len(values) != n:
                raise ValueError(f"{sheet.title}: expected {n} RBF rows, got {len(values)}")
            for j, h in selected:
                if h in seen:
                    raise ValueError(f"Duplicate feature header {h}")
                seen.add(h)
                i, c = wanted[h]
                result[i, c] = [np.nan if j >= len(row) or row[j] is None else float(row[j]) for row in values]
    finally:
        wb.close()
    if seen != set(wanted):
        raise ValueError(f"Missing {len(set(wanted)-seen)} feature columns")
    return result.reshape(len(schema["rows"]), 3*n)


def collapse_groups(x, schema):
    if x.shape != (len(schema["rows"]), 3*schema["n_components"]):
        raise ValueError(f"Unexpected matrix shape {x.shape}")
    if np.isinf(x).any():
        raise ValueError("Infinite RBF values")
    values, valid = [], []
    for group in schema["groups"]:
        block = x[group["rows"]]
        # Missing one of the purported aliases is a schema/encoding discrepancy.
        if not np.allclose(block, block[:1], rtol=1e-5, atol=1e-6, equal_nan=True):
            raise ValueError(f"Same-window aliases disagree: {group['compounds']}; check encoder version")
        observed = bool(np.isfinite(block[0]).all())
        values.append(block[0] if observed else np.zeros(x.shape[-1], np.float32))
        valid.append(observed)
    if not any(valid):
        raise ValueError("All features are missing")
    return np.asarray(values, np.float32), np.asarray(valid, bool)


def read_encoded(path, schema):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return collapse_groups(read_xlsx(path, schema), schema)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if str(z["schema_id"].item()) != schema["schema_id"]:
                raise ValueError("NPZ schema_id mismatch")
            if str(z["layout"].item()) != schema["feature_layout"]:
                raise ValueError("NPZ feature layout mismatch")
            return collapse_groups(np.asarray(z["x"], np.float32), schema)
    raise ValueError("Use encoder XLSX or schema-tagged NPZ (see README); arbitrary NPY order is not assumed")


def prepare(manifest, schema, output, allowed_splits=("train", "val", "test")):
    output = Path(output)
    if (output / "dataset.json").exists():
        raise FileExistsError("Dataset already exists; choose a new output directory")
    rows = read_manifest(manifest, allowed_splits=allowed_splits)
    (output / "cache").mkdir(parents=True, exist_ok=True)
    prepared, errors = [], []
    for i, r in enumerate(rows):
        try:
            x, valid = read_encoded(r["encoded_path"], schema)
            name = fingerprint(r["sample_id"])[:24] + ".npz"
            np.savez(output / "cache" / name, x=x, valid=valid)
            prepared.append({**r, "cache": f"cache/{name}"})
        except Exception as exc:
            errors.append({"sample_id": r["sample_id"], "error": str(exc)})
        if (i+1) % 100 == 0:
            print(f"Prepared {i+1}/{len(rows)}", flush=True)
    save_json(output / "prepare_report.json", {"ok": len(prepared), "failed": errors})
    if errors:
        raise ValueError(f"{len(errors)} invalid files; see prepare_report.json. No training dataset published.")
    info = {"version": 1, "schema": schema, "records": prepared}
    info["dataset_id"] = fingerprint(info)
    save_json(output / "dataset.json", info)
    return {"samples": len(prepared), "signals": len(schema["groups"]), "pathways": len(schema["pathways"])}


def transform_rbf(x):
    x = np.asarray(x, np.float64).copy()
    k = x.shape[-1] // 3
    x[..., :k] = np.sign(x[..., :k]) * np.log1p(np.abs(x[..., :k]))
    x[..., k:2*k] /= 1800.0
    x[..., 2*k:] /= 60.0
    return x


def observation_mask(x, parsed, mode="parsed"):
    """Choose usable input windows from the original RBF weights before normalizing."""
    if mode == "parsed":
        return parsed
    if mode == "nonzero_w":
        return parsed & np.any(x[..., :x.shape[-1] // 3] != 0, axis=-1)
    raise ValueError(f"Unknown window observation mode: {mode}")


def fit_normalizer(root, info, observation_mode="parsed"):
    shape = (len(info["schema"]["groups"]), 3*info["schema"]["n_components"])
    total, squares, count = np.zeros(shape), np.zeros(shape), np.zeros((shape[0], 1))
    for r in info["records"]:
        if r["split"] != "train":
            continue
        with np.load(Path(root) / r["cache"], allow_pickle=False) as z:
            raw = z["x"]
            valid = observation_mask(raw, z["valid"], observation_mode)[:, None]
            x = transform_rbf(raw)
        total += np.where(valid, x, 0)
        squares += np.where(valid, x*x, 0)
        count += valid
    mean = total / np.maximum(count, 1)
    std = np.sqrt(np.maximum(squares / np.maximum(count, 1) - mean*mean, 0))
    # Constant features should not amplify tiny numerical variation.
    std[std < 1e-3] = 1.0
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "count": count}


class EncodedDataset(Dataset):
    def __init__(self, root, info, split, norm, classes=None, labeled_only=False, observation_mode="parsed"):
        self.root, self.norm, self.classes = Path(root), norm, classes or {}
        self.observation_mode = observation_mode
        self.records = [r for r in info["records"] if r["split"] == split and (r["label"] or not labeled_only)]
        if not self.records:
            raise ValueError(f"No {'labeled ' if labeled_only else ''}samples in {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        with np.load(self.root / r["cache"], allow_pickle=False) as z:
            raw = z["x"]
            valid = observation_mask(raw, z["valid"], self.observation_mode)
            x = ((transform_rbf(raw) - self.norm["mean"]) / self.norm["std"]).astype(np.float32)
        x[~valid] = 0
        return {"x": torch.from_numpy(x), "valid": torch.from_numpy(valid),
                "polarity": int(r["polarity"] == "positive"),
                "label": self.classes.get(r["label"], -1), "sample_id": r["sample_id"]}
