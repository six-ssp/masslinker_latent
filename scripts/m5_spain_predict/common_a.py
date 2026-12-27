"""Trusted paths, preflight, technical-only feature loader for private Phase A."""
import os
import sys
import hashlib
import json
import re
from pathlib import Path

if not __debug__:
    raise RuntimeError("Phase A requires assertions")

import numpy as np

ENG = Path(__file__).resolve().parent
ROOT = next(p for p in ENG.parents if (p / "masslinker_latent/fm/evaluation/lung_release.py").is_file())
R = ROOT / "reports"
P = R / "phase0_baseline_20261226"
D = P / "m5_spain_v1"
METHODS = ("POLAR", "APOLAR", "HILIC")
sys.path.insert(0, str(ROOT))
LUNG = P / "m4_freeze_v1/lung/release"
LUNG_PIN = "6c94533ffa86484e59148b010427c782164f43dce562ba3b97bae00b9226920e"
RAG = D / "rag/denied.json"
RAG_PIN = "1cc34a1cf59213274bda9705421d6fe4ed1947370a8d94e8663d7a5d177df969"
FEATURES = ("x", "weak", "valid", "hits", "strong", "seen", "high",
            "scans", "coverage", "raw_hits", "raw_strong", "area")


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        if re.search(r"(?:^|[/_.-])outcomes?(?:[/_.-]|$)", path, re.I):
            raise PermissionError("Sealed outcome access blocked")
    if event == "socket.connect":
        raise PermissionError("Offline phase")


def lockdown():
    """Install the irreversible audit hook in Phase A processes only."""
    sys.addaudithook(guard)
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    for lib in ("MKL", "BLIS", "OMP", "OPENBLAS", "NUMEXPR", "VECLIB"):
        os.environ[lib + "_NUM_THREADS"] = "1"


def sha(path):
    path = Path(path)
    assert path.is_file() and not path.is_symlink()
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def pin(path, expected):
    if not re.fullmatch("[a-f0-9]{64}", expected) or sha(path) != expected:
        raise ValueError("Artifact check failed: " + Path(path).name)
    return path


def load(path, expected=None):
    if expected:
        pin(path, expected)
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def preflight():
    gate = load(LUNG / "manifest.json", LUNG_PIN)
    assert gate["format"] == "lung-a0-v1"
    assert set(gate["files"]) == {"gate.pt", "settings.json", "intensity.npz", "gate_reader.py"}
    assert {p.name for p in LUNG.iterdir()} == set(gate["files"]) | {"manifest.json"}
    for base, names in ((LUNG, gate["files"]), (ROOT, gate["build_dependencies"])):
        for name, value in names.items():
            pin(base / name, value)
    cfg = load(LUNG / "settings.json")
    assert cfg["primary"] == [151, 63, 40] and cfg["auxiliary"] == [17, 255]
    assert cfg["seed_sequence"] == [962261, 0, 0] and cfg["references"] == 10
    assert cfg["threshold"] == 0 and cfg["weight"] == [.5, .5] and cfg["repeats"] == 20
    assert cfg["pe_step"] == 32 and cfg["mask"] == 1659
    assert abs(cfg["c_b"] + .15) < 1.e-12
    assert abs(cfg["sd_source_g"] - .9314) < 1.e-4 and abs(cfg["sd_source_b"] - .8911) < 1.e-4
    assert "37843028" in load(RAG, RAG_PIN)["extra"]["pmids"]
    return cfg


def population(roster_path):
    doc = load(roster_path)
    assert set(doc) == set(METHODS)
    all_keys = []
    for name in METHODS:
        block = doc[name]
        assert set(block) == {"baseline", "followup"}
        for key in ("baseline", "followup"):
            items = block[key]
            assert isinstance(items, list)
            assert len(items) >= (20 if key == "baseline" else 1)
            block[key] = sorted(items)
            all_keys.extend(block[key])
    assert all(isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k) for k in all_keys)
    assert len(set(all_keys)) == len(all_keys)
    return doc, all_keys


def front_file(base, key):
    assert re.fullmatch("[0-9a-f]{64}", key)
    path = base / key / "front.npz"
    assert path.resolve(strict=True) == path and path.is_file()
    return path


def feature(base, key, digest):
    with np.load(pin(front_file(base, key), digest), allow_pickle=False) as z:
        assert not set(z.files).intersection({"label", "labels", "y", "outcome", "diagnosis"})
        assert str(z["sha"].item()) == key and str(z["mode"].item()) == "positive"
        row = {field: z[field] for field in FEATURES}
    assert row["x"].shape == (1828, 60) and np.isfinite(row["x"]).all()
    assert row["area"].shape == (8192,) and np.isfinite(row["area"]).all()
    assert (row["area"] >= 0).all() and row["area"].any()
    for k in ("valid", "seen", "high", "weak", "coverage"):
        assert row[k].shape == (1828,) and row[k].dtype == bool
    assert row["valid"].all() and row["coverage"].any() and row["scans"].item() > 0
    assert np.all(row["hits"] >= row["strong"]) and np.all(row["strong"] >= 0)
    np.testing.assert_array_equal(row["seen"], row["hits"] > 0)
    np.testing.assert_array_equal(row["high"], row["strong"] > 0)
    np.testing.assert_array_equal(row["weak"], row["seen"] & ~row["high"])
    return row
