"""Terminal scoring for the pre-registered M5 amendment. No fitting or generation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masslinker_latent.fm.evaluation import spain_statistics as stats
from masslinker_latent.fm.evaluation.spain_intake import (
    PANELS, RAG, digest, pin, put, require,
)

LUNG = "6c94533ffa86484e59148b010427c782164f43dce562ba3b97bae00b9226920e"
LORA = "97d11f3d2eb0dce671d99842e54be29ce01367b6c3eaf3afb14ed3468d838eb5"


def load(path):
    return json.loads(path.read_bytes())


def validated_files(folder, receipt, pin_value, names):
    pin(folder/receipt, pin_value)
    data = load(folder/receipt)
    require(set(data["files"]) == set(names), "unexpected sealed file set")
    for name in names:
        pin(folder/name, data["files"][name])
    return data


def time_value(value):
    if value is None:
        return None
    t = datetime.fromisoformat(value)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def preflight(root, pins):
    private, a, b = root/"private", root/"phase_a", root/"phase_b"
    pin(private/"intake.json", pins["intake"])
    pin(private/"physical.json", pins["physical"])
    pin(root/"rag/denied.json", RAG)
    pin(root.parent/"m4_freeze_v1/lung/release/manifest.json", LUNG)
    pin(root.parent/"m4_freeze_v1/release_qwen/manifest.json", LORA)
    intake = load(private/"intake.json")
    require(intake["minimum_passed"] and intake["rag"] == RAG, "intake gate")
    # Do not hash the outcome file here. Its bytes are read exactly once below.
    for name in ("roster.json", "inputs.json"):
        pin(private/name, intake["pins"][name])
    roster, inputs = load(private/"roster.json"), load(private/"inputs.json")
    phase_a = validated_files(a, "receipt.json", pins["a"],
                              ["cards.jsonl", "input_lock.json"] + [p+".npz" for p in PANELS])
    lock = load(a/"input_lock.json")
    require(lock["roster"] == intake["pins"]["roster.json"] and
            phase_a["lung"] == lock["lung"] == LUNG and
            phase_a["rag"] == lock["rag"] == RAG and
            phase_a["evidence"]["excluded_pmid_hits"] == 0, "unbound Phase A")
    require(set(lock["front"]) == set(inputs), "changed feature set")
    for key, expected in lock["front"].items():
        pin(private/"front"/key/"front.npz", expected)
    for name, expected in lock["code"].items():
        pin(ROOT/"scripts/m5_spain_predict"/name, expected)

    n = len(roster["POLAR"]["baseline"])
    size = n * len(stats.ARMS)
    names = ["decisions.jsonl", "audit.json", "plan.json"]
    names += [f"batches/{i:06}.json" for i in range(0, size, 44)]
    phase_b = validated_files(b, "sealed.json", pins["b"], names)
    plan = load(b/"plan.json")
    require(phase_b["phase_a"] == pins["a"] == plan["phase_a"]
            and plan["release"] == LORA and plan["policy"] == RAG
            and phase_b["cards"] == n and phase_b["outputs"] == size,
            "unbound Phase B")
    pin(ROOT/"scripts/m5_spain_qwen.py", plan["script"])
    audit = load(b/"audit.json")
    require(audit["forbidden_input"] == 0, "excluded article in prompts")
    decisions = [json.loads(s) for s in (b/"decisions.jsonl").read_bytes().splitlines()]
    require(len(decisions) == size, "wrong response count")
    by_arm = {arm: [r for r in decisions if r["arm"] == arm] for arm in stats.ARMS}
    for rows in by_arm.values():
        require([r["key"] for r in rows] == roster["POLAR"]["baseline"], "wrong card order")
        for row in rows:
            require(type(row["verified"]) is bool and type(row["accepted"]) is bool
                    and row["call"] in (None, 0, 1)
                    and (row["score"] is None or np.isfinite(float(row["score"]))), "bad response type")
    panels = {}
    for panel in PANELS:
        with np.load(a/(panel+".npz"), allow_pickle=False) as z:
            arrays = dict(z)
        for prefix, group in (("", "baseline"), ("post_", "followup")):
            keys = roster[panel][group]
            require(arrays[prefix+"keys"].tolist() == keys, "wrong model order")
            stats._margins(arrays, prefix, len(keys))
        if panel == "POLAR":
            for j in range(3):
                stats._margins(arrays, f"swap{j}_", n, with_ml=False)
        acquisition = [time_value(inputs[k]["timestamp"]) for k in arrays["keys"]]
        panels[panel] = dict(arrays=arrays, acquisition=acquisition,
                             qwen=by_arm if panel == "POLAR" else None)
    return panels, intake["pins"]["outcomes_sealed.json"]


def once(private, expected, preflight_hash):
    path = private/"outcomes_sealed.json"
    require(stat.S_ISREG(path.lstat().st_mode) and path.stat().st_nlink == 1 and
            stat.S_IMODE(path.stat().st_mode) == 0, "outcome seal invalid")
    put(private/"unseal_once.json", dict(preflight=preflight_hash,
                                        utc=datetime.now(timezone.utc).isoformat()))
    path.chmod(0o400)
    try:
        with path.open("rb") as f:
            data = f.read()
    finally:
        path.chmod(0)
    require(hashlib.sha256(data).hexdigest() == expected, "outcome digest mismatch")
    return json.loads(data)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    for stage in ("intake", "physical", "a", "b"):
        parser.add_argument("--"+stage, required=True)
    parser.add_argument("--unseal", help="SHA-256 printed by validation-only pass")
    args = parser.parse_args()
    pins = {k: getattr(args, k) for k in ("intake", "physical", "a", "b")}
    pins.update(statistics=digest(stats.__file__), driver=digest(__file__))
    root = args.root.resolve(strict=True)
    private = root/"private"
    prepared = private/"preflight.json"
    panels, expected = preflight(root, pins)
    if not args.unseal:
        print("preflight", put(prepared, pins))
        return
    pin(prepared, args.unseal)
    require(load(prepared) == pins and not (private/"metrics.json").exists(), "changed preflight")
    labels = once(private, expected, args.unseal)
    require(set(labels) == set(PANELS), "endpoint mismatch")
    summary = {}
    for name, kwargs in panels.items():
        keys = kwargs["arrays"]["keys"]
        require(set(keys) == set(labels[name]), "baseline mismatch")
        y = np.array([labels[name][k] for k in keys])
        summary[name] = stats.score_panel(name, y, **kwargs)
    print("summary", put(private/"metrics.json", summary))


if __name__ == "__main__":
    main()
