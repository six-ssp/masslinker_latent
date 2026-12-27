"""End-to-end synthetic ceremony. No real model, data or external paths."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from masslinker_latent.llm.protocol import ARMS


def test_mock_three_stage_one_read(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    d, f = tmp_path/"run", tmp_path/"m4_freeze_v1"
    a, b, p = d/"phase_a", d/"phase_b", d/"private"

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return hashfile(path)

    def hashfile(path):
        return sha256(path.read_bytes()).hexdigest()

    def key(label):
        return sha256(label.encode()).hexdigest()

    lung = write(f/"lung/release/manifest.json", "lung")
    adapter = write(f/"release_qwen/manifest.json", "adapter")
    rag = write(d/"rag/denied.json", "forbidden")
    roster, y, inputs, front = {}, {}, {}, {}
    rng = np.random.default_rng(6)
    for panel in ("POLAR", "APOLAR", "HILIC"):
        ids = sorted(key(f"{panel}_{i}") for i in range(30))
        roster[panel] = dict(baseline=ids[:20], followup=ids[20:])
        for k in ids:
            inputs[k] = dict(timestamp=None)
            front[k] = write(p/"front"/k/"front.npz", "synthetic")
        y[panel] = {k: j % 2 for j, k in enumerate(ids[:20])}
        arrays = dict(keys=np.array(ids[:20]), post_keys=np.array(ids[20:]))
        for prefix in ("", "post_", "swap0_", "swap1_", "swap2_"):
            n = 10 if prefix == "post_" else 20
            g = arrays[prefix+"z_g"] = rng.normal(size=n)
            for tag in ("single", "ref5", "ref10"):
                z = arrays[prefix+"z_b_"+tag] = rng.normal(size=n)
                arrays[prefix+"a0_"+tag] = (g+z)*.5
            for tag in ("ml_single", "ml_batch"):
                arrays[prefix+tag] = rng.normal(size=n)
        a.mkdir(exist_ok=True)
        np.savez(a/(panel+".npz"), **arrays)
    private = p/"outcomes_sealed.json"
    pins = {name: write(p/name, obj) for name, obj in (
        ("roster.json", roster), ("inputs.json", inputs), (private.name, y))}
    private.chmod(0)
    intake = write(p/"intake.json", dict(pins=pins, minimum_passed=True, rag=rag))
    qc = write(p/"physical.json", "test")
    write(a/"input_lock.json", dict(front=front, roster=pins["roster.json"], code={}, lung=lung, rag=rag))
    write(a/"cards.jsonl", "mock")
    pa = write(a/"receipt.json", dict(files={x.name: hashfile(x) for x in a.iterdir()},
                                      lung=lung, rag=rag, evidence=dict(excluded_pmid_hits=0)))
    write(b/"plan.json", dict(phase_a=pa, release=adapter, policy=rag,
                              script=hashfile(root/"scripts/m5_spain_qwen.py")))
    write(b/"audit.json", dict(forbidden_input=0))
    for start in range(0, 100, 44):
        write(b/f"batches/{start:06}.json", "mock")
    with (b/"decisions.jsonl").open("w") as out:
        for arm in ARMS:
            for k in roster["POLAR"]["baseline"]:
                print(json.dumps(dict(arm=arm, key=k, call=0, score=-.6,
                                      accepted=True, verified=True)), file=out)
    files = {str(x.relative_to(b)): hashfile(x) for x in b.rglob("*") if x.is_file()}
    pb = write(b/"sealed.json", dict(phase_a=pa, files=files, cards=20, outputs=100))
    import scripts.m5_spain_unseal as scoring
    monkeypatch.setattr(scoring, 'LUNG', lung)
    monkeypatch.setattr(scoring, 'LORA', adapter)
    monkeypatch.setattr(scoring, 'RAG', rag)
    argv = ["--root", str(d), "--intake", intake, "--physical", qc, "--a", pa, "--b", pb]
    monkeypatch.setattr(sys, 'argv', ['synthetic', *argv])
    scoring.main()
    assert not (p/"unseal_once.json").exists()
    sys.argv += ["--unseal", hashfile(p/"preflight.json")]
    scoring.main()
    result = json.loads((p/"metrics.json").read_bytes())
    assert set(result) == set(roster)
    assert private.stat().st_mode & 0o777 == 0
    from scripts.m5_spain_tables import render
    doc = render(result)
    assert not any(k in doc for k in inputs)
    assert result["POLAR"]["models"]["z_g"]["n"] == 20
    try:
        scoring.main()
    except ValueError:
        pass
    else:
        raise AssertionError("second score")
