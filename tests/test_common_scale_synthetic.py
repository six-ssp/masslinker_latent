"""Exercise the comparison using only freshly generated spectra and weights."""
import json
import sys

from conftest import synthetic_data
from masslinker_latent.train import train
from scripts import eval_common_scale


def test_export_all_reference_metrics(tmp_path, schema, monkeypatch):
    data = tmp_path / "data"
    synthetic_data(data, schema)
    cfg = dict(model=dict(dim=32, heads=4, latent_tokens=4, pathway_layers=1, latent_layers=0, dropout=0),
               epochs=1, batch_size=4, lr=.003, warmup_epochs=0, num_workers=0,
               precision="fp32", device="cpu", cpu_threads=2, seed=42)
    best = train(data, cfg, tmp_path / "pretrain")
    output = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", [
        "eval_common_scale", "--device", "cpu", "--l0-data", str(data),
        "--reference-out", str(tmp_path / "reference.npz"), "--output", str(output),
        "--checkpoints", f"{best}=first", f"{best}=repeat",
    ])
    eval_common_scale.main()
    result = json.loads(output.read_text())
    assert result["val_record_count"] == 4
    strata = result["models"]["first"]["per_stratum"]
    assert strata == result["models"]["repeat"]["per_stratum"]
    assert set(strata) == {f"nonzero_raw/{block}/synthetic/positive" for block in "WCB"}
    for row in strata.values():
        assert row["n_elements"] > 0
        assert {"model_mse", "zero_baseline_mse", "mean_baseline_mse",
                "relative_to_reference_mean", "relative_to_zero"} <= row.keys()
