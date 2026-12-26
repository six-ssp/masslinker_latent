#!/usr/bin/env python3
"""训练吞吐与峰值显存基准: batch 8/16/32 实测。

对每个 batch 配置跑固定步数前向+反向, 记录 samples/s 与峰值 CUDA 显存。
"""
import json
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masslinker_latent.data import EncodedDataset  # noqa: E402
from masslinker_latent.model import ModelConfig, PathwayLatentModel, masked_loss, sample_mask  # noqa: E402
from masslinker_latent.train import device_and_amp, load_info  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data" / "prepared_pilot")
STEPS = 20
BATCHES = [8, 16, 32]


def bench(bs, grad_accum=1, amp_precision="bf16"):
    info = load_info(Path(DATA))
    device, amp, scaler, prec = device_and_amp({"device": "cuda", "precision": amp_precision})
    torch.manual_seed(0)
    model = PathwayLatentModel(info["schema"], ModelConfig(dim=256, heads=8, latent_tokens=32,
                                                           pathway_layers=2, latent_layers=2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ds = EncodedDataset(Path(DATA), info, "train", {"mean": torch.zeros(1), "std": torch.ones(1)})
    # 归一化器形状不符时直接用单位归一化 → 只为吞吐, 不为收敛
    norm = {"mean": torch.zeros(len(info["schema"]["groups"]), 60), "std": torch.ones(len(info["schema"]["groups"]), 60)}
    ds = EncodedDataset(Path(DATA), info, "train", {"mean": norm["mean"].numpy(), "std": norm["std"].numpy()})
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0)
    gen = torch.Generator(device=device).manual_seed(0)
    it = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    n_samples, t0 = 0, None
    for step in range(STEPS):
        try:
            raw = next(it)
        except StopIteration:
            it = iter(loader)
            raw = next(it)
        x = raw["x"].to(device)
        valid = raw["valid"].to(device)
        pol = raw["polarity"].to(device)
        mask = sample_mask(valid, 0.3, gen)
        t_step = time.perf_counter()
        with amp():
            out = model(x, valid, pol, mask)
            loss, _, _, _ = masked_loss(out["reconstruction"], x, mask)
        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step >= 2:  # 跳过预热
            if t0 is None:
                t0 = time.perf_counter()
            n_samples += bs
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1024**3
    return {"batch": bs, "grad_accum": grad_accum, "precision": prec,
            "samples_per_s": n_samples / dt, "steps_measured": STEPS - 3,
            "peak_cuda_gb": peak}


def main():
    results = []
    for bs in BATCHES:
        r = bench(bs)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
    out = ROOT / "runs" / "audit" / "throughput_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
