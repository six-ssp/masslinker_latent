#!/usr/bin/env python3
"""跨归一化器可比的共同变换空间评估(transform_rbf 空间)。

修正点(相对旧 --common-scale):
- 旧实现的分母 sum(x_phys**2) 是"预测零"基线, 不是训练均值基线 → 现明确命名为
  zero_baseline_mse / relative_to_zero;
- 新增固定参考均值基线: 用 L0 训练集(仅 train)按 信号组×W/C/B分量 计算均值,
  所有模型共用: mean_baseline_mse = mean((target - ref_mean)**2),
  relative_to_reference_mean = model_mse / mean_baseline_mse;
- 所有模型: 同一验证记录、同一次序、同一遮挡(多个固定种子)、同一有效元素集,
  以断言核对;
- 分层: 原始零组/非零组 × W/C/B × 研究 × 极性; 分母近零返回 null;
- 空间命名: transform_rbf(W 经 sign*log1p|·|, C/1800, B/60), 不声称原始物理单位;
  逆归一化仅去除各模型自身的 per-feature 标准化。
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masslinker_latent.data import EncodedDataset, transform_rbf  # noqa: E402
from masslinker_latent.model import ModelConfig, PathwayLatentModel, sample_mask  # noqa: E402
from masslinker_latent.train import device_and_amp, load_checkpoint, load_info  # noqa: E402

MASK_SEEDS = (0, 1, 2)
EPS = 1e-12


def sha_of_list(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


def build_reference(L0_root):
    """L0 train 集 per (group, component) 参考均值, transform_rbf 空间。"""
    info = load_info(Path(L0_root))
    recs = [r for r in info["records"] if r["split"] == "train"]
    n_groups = len(info["schema"]["groups"])
    total = np.zeros((n_groups, 3*info['schema']['n_components']))
    count = np.zeros((n_groups, 1))
    for r in recs:
        with np.load(Path(L0_root) / r["cache"], allow_pickle=False) as z:
            x, valid = transform_rbf(z["x"]), z["valid"][:, None]
        total += np.where(valid, x, 0)
        count += valid
    ref = total / np.maximum(count, 1)
    prov = {"dataset_root": str(L0_root), "dataset_id": info["dataset_id"], "split": "train",
            "n_records": len(recs),
            "sample_id_sha": sha_of_list([r["sample_id"] for r in recs]),
            "method": "per (signal group, W/C/B component) mean of transform_rbf(x) over L0 train records"}
    return ref.astype(np.float32), prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l0-data", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True, help="path=name ...")
    ap.add_argument("--reference-out", default="runs/audit/reference_train_mean_L0.npz")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args()

    device, amp, _, _ = device_and_amp({"device": args.device, "precision": "bf16"})
    ref, ref_prov = build_reference(args.l0_data)
    Path(args.reference_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.reference_out, ref_mean=ref)
    Path(args.reference_out).with_suffix(".json").write_text(json.dumps(ref_prov, indent=2))
    print(f"参考均值: L0 train {ref_prov['n_records']} 条, sha={ref_prov['sample_id_sha']}")

    info0 = load_info(Path(args.l0_data))
    val_recs = [r for r in info0["records"] if r["split"] == "val"]
    print(f"公共验证: {len(val_recs)} 条 (固定次序 = dataset.json)")

    # 预取验证记录原始数据(所有模型共享, 只取一次)
    raw_cache, ids = [], []
    for r in val_recs:
        with np.load(Path(args.l0_data) / r["cache"], allow_pickle=False) as z:
            raw_cache.append((z["x"].copy(), z["valid"].copy()))
        ids.append(r)
    study = np.array([r["study_id"] for r in ids])
    pol = np.array([r["polarity"] for r in ids])

    masks_ref = None
    results = {}
    for spec in args.checkpoints:
        path, name = spec.split("=", 1)
        ckpt = load_checkpoint(path)
        if ckpt['schema_id'] != info0['schema']['schema_id']:
            raise ValueError('Checkpoint schema differs from evaluation feature ordering')
        norm = ckpt["normalizer"]
        mean = torch.as_tensor(norm["mean"], device=device)
        std = torch.as_tensor(norm["std"], device=device)
        model = PathwayLatentModel(ckpt["schema"], ModelConfig(**ckpt["model_config"])).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        # 所有模型直接评估同一 L0 raw_cache；此处不声称校验 checkpoint 原训练划分。
        acc = {g: {b: {st: {po: np.zeros(4) for po in ("positive", "negative")}
                       for st in sorted(set(study))} for b in "WCB"}
               for g in ("nonzero_raw", "zero_raw")}
        masks_this = []
        with torch.no_grad():
            for ms in MASK_SEEDS:
                gen = torch.Generator(device=device).manual_seed(ms)
                for (x_raw, valid_np), r in zip(raw_cache, ids):
                    x_t = transform_rbf(x_raw)
                    xn = ((x_t - norm["mean"]) / norm["std"]).astype(np.float32)
                    valid = torch.from_numpy(valid_np).to(device).unsqueeze(0)
                    x = torch.from_numpy(xn).to(device).unsqueeze(0)
                    mask = sample_mask(valid, 0.3, gen)
                    masks_this.append(mask.cpu())
                    pol_t = torch.tensor([int(r["polarity"] == "positive")], device=device)
                    out = model(x, valid, pol_t, mask)
                    pred = out["reconstruction"]
                    # 逆归一化回 transform_rbf 空间
                    pred_t = (pred * std + mean)[0].cpu().numpy()
                    x_phys = x_t
                    se = (pred_t - x_phys) ** 2          # [G,60]
                    zb = x_phys ** 2
                    mb = (x_phys - ref) ** 2
                    m = mask[0].cpu().numpy()
                    zero_groups = (x_raw == 0).all(-1)
                    r_study, r_pol = r["study_id"], r["polarity"]
                    for gname, gsel in (("nonzero_raw", ~zero_groups), ("zero_raw", zero_groups)):
                        sel = m & gsel
                        if not sel.any():
                            continue
                        for bi, bsl in enumerate((slice(0, 20), slice(20, 40), slice(40, 60))):
                            key = "WCB"[bi]
                            sv = se[:, bsl][sel]; zv = zb[:, bsl][sel]; bv = mb[:, bsl][sel]
                            acc[gname][key][r_study][r_pol] += np.array([sv.sum(), zv.sum(), bv.sum(), sv.size])
        if masks_ref is None:
            masks_ref = masks_this
        else:
            assert len(masks_ref) == len(masks_this)
            for a, b in zip(masks_ref, masks_this):
                assert torch.equal(a, b), "遮挡位置在不同模型间不一致!"
        results[name] = {"transfer_space": "transform_rbf(共同变换空间; 逆归一化仅去除各模型自身 per-feature 标准化)",
                         "mask_seeds": list(MASK_SEEDS),
                         "per_stratum": {}}
        for g in acc:
            for b in "WCB":
                for st in acc[g][b]:
                    for po in acc[g][b][st]:
                        s_, z_, mm_, n_ = acc[g][b][st][po] / len(MASK_SEEDS)
                        denom = mm_ / max(n_, 1)
                        if n_ < 1:
                            continue
                        results[name]["per_stratum"][f"{g}/{b}/{st}/{po}"] = {
                            "model_mse": s_ / max(n_, 1),
                            "zero_baseline_mse": z_ / max(n_, 1),
                            "mean_baseline_mse": mm_ / max(n_, 1),
                            "relative_to_reference_mean": (s_ / max(n_, 1)) / denom if denom > EPS else None,
                            "relative_to_zero": (s_ / max(n_, 1)) / (z_ / max(n_, 1)) if z_ / max(n_, 1) > EPS else None,
                            "n_elements": int(n_),
                            "denominator_note": "分母≈0, relative 置 null" if denom <= EPS else None}
        print(f"[{name}] 完成")
    out = {"reference": ref_prov, "val_record_count": len(val_recs),
           "val_sample_id_sha": sha_of_list([r["sample_id"] for r in val_recs]),
           "assertions": "验证记录次序/遮挡位置/有效元素跨模型一致(断言通过)",
           "models": results}
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"→ {args.output}")
    # 摘要表
    print(f"\n{'模型':<12}{'组/块':<18}{'model_mse':>10}{'rel_ref':>9}{'rel_zero':>9}")
    for name, r in results.items():
        for k, v in r["per_stratum"].items():
            if k.startswith("nonzero"):
                print(f"{name:<12}{k:<18}{v['model_mse']:>10.4f}"
                      f"{(v['relative_to_reference_mean'] or 0):>9.3f}{(v['relative_to_zero'] or 0):>9.3f}")


if __name__ == "__main__":
    main()
