#!/usr/bin/env python3
"""上下文依赖检验: 破坏可见样本上下文后, 遮挡重建是否变差。

三个条件(目标值/身份/极性/遮挡位置/有效性完全不变, 只换可见输入值):
A 正常可见输入
B 可见信号值 ← 同研究同极性、不同来源供体的对应值(仅双方有效的信号; 记录覆盖率)
C 可见信号值 ← L0 训练参考均值(transform_rbf 空间, 经本 checkpoint 归一化器)

供体分配用固定打乱种子(0,1,2), 不挑选结果。误差在 transform_rbf 空间按
来源配对汇总, 分 W/C/B × 非零组。解释边界: 变化小只能说明本干预+精度下
未检测到明显上下文利用。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masslinker_latent.data import transform_rbf  # noqa: E402
from masslinker_latent.model import ModelConfig, PathwayLatentModel, sample_mask  # noqa: E402
from masslinker_latent.train import device_and_amp, load_checkpoint, load_info  # noqa: E402
from masslinker_latent.probe_diagnostics import source_key, validate_records, paired_mse_summary
from masslinker_latent.schema import save_json

MASK_SEEDS = (0, 1, 2)
DONOR_SEEDS = (0, 1, 2)


def replace_visible(x, donor, valid, donor_valid, mask):
    replace = ~mask & valid & donor_valid
    result = x.copy()
    result[replace] = donor[replace]
    return result, replace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--checkpoints', nargs='+', required=True, help='path=name ...')
    ap.add_argument('--output', default='runs/audit/context_ablation_v2.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
    ap.add_argument('--bootstrap', type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('Choose a new output; historical results are not overwritten')
    device, amp, _, precision = device_and_amp({'device': args.device, 'precision': args.precision})
    root = Path(args.data)
    info = load_info(root)
    validate_records(info['records'])
    val = [r for r in info["records"] if r["split"] == "val"]
    if not val or args.bootstrap < 1:
        raise ValueError('Nonempty validation set and positive bootstrap count required')
    raw = {}
    for r in val:
        with np.load(root / r["cache"], allow_pickle=False) as z:
            raw[r["sample_id"]] = (z["x"].copy(), z["valid"].copy())
    from scripts.eval_common_scale import build_reference
    ref, reference_provenance = build_reference(root)
    k = info['schema']['n_components']

    results = {}
    reference_masks, donor_assignments = {}, {}
    for spec in args.checkpoints:
        path, name = spec.rsplit('=', 1)
        if name in results:
            raise ValueError('Duplicate checkpoint name')
        ckpt = load_checkpoint(path)
        if ckpt['dataset_id'] != info['dataset_id'] or ckpt['schema_id'] != info['schema']['schema_id']:
            raise ValueError('Context evaluation requires matching checkpoint dataset/schema')
        norm = ckpt["normalizer"]
        model = PathwayLatentModel(ckpt["schema"], ModelConfig(**ckpt["model_config"])).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        mean, std = norm["mean"], norm["std"]

        def forward_with(x_t, valid_np, mask, pol_flag):
            xn = ((x_t - mean) / std).astype(np.float32)
            x = torch.from_numpy(xn).to(device).unsqueeze(0)
            valid = torch.from_numpy(valid_np).to(device).unsqueeze(0)
            pol = torch.tensor([pol_flag], device=device)
            with torch.no_grad(), amp():
                out = model(x, valid, pol, mask)
            return (out["reconstruction"][0].float().cpu().numpy() * std + mean)  # 回 transform 空间

        acc = {c: np.zeros((2, 3, 2)) for c in "ABC"}  # [组, 块, (SSE,元素数)]
        cov_num = cov_den = 0
        per_source = {}
        source_strata = {}
        for ms in MASK_SEEDS:
            for ds in DONOR_SEEDS:
                # Reset for each donor seed: exactly the same masks across donors.
                gen = torch.Generator(device=device).manual_seed(ms)
                rng = np.random.default_rng(1000 + ds)
                # 每个记录选一个供体: 同研究同极性, 不同 subject
                for i, r in enumerate(val):
                    cands = [j for j, o in enumerate(val)
                             if o["study_id"] == r["study_id"] and o["polarity"] == r["polarity"]
                             and o["subject_id"] != r["subject_id"]]
                    j = cands[rng.integers(len(cands))] if cands else None
                    if j is None:
                        raise ValueError(f'No different-source donor for {r["sample_id"]}')
                    x_raw, valid_np = raw[r["sample_id"]]
                    x_t = transform_rbf(x_raw)
                    valid_t = torch.from_numpy(valid_np).to(device).unsqueeze(0)
                    mask = sample_mask(valid_t, 0.3, gen)
                    m_np = mask[0].cpu().numpy()
                    mask_key = (ms, r['sample_id'])
                    if mask_key in reference_masks:
                        np.testing.assert_array_equal(reference_masks[mask_key], m_np)
                    else:
                        reference_masks[mask_key] = m_np.copy()
                    donor_assignments[(ds, r['sample_id'])] = val[j]['sample_id']
                    pol_flag = int(r["polarity"] == "positive")
                    zero_groups = (x_raw == 0).all(-1)
                    visible = m_np == 0  # 未被遮挡
                    # A
                    predA = forward_with(x_t, valid_np, mask, pol_flag)
                    # B: 供体值(仅双方有效)
                    xB = x_t.copy()
                    if j is not None:
                        d_raw, d_valid = raw[val[j]["sample_id"]]
                        d_t = transform_rbf(d_raw)
                        xB, replace = replace_visible(x_t, d_t, valid_np, d_valid, m_np)
                        cov_num += int(replace.sum()); cov_den += int((visible & valid_np).sum())
                    predB = forward_with(xB, valid_np, mask, pol_flag)
                    # C: 参考均值
                    xC = x_t.copy()
                    vis_valid = visible & valid_np
                    xC[vis_valid] = ref[vis_valid]
                    predC = forward_with(xC, valid_np, mask, pol_flag)
                    for cond, pred in (("A", predA), ("B", predB), ("C", predC)):
                        se = (pred - x_t) ** 2
                        for gi, gsel in ((0, ~zero_groups), (1, zero_groups)):
                            sel = m_np.astype(bool) & gsel
                            if not sel.any():
                                continue
                            for bi, bsl in enumerate((slice(0, k), slice(k, 2*k), slice(2*k, 3*k))):
                                acc[cond][gi, bi] += np.array([se[:, bsl][sel].sum(), se[:, bsl][sel].size])
                                stratum = '/'.join([r['study_id'], r['polarity'],
                                                    'nonzero_raw' if gi == 0 else 'zero_raw', 'WCB'[bi]])
                                stats = source_strata.setdefault(stratum, {}).setdefault(source_key(r), np.zeros((3, 2)))
                                stats['ABC'.index(cond)] += [float(se[:, bsl][sel].sum()), se[:, bsl][sel].size]
                        per_source.setdefault(source_key(r), {}).setdefault(cond, []).append(
                            float(se[m_np.astype(bool)].mean()))
        results[name] = {
            'paired_by_stratum': {s: paired_mse_summary(v, args.bootstrap) for s, v in source_strata.items()},
            'source_sse_counts': {s: {key: value.tolist() for key, value in v.items()} for s, v in source_strata.items()},
            "coverage": cov_num / max(cov_den, 1),
            "per_stratum": {c: {"nonzero_raw": {"WCB"[b]: acc[c][0, b, 0] / max(acc[c][0, b, 1], 1)
                                                for b in range(3)},
                                  "zero_raw": {"WCB"[b]: acc[c][1, b, 0] / max(acc[c][1, b, 1], 1)
                                               for b in range(3)}}
                            for c in "ABC"},
            "per_source_mean_mse": {s: {c: float(np.mean(v[c])) for c in "ABC"} for s, v in per_source.items()},
        }
        nz = results[name]["per_stratum"]
        print(f"{name}: 覆盖率={results[name]['coverage']:.3f}  "
              f"A: C={nz['A']['nonzero_raw']['C']:.4f} B={nz['A']['nonzero_raw']['B']:.4f} | "
              f"B(donor): C={nz['B']['nonzero_raw']['C']:.4f} B={nz['B']['nonzero_raw']['B']:.4f} | "
              f"C(refmean): C={nz['C']['nonzero_raw']['C']:.4f} B={nz['C']['nonzero_raw']['B']:.4f}")
    save_json(out, {"version": 2, 'reference': reference_provenance, 'precision': precision,
                               'mask_sha256': hashlib.sha256(b''.join(reference_masks[key].tobytes()
                                                                      for key in sorted(reference_masks))).hexdigest(),
                               'donor_assignments': [{'seed': ds, 'target': sid, 'donor': donor}
                                                     for (ds, sid), donor in sorted(donor_assignments.items())],
                               "mask_seeds": list(MASK_SEEDS), "donor_seeds": list(DONOR_SEEDS),
                               "space": "transform_rbf 共同变换空间",
                               "interpretation_boundary": "供体替换影响小不能确认统计信息来源或排除个体信息；参考均值替换可能改变输入分布。CI 为探索性。",
                               "models": results})
    print(f"→ {out}")


if __name__ == '__main__':
    main()
