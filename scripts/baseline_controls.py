#!/usr/bin/env python3
"""分类对照实验:

1. random-init: 用与预训练 checkpoint 相同架构/归一化器生成随机初始化权重,
   存为可直接 `train --stage probe --init` 使用的检查点 (公平对照: 同划分同协议)。
2. raw-rbf: 原始归一化 RBF 特征 (1828×60 展平) + 逻辑回归, C 在 val 上选, test 只评一次。
3. majority: 训练集多数类基线。

用法:
  python scripts/baseline_controls.py --data data/prepared \
      --reference runs/pretrain/best.pt --output runs/controls
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masslinker_latent.data import EncodedDataset  # noqa: E402
from masslinker_latent.model import ModelConfig, PathwayLatentModel  # noqa: E402
from masslinker_latent.train import class_metrics, load_checkpoint, load_info  # noqa: E402


def make_random_init(info, ref_ckpt, out_path, seed=1234):
    torch.manual_seed(seed)
    model = PathwayLatentModel(info["schema"], ModelConfig(**ref_ckpt["model_config"]))
    saved = {"format_version": 1, "stage": "pretrain", "model": model.state_dict(),
             "head": None, "model_config": model.architecture(),
             "normalizer": ref_ckpt["normalizer"],  # 同一归一化器 → 特征一致, 权重随机
             "schema_id": info["schema"]["schema_id"], "schema": info["schema"],
             "dataset_id": info["dataset_id"], "train_config": {"note": "random-init control"},
             "classes": {}, "majority_class": None, "epoch": 0, "best_score": float("inf"),
             "optimizer": {}, "scaler": {}, "rng": {}}
    torch.save(saved, out_path)
    return out_path


def load_split_matrix(ds):
    xs, ys, sids = [], [], []
    for i in range(len(ds)):
        item = ds[i]
        xs.append(item["x"].flatten().numpy())
        ys.append(item["label"])
        sids.append(item["sample_id"])
    return np.asarray(xs, np.float32), np.asarray(ys), sids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--reference", help="预训练 best.pt (取归一化器与架构); 不给则在本数据集 train 上现拟合归一化器")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    root, outdir = Path(args.data), Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    info = load_info(root)
    if args.reference:
        ref = load_checkpoint(args.reference)
        if ref["dataset_id"] != info["dataset_id"]:
            raise SystemExit("reference checkpoint dataset_id 与数据集不一致")
    else:
        # 无参考模式: 归一化器拟合本数据集 train split (raw-RBF 基线用)
        from masslinker_latent.data import fit_normalizer
        norm_np = fit_normalizer(root, info)
        ref = {"normalizer": {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in norm_np.items()},
               "model_config": None}

    # 1) 随机初始化对照检查点(需要架构, 无参考时跳过)
    if ref.get("model_config"):
        rand_path = make_random_init(info, ref, outdir / "random_init.pt", args.seed)
        print(f"随机初始化检查点 → {rand_path} (用 train --stage probe --init 该文件训练线性头)")

    # 类别映射与数据集
    classes = {}
    for r in info["records"]:
        if r.get("label"):
            classes.setdefault(r["label"], len(classes))
    if len(classes) < 2:
        print("无监督标签, 跳过 raw-rbf 与 majority 对照")
        return
    norm = ref["normalizer"]
    tr = EncodedDataset(root, info, "train", norm, classes, labeled_only=True)
    va = EncodedDataset(root, info, "val", norm, classes, labeled_only=True)
    te = EncodedDataset(root, info, "test", norm, classes, labeled_only=True)

    results = {}
    # 2) majority 基线
    train_labels = [classes[r["label"]] for r in info["records"]
                    if r["split"] == "train" and r.get("label")]
    counts = np.bincount(train_labels, minlength=len(classes))
    maj = int(counts.argmax())
    te_y = np.array([classes[r["label"]] for r in te.records])
    results["majority"] = class_metrics(te_y.tolist(), [maj]*len(te_y), len(classes))
    print("majority(test):", json.dumps(results["majority"]))

    # 3) raw RBF + 逻辑回归 (C 在 val 上选)
    Xtr, ytr, _ = load_split_matrix(tr)
    Xva, yva, _ = load_split_matrix(va)
    Xte, yte, sids_te = load_split_matrix(te)
    print(f"raw-rbf 特征维度: {Xtr.shape}")
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=3000, n_jobs=16)
        clf.fit(Xtr, ytr)
        f1 = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or f1 > best[1]:
            best = (C, f1, clf)
    C, val_f1, clf = best
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    m = class_metrics(yte.tolist(), pred.tolist(), len(classes))
    m["selected_C"] = C
    m["val_macro_f1_at_selection"] = float(val_f1)
    results["raw_rbf_logreg"] = m
    print(f"raw-rbf logreg (C={C} 按 val 选择):", json.dumps(m))
    # 保存与探针同格式的预测概率 + 类别映射, 供来源级统一复算
    inv = {v: k for k, v in classes.items()}
    with open(outdir / "predictions_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "true_label", "predicted_label"]
                   + [f"probability_{inv[i]}" for i in range(len(classes))])
        for sid, y, p, pr in zip(sids_te, yte, pred, proba):
            w.writerow([sid, inv[int(y)], inv[int(p)]] + [float(x) for x in pr])
    (outdir / "class_mapping.json").write_text(json.dumps(
        {**{k: v for k, v in classes.items()}, "note": "label->index, 类别顺序即概率列顺序"}, indent=2))
    (outdir / "controls.json").write_text(json.dumps(results, indent=2))
    print(f"→ {outdir/'controls.json'} + predictions_test.csv + class_mapping.json")


if __name__ == "__main__":
    main()
