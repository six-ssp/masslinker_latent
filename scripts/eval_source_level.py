#!/usr/bin/env python3
"""来源级(受试者级)分类评估。

预固定聚合规则: 同一 subject 的正/负极性预测概率取算术平均, argmax 为来源预测。
保留记录级指标; 另报告来源级 accuracy / balanced accuracy / macro-F1 / 混淆矩阵,
以及按独立来源组重采样的 bootstrap 95% CI (B=2000, seed=20261011)。
模型间比较: 同一批来源上的配对正确性表 (A对B错 / A错B对 / 同对 / 同错) + 精确二项检验。

用法:
  python scripts/eval_source_level.py --study MTBLS7776 --split test \
      --manifest data/manifest_MTBLS7776.csv \
      --predictions runs/probe_MTBLS7776/test/predictions.csv=pretrained_probe \
                    runs/probe_randinit_MTBLS7776/test/predictions.csv=random_init_probe \
                    runs/controls_MTBLS7776/predictions_test.csv=raw_rbf \
      --output runs/source_eval_MTBLS7776
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

B = 2000
BOOT_SEED = 20261011


def read_predictions(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cols = sorted(c for c in rows[0] if c.startswith("probability_"))
    classes = [c.replace("probability_", "") for c in cols]
    out = {}
    for r in rows:
        probs = np.array([float(r[c]) for c in cols])
        out[r["sample_id"]] = {"probs": probs / probs.sum(),
                               "true": r["true_label"], "classes": classes}
    return out, classes


def source_table(preds, manifest_rows):
    """sample_id → subject_id 聚合(概率均值)。"""
    subj_of = {r["sample_id"]: r["subject_id"] for r in manifest_rows}
    agg = {}
    for sid, p in preds.items():
        s = subj_of[sid]
        if s not in agg:
            agg[s] = {"prob_sum": np.zeros_like(p["probs"]), "n": 0, "true": p["true"], "classes": p["classes"]}
        agg[s]["prob_sum"] += p["probs"]
        agg[s]["n"] += 1
        assert agg[s]["true"] == p["true"], f"来源 {s} 两极性真值不一致!"
    for s in agg.values():
        s["probs"] = s["prob_sum"] / s["n"]
        s["pred"] = s["classes"][int(np.argmax(s["probs"]))]
    return agg


def metrics(truth, pred, classes):
    return {"accuracy": float(np.mean([t == p for t, p in zip(truth, pred)])),
            "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, labels=classes, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, pred, labels=classes).tolist(),
            "n_sources": len(truth)}


def bootstrap_ci(agg, classes, key):
    """按来源重采样, 返回 key 指标的 95% CI。"""
    subj = list(agg)
    rng = np.random.default_rng(BOOT_SEED)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(subj), size=len(subj), replace=True)
        t = [agg[subj[i]]["true"] for i in pick]
        p = [agg[subj[i]]["pred"] for i in pick]
        vals.append(metrics(t, p, classes)[key])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--predictions", nargs="+", required=True, help="path=name 多个")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = [r for r in csv.DictReader(open(args.manifest, encoding="utf-8-sig"))
                if r["split"] == args.split]
    train_manifest = [r for r in csv.DictReader(open(args.manifest, encoding="utf-8-sig")) if r["split"] == "train"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    result = {"study": args.study, "split": args.split, "bootstrap_B": B,
              "aggregation": "同一来源正负极性概率算术平均后 argmax (预固定)",
              "models": {}}
    class2idx = None
    aggregated = {}
    for spec in args.predictions:
        path, name = spec.split("=", 1)
        preds, classes = read_predictions(path)
        if class2idx is None:
            class2idx = classes
        assert classes == class2idx, "模型间类别列不一致"
        agg = source_table(preds, manifest)
        aggregated[name] = agg
        truth = [agg[s]["true"] for s in agg]
        pred = [agg[s]["pred"] for s in agg]
        m = metrics(truth, pred, class2idx)
        for key in ("accuracy", "balanced_accuracy", "macro_f1"):
            m[key + "_ci95"] = bootstrap_ci(agg, class2idx, key)
        result["models"][name] = m
        print(f"[{name}] 来源级: acc={m['accuracy']:.3f} (CI {m['accuracy_ci95'][0]:.3f}~{m['accuracy_ci95'][1]:.3f})"
              f" bal={m['balanced_accuracy']:.3f} F1={m['macro_f1']:.3f} n={m['n_sources']}")

    # majority 基线(训练来源多数类)
    from collections import Counter
    maj = Counter(r["label"] for r in train_manifest).most_common(1)[0][0]
    for name, agg in aggregated.items():
        t = [agg[s]["true"] for s in agg]
        p = [maj] * len(t)
        result["models"].setdefault(name, {})["majority_baseline"] = metrics(t, p, class2idx)

    # 配对比较(同一批来源)
    names = list(aggregated)
    result["paired"] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = aggregated[names[i]], aggregated[names[j]]
            common = sorted(set(a) & set(b))
            aw = sum(1 for s in common if a[s]["pred"] == a[s]["true"] and b[s]["pred"] != b[s]["true"])
            bw = sum(1 for s in common if b[s]["pred"] == b[s]["true"] and a[s]["pred"] != a[s]["true"])
            pval = float(binomtest(aw, aw + bw, 0.5).pvalue) if (aw + bw) > 0 else 1.0
            result["paired"][f"{names[i]}_vs_{names[j]}"] = {
                "n_common_sources": len(common),
                "a_correct_b_wrong": aw, "b_correct_a_wrong": bw,
                "both_correct": sum(1 for s in common if a[s]["pred"] == a[s]["true"] and b[s]["pred"] == b[s]["true"]),
                "binomial_p": pval}
            print(f"  配对 {names[i]} vs {names[j]}: 对/错 {aw} vs {bw}, p={pval:.3f}")

    (out / "source_eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"→ {out/'source_eval.json'}")


if __name__ == "__main__":
    main()
