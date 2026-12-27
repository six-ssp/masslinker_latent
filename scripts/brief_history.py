"""Aggregate historical results for figures 3, 4 and 6 from locked tables only.

This post-score command neither fits models nor reads external outcomes. Domestic
confusion matrices use roster 0 after averaging standardized reference scores.
The external matrices are uniquely determined by the published totals.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from masslinker_latent.evidence.audit_v2 import selective_audit


PHASE = "phase0_baseline_20261226/"
PINS = {
    "path_fm_20261226/contrast/train.npz": "8b9b0189cac8c916c6bf785b523584642d1b3eef2bd53899b633a71d472a32f1",
    "condition_train_20261225/audit/逐谱标识.csv": "e68440fe7d8e6b41b8621ab552a3376e6a1be9d19a6a086e53db64b03352eb44",
    "locked_pathway_20261226/holdout/labels.csv": "5a84a371f68cace523c4586700ac9f3b9bc104d2634c96feec08f477fabb2ee7",
    PHASE+"m2_lockin_v1/stats/results/means.csv": "5419aabc939313ba84a9c17243cdf366cc643c43bca45425122e315c67c1b812",
    PHASE+"m4_v2/bins/bins.npz": "f2e33fbc6148b5376cd4aaefd6963238e691a44645d9b15799002dad94b9632d",
    PHASE+"m4_v2/metrics.json": "055842ea108993e20fb0a4c5fa02e2bc1129ab69bc8a056a26f7f7ce4a85641a",
    PHASE+"m4_qwen_v1/metrics.json": "905041e857c83ca636971d2b215a7fe73a9cf782ec673ed71b874d2d0d1571f5",
    PHASE+"m4_freeze_v1/measures.json": "2cc4bf2e29111af2b533ca63467a93117faee2655d04db46d5a16afdafe6adff",
    PHASE+"m5_spain_v1/private/metrics.json": "6c98bd964a19195fbcee2690358e1b39e9f1f24a7b129b5b2dd0f67a53891dbf",
    PHASE+"m5_spain_v1/phase_b/audit.json": "8cf3a8a8b499c555b08976c59f63398d174400da8a8e8580e14707c6732abe51",
}
ORDER = "7aa2a9a67021ee942051433149178cd4ea3573b095d1de77eb219570c3954cd3"
METHODS = {
    "original": ("original", "ml_single"), "batch": ("ml_scaled", "ml_batch"),
    "gate": ("gate", "z_g"), "full": ("full_int_feature10", "z_b_ref10"),
    "a0": ("a0_feature10", "a0_ref10"), "full5": ("full_int_feature5", "z_b_ref5"),
    "a05": ("a0_feature5", "a0_ref5"), "full_single": ("full_int_real", "z_b_single"),
    "a0_single": ("a0_real", "a0_single"),
}
FIELDS = ("auc", "acc", "ba")
SLICES = ("all", "agree", "agree50")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(root, name):
    f = root/name
    with f.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == PINS[name], "archive changed")
    return f


def table(root, name):
    with checked(root, name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def matrix(y, score):
    y, score = np.asarray(y), np.asarray(score)
    require(y.ndim == 1 and y.shape == score.shape and np.isfinite(score).all()
            and np.isin(y, (0, 1)).all(), "invalid predictions")
    codes = 2*y.astype(int)+(score >= 0)
    return dict(zip(("tn", "fp", "fn", "tp"), np.bincount(codes, minlength=4).tolist()))


def from_totals(pos, neg, correct, positive_rate, ba):
    n = pos+neg
    calls = int(round(n*positive_rate))
    require(pos > 0 and neg > 0 and abs(calls-n*positive_rate) < 1.e-8, "noninteger totals")
    # TP+TN=correct, TP+FP=calls, FP+TN=neg.
    tp = (correct+calls-neg)//2
    cm = dict(tn=correct-tp, fp=calls-tp, fn=pos-tp, tp=tp)
    require(min(cm.values()) >= 0 and cm["fp"]+cm["tn"] == neg, "inconsistent margins")
    require(abs(.5*(tp/pos+cm["tn"]/neg)-ba) < 1.e-10, "inconsistent balanced accuracy")
    return cm


def domestic(root):
    with np.load(checked(root, "path_fm_20261226/contrast/train.npz"), allow_pickle=False) as a:
        ids = a["ids"]
    require(len(set(ids)) == len(ids) == 794 and
            hashlib.sha256("".join(ids).encode()).hexdigest() == ORDER, "domestic order")
    rows = table(root, "condition_train_20261225/audit/逐谱标识.csv")
    hz = table(root, "locked_pathway_20261226/holdout/labels.csv")
    require(len(rows) == 693 and len(hz) == 101, "missing rows")
    for part, section in ((rows, ids[:693]), (hz, ids[693:])):
        require(set(section) == {q["sha"] for q in part}, "roster mismatch")
    labels = {q["sha"]: int(q["label"]) for q in rows+hz}
    studies = {q["sha"]: q["study"] for q in rows}
    y = np.array([labels[i] for i in ids])
    site = np.array([studies.get(i, "ST004767") for i in ids])
    require(y[:693].sum() == 375 and y[693:].sum() == 50, "incorrect class totals")
    with np.load(checked(root, PHASE+"m4_v2/bins/bins.npz"), allow_pickle=False) as z:
        gate, ref, ref5 = z["zg_control"], z["ref10"], z["ref5"]
    require(gate.shape == (5, 794) and ref.shape == ref5.shape == (5, 20, 794), "score axes")
    return y, site, gate, ref, ref5


def metrics(row, external=False):
    values = {}
    for field in FIELDS:
        k = "balanced_acc" if field == "ba" and not external else field
        values[field] = float(row[k])
        for i, suffix in enumerate(("_low", "_high")):
            values[field+suffix] = float(row["ci"][k][i] if external else row[k+suffix])
    return values


def matrices(y, gate, full, full5):
    joint = .5*(gate + full)
    agree = (gate >= 0) == (full >= 0)
    high = agree & (abs(joint) >= .5)
    return dict(all=matrix(y, joint), agree=matrix(y[agree], joint[agree]),
                agree50=matrix(y[high], joint[high]), full=matrix(y, full),
                full5=matrix(y, full5))


def history(root):
    def load(name):
        return json.loads(checked(root, PHASE+name).read_bytes())
    counts = load("m5_spain_v1/private/metrics.json")["POLAR"]
    panel = load("m4_v2/metrics.json")["results"]
    baseline = {(r["group"], r["method"]): r
                for r in table(root, PHASE+"m2_lockin_v1/stats/results/means.csv")}
    y, site, gate, ref, ref5 = domestic(root)
    fig3, fig4, fig6 = {}, {}, {}
    for name, group, sl in (("seven", "seven", slice(693)), ("hz", "ST004767", slice(693, 794))):
        fig3[name] = {k: metrics(baseline[group, a]) for k, (a, _) in METHODS.items()}
        cards = panel[name]["ref10"]["cards"]
        fig6[name] = {k: cards[k] for k in SLICES}
        fig4[name] = matrices(y[sl], gate[0, sl], ref[0, :, sl].mean(0), ref5[0, :, sl].mean(0))
        computed = selective_audit(y[sl], site[sl], gate[:, sl], ref[:, :, sl].mean(1))
        draws = selective_audit(y[sl], site[sl], gate[:, sl], ref[:, :, sl])
        for k in SLICES:
            for field in (*FIELDS, "calls", "coverage"):
                require(abs(computed[k][field]-cards[k][field]) < 1.e-10, "card metric mismatch")
        for field in FIELDS:
            require(abs(draws["all"][field]-fig3[name]["a0"][field]) < 1.e-10, "draw mismatch")
    models = counts["models"]
    fig3["polar"] = {k: metrics(models[b], True) for k, (_, b) in METHODS.items()}
    pos, neg = counts["counts"]["pre"], counts["counts"]["control"]
    fig4["polar"] = {}
    for k, method in (("all", "a0_ref10"), ("full", "z_b_ref10"), ("full5", "z_b_ref5")):
        r = models[method]
        fig4["polar"][k] = from_totals(pos, neg, r["correct"], r["positive_rate"], r["ba"])
    fig6["polar"] = {}
    for k in SLICES:
        r = models["a0_ref10"] if k == "all" else counts["selective"][k]
        fig6["polar"][k] = dict(total=pos+neg, **{m: r[m] for m in (*FIELDS, "coverage", "calls")})
    source = load("m4_qwen_v1/metrics.json")["results"]
    frozen = load("m4_freeze_v1/measures.json")["results"]
    arms = load("m5_spain_v1/phase_b/audit.json")["arms"]
    require(source["lora"]["real_card"]["stats"]["all_ok"] ==
            frozen["old"]["real_card"]["stats"]["all_ok"], "LoRA version mismatch")
    q = {}
    for k, v in [("zero_shot", source["base"]), ("lora1", frozen["old"]),
                 ("lora2", frozen["cv"]), ("unified_hz", frozen["final"]), ("polar", arms)]:
        q[k] = {a: {field: item["stats"][field] for field in
                    ("n", "parsed", "all_ok", "numeric_ok", "tier_ok", "any_invented")}
                for a, item in v.items()}
    for a, item in arms.items():
        q["polar"][a].update({f: item["audit"][f] for f in ("retained", "verified_accepted", "verified_improper")})
        q["polar"][a]["auc"] = counts["qwen"][a]["raw"]["auc"]
    return dict(fig3=fig3, fig4=fig4, fig6=fig6, qwen=q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, default=Path("reports"))
    args = p.parse_args()
    print(json.dumps(history(args.reports), allow_nan=False, indent=2))
