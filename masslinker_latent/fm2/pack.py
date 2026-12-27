"""Fail-closed join of locally curated human untargeted LC-MS receipts to MS1 areas.

The input manifest is private. No arbitrary columns are forwarded to the corpus.
Source, file and sample identity checks precede any train/validation assignment.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
from math import comb
import json
import os
from pathlib import Path
import re

import numpy as np

from .area import BINS, require
from .workers import EXCLUDED, validate

PHYSIO = ("has_age", "has_sex", "has_gender")
SIGN = ("positive", "negative")
ASSAY = ("metabolomics", "lipidomics")
STUDY_ALIASES = {"MTBLS4294": "ST002238", "ST002764": "MTBLS7776"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def canonical(study):
    return STUDY_ALIASES.get(study, study)


def check(row):
    validate(dict(study=row["study"], path=""))
    require(row["study"] == row["study"].upper(), "case")
    require(row["polarity"] in SIGN and row["medium"] in ("serum", "plasma")
            and row["omics"] in ASSAY, "metadata")
    require(row["untargeted_human_lcms"] is True, "eligibility")
    for field in PHYSIO:
        require(type(row[field]) is bool, "missing_coverage")
    for field in ("path_sha256", "source_sha256", "specimen_key"):
        require(is_digest(row[field]), "missing_receipt")
    for field in ("subject_key", "method_key", "repeat_key", "legacy_key"):
        require(row.get(field) is None or is_digest(row[field]), "identity")


def join(row, directory, denied):
    """A digest mismatch is a custody error. Low quality is a counted exclusion."""
    check(row)
    path = directory / (row["path_sha256"] + ".npz")
    sign = row["polarity"]
    if row["source_sha256"] in denied["files"]:
        return None, "excluded_source"
    if any(row.get(k) in denied["identities"] for k in ("specimen_key", "subject_key", "legacy_key")):
        return None, "excluded_identity"
    error = path.with_suffix(".error")
    require(not (path.exists() and error.exists()), "ambiguous_cache")
    if not path.is_file():
        require(error.exists(), "unstaged_member")
        return None, "parse_failure"
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        require(meta["sha256"] == row["source_sha256"], "raw_sha_mismatch")
        if sign not in meta["by_sign"]:
            return None, "polarity_mismatch"
        metrics = meta["by_sign"][sign]
        if metrics["reasons"]:
            return None, metrics["reasons"][0]
        a = np.asarray(data[sign], dtype="<f8")
    require(a.shape == (BINS,) and (a >= 0).all() and np.isfinite(a).all(), "vector")
    require(metrics["active"] >= 50 and np.count_nonzero(a) == metrics["bins"] >= 128
            and metrics["stable"] >= 64 and metrics["tic"] > 0
            and np.isclose(metrics["tic"], a.sum(), rtol=1e-10, atol=0)
            and a.max()/metrics["tic"] <= .98 and len(metrics["functions"]) == 1,
            "stage_qc_mismatch")
    fingerprint = digest(a.tobytes())
    if fingerprint in denied["areas"]:
        return None, "excluded_area"
    return dict(row, vector=a, area_sha=fingerprint, qc=metrics), None


def unique(items):
    """Remove byte copies and exact area copies. Do not choose between conflicting identities."""
    conflict, seen, by_file = set(), {}, {}
    for i, row in enumerate(items):
        sig = (row["source_sha256"], row["polarity"])
        require(by_file.setdefault(sig, row["area_sha"]) == row["area_sha"], "inconsistent_vector")
        identity = tuple(row.get(k) for k in ("study", "specimen_key", "subject_key", "medium",
                                               "omics", "polarity", "method_key", "repeat_key", *PHYSIO))
        for key in (sig, row["area_sha"]):
            other, previous = seen.setdefault(key, (identity, []))
            previous.append(i)
            if other != identity:
                conflict.update(previous)
    for _, indexes in seen.values():
        if conflict.intersection(indexes):
            conflict.update(indexes)
    used = set()
    for i, row in enumerate(items):
        if i in conflict:
            yield row, "conflicting_identity"
        elif row["area_sha"] in used:
            yield row, "duplicate"
        else:
            used.add(row["area_sha"])
            yield row, None


def assign(rows):
    """Choose whole study clusters using acquisition counts only, never endpoints."""
    groups = sorted({canonical(r["study"]) for r in rows},
                    key=lambda s: digest(("fm2_corpus_v1|" + s).encode()))
    require(len(groups) >= 2, "too_few_studies")
    k = max(1, round(.20*len(groups)))
    fields = ("medium", "polarity", "omics")
    levels = sorted({(field, r[field]) for r in rows for field in fields})
    counts = np.zeros((len(groups), 1+len(levels)), dtype=np.int64)
    lookup = {g: i for i, g in enumerate(groups)}
    for r in rows:
        i = lookup[canonical(r["study"])]
        counts[i, 0] += 1
        for field in fields:
            counts[i, 1+levels.index((field, r[field]))] += 1
    total = counts.sum(axis=0)

    def loss(indices):
        val = counts[list(indices)].sum(axis=0)
        missing = int(((val == 0) | (val == total)).sum())
        return missing, float(np.square(val/total-.2).sum())

    if comb(len(groups), k) <= 100_000:
        candidates = combinations(range(len(groups)), k)
    else:
        rng = np.random.default_rng(261227)
        candidates = (rng.choice(len(groups), size=k, replace=False) for _ in range(25_000))
    held = {groups[i] for i in min(candidates, key=loss)}
    for r in rows:
        r["split"] = "val" if canonical(r["study"]) in held else "train"
    for key in ("study", "specimen_key", "subject_key", "repeat_key", "legacy_key",
                "source_sha256", "path_sha256", "area_sha"):
        train, val = ({r[key] for r in rows if r["split"] == s and r.get(key)} for s in ("train", "val"))
        require(not train.intersection(val), "partition_overlap_" + key)


def group_by(rows, field):
    groups = defaultdict(list)
    for r in rows:
        if r.get(field):
            groups[r[field]].append(r)
    return groups


def pairs(rows, field):
    groups = group_by(rows, field)
    counts = Counter()
    for g in groups.values():
        num = Counter(r["polarity"] for r in g)
        counts["pos_neg_pairs"] += num["positive"]*num["negative"]
        counts["dual"] += int(len(num) == 2)
        counts["both_assays"] += int(len({r["omics"] for r in g}) == 2)
        counts["all_four"] += int(len({(r["omics"], r["polarity"]) for r in g}) == 4)
        for assay in ASSAY:
            a = Counter(r["polarity"] for r in g if r["omics"] == assay)
            counts["within_omics_pairs"] += a["positive"]*a["negative"]
    return dict(keys=len(groups), linked=sum(map(len, groups.values())), **counts)


def summarize(rows):
    def coverage(subset):
        return dict(spectra=len(subset), studies=len({x["study"] for x in subset}),
                    specimens=len(group_by(subset, "specimen_key")),
                    subjects=len(group_by(subset, "subject_key")))
    stats = coverage(rows)
    for field in ("medium", "omics", "polarity", "split"):
        stats[field] = dict(Counter(x[field] for x in rows))
    stats["declared_medium"] = dict(Counter(x.get("declared_medium", x["medium"]) for x in rows))
    stats["matrix_conflicts"] = sum(bool(x.get("matrix_conflict")) for x in rows)
    stats["linkage"] = {k: pairs(rows, k) for k in ("specimen_key", "subject_key")}
    stats["physiology"] = {f: coverage([r for r in rows if r[f]]) for f in PHYSIO}
    stats["physiology"]["sex_or_gender"] = coverage(
        [r for r in rows if r["has_sex"] or r["has_gender"]])
    repeats = group_by(rows, "repeat_key")
    for g in repeats.values():
        require(all(len({x.get(k) for x in g}) == 1 for k in
                    ("study", "specimen_key", "method_key", "polarity", "omics")), "bad_repeat")
    stats["same_method_repeat_pairs"] = sum(len(g)*(len(g)-1)//2 for g in repeats.values())
    stats["quantiles"] = {k: np.percentile([x["qc"][k] for x in rows], [5, 50, 95]).tolist()
                          for k in ("active", "bins", "stable", "tic", "mz05", "mz50", "mz95",
                                    "dominant", "region")} if rows else {}
    stats["max_relative_error"] = max((abs(float(x["vector"].sum())/x["qc"]["tic"]-1)
                                       for x in rows), default=None)
    return stats


def assemble(records, stage, denied, overrides=None):
    require(all(denied[k] and all(map(is_digest, denied[k]))
                for k in ("files", "areas", "identities")), "missing_denylist")
    tally = defaultdict(Counter)
    valid = []
    for row in sorted(records, key=lambda x: (x["study"], x["source_sha256"], x["path_sha256"])):
        directory = (overrides or {}).get(row["study"], stage)
        item, reason = join(row, directory, denied)
        if reason:
            tally[row["omics"]][reason] += 1
        else:
            valid.append(item)
    keep = []
    for row, reason in unique(valid):
        if reason:
            tally[row["omics"]][reason] += 1
        else:
            keep.append(row)
    require(len(keep) + sum(sum(c.values()) for c in tally.values()) == len(records), "accounting")
    assign(keep)
    require(not {x["study"] for x in keep}.intersection(EXCLUDED), "study_overlap")
    summary = {"declared": len(records), "excluded": dict(tally), "all": summarize(keep)}
    for field in ("omics", "split", "study"):
        summary[field] = {k: summarize(v) for k, v in group_by(keep, field).items()}
    return keep, summary


def lines(records):
    return "".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in records)


def rows_sha(rows):
    """Bind the exact vectors and their assignments, including order, across both passes."""
    return digest(lines((r["path_sha256"], r["polarity"], r["split"], r["area_sha"])
                        for r in rows).encode())


def write(out, rows, summary, inputs):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    parts = {}
    for s in ("train", "val"):
        subset = [r for r in rows if r["split"] == s]
        parts[s+"_studies"] = sorted({r["study"] for r in subset})
        values = np.stack([r["vector"] for r in subset])
        dest = out/(s+".npz")
        np.savez_compressed(dest, area=values)
        with np.load(dest, allow_pickle=False) as data:
            require(data.files == ["area"] and np.array_equal(values, data["area"]), "reread")
        # Identifiers are private linkage keys, never passed to an encoder as features.
        fields = ("study", "polarity", "medium", "declared_medium", "matrix_conflict",
                  "omics", "method_key", "specimen_key",
                  "subject_key", "repeat_key", *PHYSIO)
        metadata = [dict({k: r.get(k) for k in fields}, row=i, area_sha256=r["area_sha"])
                    for i, r in enumerate(subset)]
        (out/(s+".jsonl")).write_text(lines(metadata))
    (out/"split.json").write_text(lines([parts]))
    (out/"summary.json").write_text(lines([summary]))
    receipt = dict(version="fm2_corpus_v1", inputs=inputs,
                   artifacts={p.name: sha(p) for p in sorted(out.iterdir())})
    receipt_path = out/"receipt.json"
    receipt_path.write_text(lines([receipt]))
    for p in out.iterdir():
        p.chmod(0o400)
    out.chmod(0o500)
    return sha(receipt_path)


def verify(directory, expected):
    receipt_path = directory/"receipt.json"
    require(sha(receipt_path) == expected, "receipt_sha")
    registered = json.loads(receipt_path.read_text())["artifacts"]
    files = {"summary.json", "split.json", "train.npz", "train.jsonl", "val.npz", "val.jsonl"}
    require(set(registered) == files, "artifact_list")
    require(all(sha(directory/f) == h for f, h in registered.items()), "artifact_sha")
    split = json.loads((directory/"split.json").read_text())
    audits = []
    for s in ("train", "val"):
        rows = list(map(json.loads, (directory/(s+".jsonl")).read_text().splitlines()))
        with np.load(directory/(s+".npz"), allow_pickle=False) as data:
            require(data.files == ["area"], "unexpected_tensor")
            arr = data["area"]
        require(arr.shape == (len(rows), BINS) and arr.dtype == np.float64
                and np.isfinite(arr).all() and (arr >= 0).all() and (arr.sum(1) > 0).all(), "tensor")
        require(sorted({r["study"] for r in rows}) == split[s+"_studies"], "split")
        for i, r in enumerate(rows):
            require(i == r["row"] and digest(arr[i].astype("<f8", copy=False).tobytes()) ==
                    r["area_sha256"], "row_digest")
        audits.append(rows)
    for k in ("area_sha256", "study", "specimen_key", "subject_key", "repeat_key"):
        a, b = ({r[k] for r in g if r[k]} for g in audits)
        require(not a.intersection(b), "cross_split_" + k)
    require(not EXCLUDED.intersection(r["study"] for g in audits for r in g), "held_out")
    return tuple(map(len, audits))


def main():
    p = argparse.ArgumentParser()
    for field in ("manifest", "stage", "deny", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--waters", type=Path)
    p.add_argument("--zip-stage", type=Path)
    p.add_argument("--cross-check", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    inputs = dict(manifest=sha(args.manifest), deny=sha(args.deny))
    inputs["implementation"] = {q.name: sha(q) for q in Path(__file__).parent.glob("*.py")
                                if q.stem in ("area", "workers", "waters", "pack",
                                              "bind", "additional", "fm2_metadata")}
    scripts = Path(__file__).resolve().parents[2]/"scripts"
    for script in ("fm2_prepare.py", "fm2_inventory.py", "fm2_check.py"):
        inputs["implementation"][script] = sha(scripts/script)
    records = list(map(json.loads, args.manifest.read_text().splitlines()))
    excluded = {k: set(v) for k, v in json.loads(args.deny.read_text()).items()}
    overrides = {"ST003780": args.waters} if args.waters else {}
    if args.zip_stage:
        overrides["ST004066"] = args.zip_stage
    rows, report = assemble(records, args.stage, excluded, overrides)
    require(inputs["manifest"] == sha(args.manifest) and inputs["deny"] == sha(args.deny),
            "inputs_changed")
    audit = json.loads(args.cross_check.read_text())
    require(audit["manifest"] == inputs["manifest"] and audit["excluded"] == inputs["deny"]
            and audit["rows"] == rows_sha(rows)
            and audit["summary"] == digest(lines([report]).encode())
            and all(audit[k]["near_pairs"] == 0 for k in ("train_val", "train_reference", "val_reference")),
            "missing_or_stale_technical_audit")
    inputs["cross_check"] = sha(args.cross_check)
    receipt = write(args.out, rows, report, inputs)
    print(receipt, verify(args.out, receipt))


if __name__ == "__main__":
    main()
