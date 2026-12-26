import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_schema(path):
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    claimed = schema.pop("schema_id")
    if fingerprint(schema) != claimed:
        raise ValueError("Schema content/hash mismatch")
    schema["schema_id"] = claimed
    return schema


def build_schema(detail_path, compounds_path):
    """Retain original row order; collapse equal m/z windows BEFORE masking."""
    detail = read_csv(detail_path)
    compounds = read_csv(compounds_path)
    windows = {}
    for row in compounds:
        cid = row["id"].strip()
        window = tuple(str(Decimal(row[k]).normalize()) for k in ("mz_min", "mz_max"))
        if cid in windows and windows[cid] != window:
            raise ValueError(f"Conflicting windows for {cid}")
        windows[cid] = window
    groups, lookup, pathways, pair_seen, rows = [], {}, [], set(), []
    for item in detail:
        pathway, compound = item["kegg_id"].strip(), item["compound_names"].strip()
        pair = (pathway, compound)
        if pair in pair_seen:
            raise ValueError(f"Duplicate pathway/compound pair: {pair}")
        pair_seen.add(pair)
        if pathway not in pathways:
            pathways.append(pathway)
        window = windows[compound]
        if window not in lookup:
            lookup[window] = len(groups)
            groups.append({"window": list(window), "rows": [], "compounds": []})
        gid = lookup[window]
        groups[gid]["rows"].append(len(rows))
        if compound not in groups[gid]["compounds"]:
            groups[gid]["compounds"].append(compound)
        rows.append({"pathway": pathway, "compound": compound, "group": gid})
    members = []
    for p in pathways:
        members.append(sorted({r["group"] for r in rows if r["pathway"] == p}))
    schema = {"version": 1, "n_components": 20,
              "feature_layout": "weights[20],centers[20],sigmas[20]",
              "rows": rows, "groups": groups, "pathways": pathways,
              "pathway_groups": members}
    schema["schema_id"] = fingerprint(schema)
    return schema

