"""Produce input manifests for fm2.pack from private archives, without clinical labels.

Run from the repository root. Files written to --root are private.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from masslinker_latent.fm2 import bind, pack, workers
from masslinker_latent.fm2.area import require


def load(path):
    return json.loads(path.read_bytes())


def staged(root):
    """Rejoin each header to its request. Keep incomplete member failures visible."""
    result = []
    errors = Counter()
    inputs = {}
    for name in ("jobs.jsonl", "more.jsonl"):
        for item in bind.rows(root/name):
            workers.validate(item)
            fingerprint = workers.key(item["path"])
            require(fingerprint not in inputs, "duplicate_request")
            inputs[fingerprint] = item
    for h, item in sorted(inputs.items()):
        f = root/"stage"/(h+".npz")
        require(not (f.exists() and f.with_suffix(".error").exists()), "ambiguous_cache")
        if not f.is_file():
            require(f.with_suffix(".error").is_file(), "unfinished_stage")
            errors[item["study"]] += 1
            continue
        with np.load(f, allow_pickle=False) as z:
            metadata = json.loads(str(z["meta"]))
        stat = Path(item["path"]).stat()
        require(stat.st_size == metadata["size"] and stat.st_mtime_ns == metadata["mtime"],
                "raw_changed")
        result.append(dict(path_sha256=h, source_sha256=metadata["sha256"], study=item["study"]))
    return result, errors


def exclusions(legacy, root, audit, full, spain):
    files = set()
    for folder, n in (("clinical", 693), ("hz", 101)):
        with np.load(audit/(folder+".npz"), allow_pickle=False) as cache:
            ids = set(map(str, cache["ids"]))
        require(len(ids) == n and not files.intersection(ids), "roster_mismatch")
        files.update(ids)
    require(set(load(full/"ledger.json")) <= files, "missing_main_records")
    spanish = []
    for d, field in (("raw", "sha256"), ("decoded", "mzml_sha256")):
        ids = {load(p)[field] for p in (spain/d).glob("*.json")}
        require(len(ids) == 332, "known_reference_incomplete")
        spanish.append(ids)
        files.update(ids)
    require(spanish[0] == {load(p)["sha256"] for p in (spain/"decoded").glob("*.json")},
            "known_reference_pairing")
    areas = bind.reference_areas(full/"encoded/area.npy", spain/"front")
    breast = root/"breast"
    with np.load(breast/"area.npz", allow_pickle=False) as cache:
        b = [bind.area_sha(a) for a in cache["area"]]
    require(b == load(breast/"area_sha.json") and len(set(b)) == 348, "breast_area_digest")
    areas.update(b)
    files.update(set(load(breast/"all_deny.json")) - set(b))
    files.update(fp for fp, (s, _) in legacy.items() if s in workers.EXCLUDED)
    return bind.exclude(legacy, files, areas)


def main():
    p = argparse.ArgumentParser()
    for field in ("root", "audit", "main", "full", "spain"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    root = args.root
    measured, errors = staged(root)
    print("stage", len(measured), "unreadable", dict(errors))
    if args.index_only:
        (root/"joined.jsonl").write_text(pack.lines(measured))
        return
    legacy = bind.historic_index(load(args.audit/"uncapped_blood_inventory_20261026_v1/remote_requests.json"))
    deny = exclusions(legacy, root, args.main, args.full, args.spain)
    records = bind.eligible(root/"metadata", legacy, measured)
    require(not set(deny["files"]).intersection(r["source_sha256"] for r in records), "source_overlap")
    require(not set(deny["identities"]).intersection(r.get("legacy_key") for r in records), "group_overlap")
    for output, content in (("manifest.jsonl", records), ("exclude.json", [deny])):
        dest = root/output
        require(not (root/"private"/"receipt.json").exists(), "already_sealed")
        dest.write_text(pack.lines(content))
    print("admission", len(records), "distinct", len({r["source_sha256"] for r in records}),
          "legacy", len({r["source_sha256"] for r in records if r["legacy_key"]}),
          "excluded", {k: len(v) for k, v in deny.items()})


if __name__ == "__main__":
    main()
