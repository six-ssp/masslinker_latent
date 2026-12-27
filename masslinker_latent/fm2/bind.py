"""Join reviewed private receipts. All CLI paths refer to local, non-public inputs.

Stage receipts carry a SHA-256 of the opened file, a hash of its relative path,
and the study accession. The native manifest is indexed by file digest. The
curated additions are bound by both hashes. No disease table is accepted.
"""
from collections import defaultdict
import hashlib
import json

from .area import require
from .pack import PHYSIO, canonical, check, is_digest
from .workers import EXCLUDED, key

HISTORIC = {"MTBLS7776", "MTBLS2319", "MTBLS2542", "MTBLS354", "MTBLS6039",
            "MTBLS12058", "MTBLS12576"}
NATIVE = {"ST001930", "ST002183", "ST002238", "ST002459", "ST003780"}
ADDED = {"ST001849", "ST004826", "ST000552", "ST000919", "ST000292", "ST005390",
         "ST001814", "ST004066"}


# SHA-256 of the EBI i_Investigation.txt records checked at intake. Both specify
# anticoagulant and plasma separation despite the sample sheets saying serum.
PROTOCOL_PLASMA = {
    "MTBLS12058": "85283ef7252d20e07e9d3f3be16b9b69c2d1946680b6615f25ad1caf0fb98d89",
    "MTBLS2542": "abf87041597a14f42e6ca6eaef6aa5c933be06657081100fe63422b5117c2c79",
}


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def historic_index(legacy):
    raw = {}
    for rec in legacy:
        fingerprint = rec["source_sha256"]
        require(is_digest(fingerprint) and fingerprint not in raw and rec["source_group"],
                "nonunique_historic_receipt")
        raw[fingerprint] = (rec["study_id"].upper(), key(rec["source_group"]))
    return raw


def exclude(legacy, files, areas):
    require(len(legacy) == 62807 and len({s for s, _ in legacy.values()}) == 154,
            "unexpected_legacy_registry")
    blocked = {fp for fp, (s, _) in legacy.items() if s in EXCLUDED}
    people = {legacy[h][1] for h in blocked}
    require(not people.intersection(g for s, g in legacy.values() if s not in EXCLUDED),
            "ambiguous_source_group")
    require(len(blocked) == 1034 and len(people) == 930, "legacy_holdout")
    require(all(is_digest(x) for x in files | areas), "bad_exclusion_hash")
    require(len(files) >= 2956 and len(areas) >= 1472, "incomplete_exclusion")
    return dict(files=sorted(files | blocked), identities=sorted(people), areas=sorted(areas))


def bind(record, legacy):
    """Only ingest explicitly reviewed assay families."""
    s, h = record["study"], record["source_sha256"]
    require(s in HISTORIC | NATIVE | ADDED, "unverified_family")
    require(canonical(s) == canonical(legacy.get(h, (s,))[0]), "legacy_accession_mismatch")
    out = {k: record[k] for k in (
        "study", "path_sha256", "source_sha256", "polarity", "medium", "omics",
        "specimen_key", "subject_key", *PHYSIO)}
    out["declared_medium"] = out["medium"]
    out["matrix_conflict"] = s in PROTOCOL_PLASMA
    if out["matrix_conflict"]:
        require(out["medium"] == "serum", "recheck_corrected_sheet")
        out["medium"] = "plasma"
    out["method_key"] = record.get("method_key") or key("|".join(
        (s, record["medium"], record["omics"], record["polarity"])))
    out["legacy_key"] = legacy[h][1] if h in legacy else None
    out["repeat_key"] = record.get("repeat_key")
    out["untargeted_human_lcms"] = True
    check(out)
    return out


def eligible(metadata, legacy, measured):
    records = []
    paths = {}
    original = defaultdict(list)
    for x in measured:
        require(x["path_sha256"] not in paths, "duplicate_path")
        paths[x["path_sha256"]] = x
        original[x["source_sha256"]].append(x)
    for a in rows(metadata/"eligible.jsonl"):
        require(a["path_sha256"] in paths, "missing_declared_acquisition")
        item = paths[a["path_sha256"]]
        require(a["study"] in HISTORIC and a["study"] == item["study"], "declaration")
        require(a["source_sha256"] in (None, item["source_sha256"]), "file_receipt")
        records.append(bind(a | item, legacy))
    for a in rows(metadata/"native_sha.jsonl"):
        candidates = original[a["source_sha256"]]
        require(len(candidates) == 1 and a["study"] in NATIVE
                and candidates[0]["study"] == a["study"]
                and candidates[0]["path_sha256"] == a["path_sha256"], "native_receipt")
        records.append(bind(a | candidates[0], legacy))
    for source in ("new.jsonl", "zip.jsonl"):
        for a in rows(metadata/source):
            require(a["study"] in ADDED, "additional_receipt")
            if source == "new.jsonl":
                measured_row = paths.get(a["path_sha256"], {})
                require(all(a[k] == measured_row.get(k) for k in ("study", "source_sha256")),
                        "additional_mismatch")
            records.append(bind(a, legacy))
    return records


def area_sha(a):
    import numpy as np
    a = np.asarray(a, dtype="<f8")
    require(a.shape == (8192,) and (a >= 0).all() and np.isfinite(a).all() and a.max() > 0,
            "invalid_heldout_area")
    return hashlib.sha256(a.tobytes()).hexdigest()


def reference_areas(full7, front):
    """Fingerprints only. Do not open outcome tables or re-score the known reference."""
    import numpy as np
    a = np.load(full7, mmap_mode="r", allow_pickle=False)
    require(a.shape == (794, 8192), "full7_size")
    fingerprints = {area_sha(x) for x in a}
    require(len(fingerprints) == 794, "full7_duplicates")
    for p in front.rglob("*.npz"):
        with np.load(p, allow_pickle=False) as cache:
            fingerprints.add(area_sha(cache["area"].reshape(8192)))
    require(len(fingerprints) == 1124, "known_reference_size")
    return fingerprints
