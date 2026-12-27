"""Only technical identities and annotation coverage leave the local archive."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .workers import EXCLUDED, key

MTBLS = set("MTBLS2319 MTBLS2542 MTBLS354 MTBLS6039 MTBLS7776 MTBLS12058 MTBLS12576".split())
NATIVE = set("ST001930 ST002183 ST002238 ST002459 ST003780".split())
REVIEWED = {"MTBLS2319", "MTBLS2542", "MTBLS354"}
FIELDS = ("age", "sex", "gender")
SHA = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def lines(p):
    return map(json.loads, p.read_bytes().splitlines())


def scope(study, namespace, identity):
    require(study in MTBLS | NATIVE and study not in EXCLUDED and identity, "invalid scope")
    return digest(json.dumps([study, namespace, identity], ensure_ascii=False).encode())


def record(study, sign, medium, omics, sample, method, available, sha, path=None):
    require(sign in ("positive", "negative"), "unknown polarity")
    require(medium in ("serum", "plasma"), "unverified matrix")
    require(omics in ("metabolomics", "lipidomics"), "unverified acquisition type")
    require(sha is None or SHA.fullmatch(sha), "invalid raw digest")
    return dict(study=study, polarity=sign, medium=medium, omics=omics,
                specimen_key=scope(study, "sample", sample), subject_key=None,
                method_key=scope(study, "method", method), repeat_key=None,
                source_sha256=sha, path_sha256=None if path is None else key(path),
                **{"has_" + field: field in available for field in FIELDS})


def local_declaration(path, size, candidates):
    """The staged name may have one directory prefix, never a fuzzy match."""
    names = {path.name, path.name.split("_", 1)[-1]}
    rows = [row for name in names for row in candidates.get((name, size), ())]
    require(len(rows) == 1, "unresolved declared basename and size")
    return rows[0]


def held_role(study, name):
    """A missing role does not prove a biological injection."""
    if re.search(r"qc|blank|pool|quality control", name, re.I):
        return "nonbiological_or_ambiguous"
    if study == "MTBLS354":
        # PMC7895495 Table 1 note e uses CC files for RSD. The single
        # terminal C variant lacks a verifiable role and is quarantined too.
        if re.search(r"cc\d+$", name, re.I):
            return "cc"
        if re.search(r"c\d+$", name, re.I):
            return "ambiguous_c"
    return None


def assay_kind(study, assay):
    """Distinguish a named lipid assay from an unqualified RP run.

    The study titles at MetaboLights specify untargeted lipidomics for
    MTBLS7776 and MTBLS12058 despite generic assay file names. MTBLS2542
    contains separate LC-MS and lipid assays. Do not infer an assay class
    from the mass range, the sign, or identification of individual lipids.
    """
    if study in {"MTBLS7776", "MTBLS12058"}:
        return "lipidomics"
    if study == "MTBLS2542":
        if "_lipid_lc-ms_" in assay.lower():
            return "lipidomics"
        require("_metabo_lc-ms_" in assay.lower(), "unknown mixed-study assay")
    return "metabolomics"


def legacy(audit):
    inventory = load(audit / "uncapped_blood_inventory_20261026_v1/remote_requests.json")
    groups = Counter(x["study_id"].upper() for x in inventory)
    raw_study = {x["source_sha256"]: x["study_id"].upper() for x in inventory}
    require(len(inventory) == len(raw_study) == 62807 and len(groups) == 154,
            "unexpected legacy inventory")
    d = audit / "sample_grouped_text_20261103_v2"
    raw = (d / "targets.jsonl").read_bytes()
    require(digest(raw) == load(d / "results.json")["output_sha256"]["targets.jsonl"],
            "availability ledger changed")
    fields = {}
    for row in map(json.loads, raw.splitlines()):
        k = (row["study_id"], row["sample_id"], row["source_sha256"])
        require(k not in fields, "duplicate field record")
        fields[k] = {s for s in FIELDS if row["targets"].get(s) is not None}
    by_id = {}
    for item in inventory:
        study, sample, sha = (item[k] for k in ("study_id", "sample_id", "source_sha256"))
        usable = fields.pop((study, sample, sha))
        if study.upper() not in EXCLUDED:
            require((study, sample) not in by_id, "ambiguous historical acquisition")
            by_id[study, sample] = (sha, item["polarity"], usable)
    require(not fields, "unmatched metadata")
    return by_id, raw_study, groups


def declarations(audit):
    p = audit / "scibert_text_20261102_v1/original_sample_table_receipts.json"
    sheets = {}
    for r in load(p)["items"]:
        if r["study"] in REVIEWED:
            raw = Path(r["local_path"]).read_bytes()
            require(digest(raw) == r["sha256"], "official sample table changed")
            table = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
            sheets[r["study"]] = [(r["Sample Name"], r["Source Name"]) for r in table]
    require(set(sheets) == REVIEWED, "missing official sample table")
    d = audit / "quality_expansion_screen_20261030_v1"
    reviewed = load(d / "remote_metadata_review.json")["records"]
    ok = {q["sample_id"] for q in reviewed
          if q["metadata_sample_match"] and q["human_blood_verified"] and q["catalog_size_match"]}
    catalog = {q["sample_id"]: q for q in load(d / "candidate_catalog.json") if q["sample_id"] in ok}
    names = defaultdict(lambda: defaultdict(list))
    by_id = {}
    p = audit / "blood_20261017/blood_candidates_crossdisk_41351.csv"
    for item in csv.DictReader(io.StringIO(p.read_bytes().decode("utf-8-sig"))):
        study = item["study_id"]
        if study not in MTBLS:
            continue
        require(item["organism"] == "Homo sapiens" and item["quality_status"].startswith("metadata_eligible"),
                "candidate not verified as human")
        assay = item["assay_file"].lower()
        require(("lc-ms" in assay or study == "MTBLS354") and not re.search(r"gc.ms|\btargeted\b", assay),
                "unverified separation")
        sample = item["sample_id"]
        require(sample not in by_id, "duplicated declaration")
        if study in sheets:
            row = int(item["source_row_index"]) - 1
            require(row >= 0 and sheets[study][row] == (item["sample_name"], item["sample_source_name"]),
                    "sample sheet mismatch")
        elif study != "MTBLS7776":
            require(sample in catalog and all(catalog[sample][f] == item[f]
                    for f in ("study_id", "sample_name", "assay_file", "polarity", "remote_raw_path")),
                    "expansion catalog not confirmed")
        names[study][Path(item["remote_raw_path"]).name, int(item["size"])].append(item)
        by_id[sample] = item
    return names, by_id


def metab_candidates(audit, root, history, native):
    names, by_id = declarations(audit)
    d = audit / "quality_expansion_remaining_20261030_v1"
    receipts = {}
    for worker in ("CPU36", "CPU60"):
        for x in load(d / worker / "records.json"):
            require(x["sample_id"] not in receipts, "duplicate expansion acquisition")
            receipts[x["sample_id"]] = x
    existing = {v["raw_sha256"]: v for x in native if x["study_id"] in REVIEWED for v in x["views"]}
    fcheck = set()
    for r in csv.reader(io.StringIO((audit / "fcheck_MTBLS7776.csv").read_bytes().decode("utf-8-sig"))):
        if len(r) >= 9 and r[0] == "MTBLS7776" and r[8] == "YES":
            fcheck.add((r[1], r[2], Path(r[5]).name))
    entries = list(load(root / "early.json"))
    for r in lines(root / "more.jsonl"):
        if r["study"] in MTBLS:
            path = Path(r["path"])
            entries.append(dict(path=r["path"], study=r["study"], size=path.stat().st_size,
                                recovery=path.parent.name))
    result, rejected = [], Counter()
    for r in entries:
        study = r["study"]
        p = Path(r["path"])
        if study not in MTBLS or any(s in str(p).upper() for s in EXCLUDED):
            continue
        source_sha, fields = None, ()
        if "recovery" in r:
            item = by_id[r["recovery"]]
            recovery = receipts[r["recovery"]]
            require(recovery["study_id"] == study == item["study_id"] and
                    recovery["polarity"] == item["polarity"] and int(item["size"]) == r["size"],
                    "expansion technical identity mismatch")
            source_sha = recovery["source_sha256"]
        else:
            item = local_declaration(p, r["size"], names[study])
        if study in REVIEWED:
            old = history.get((study, item["sample_id"]))
            if not old:
                rejected[study + "_unverified_or_vendor_alias"] += 1
                continue
            source_sha, sign, fields = old
            v = existing[source_sha]
            require(v["study_id"] == study and sign == item["polarity"] == v["polarity"]
                    and v["method_binding"] == "exact_official_assay_row_and_raw_declaration",
                    "assay identity changed")
        hold = held_role(study, item["sample_name"])
        if hold:
            rejected[study + "_" + hold] += 1
            continue
        if study == "MTBLS7776":
            require((item["assay_file"], item["sample_name"], Path(item["remote_raw_path"]).name) in fcheck,
                    "no verified derived file declaration")
        assay = item["assay_file"].lower()
        omics = assay_kind(study, assay)
        result.append(record(study, item["polarity"], item["material_class"], omics,
                             item["sample_name"], assay, fields, source_sha, r["path"]))
    return result, rejected


def native_records(audit, native):
    """Resolve measured raw digests through the reviewed native registry.

    An acquisition name alone is never evidence of subject identity.
    """
    d = audit / "archive_frontier_20261017/official_metadata"
    factors = {s: load(d / f"{s}_factors_response.json") for s in NATIVE}
    assays = {}
    for s in NATIVE:
        raw = load(d / f"{s}_analysis_response.json")
        for item in ([raw] if "study_id" in raw else raw.values()):
            require(item["study_id"] == s and item["analysis_type"] == "MS" and
                    item["chromatography_type"] in ("Reversed phase", "HILIC"),
                    "non-LC or wrong study")
            assays[s, item["analysis_id"]] = item
    bindings = load(audit / "native_assay_bindings_20261111_v1/records.json")
    by_sha = {x["source_sha256"]: x for x in bindings if not x["acquisition_role_flags"]}
    plasma = load(audit / "ST001930_metadata_20261031_v1/records.json")
    plasma_by_sha = {x["source_sha256"]: x for x in plasma}
    retained = []
    for group in native:
        s = group["study_id"]
        if s not in NATIVE:
            continue
        for v in group["views"]:
            sha, sign = v["raw_sha256"], v["polarity"]
            if s == "ST001930":
                row = plasma_by_sha[sha]
                analysis, medium = "AN003138", "plasma"
                factor = row["factor_record_key"]
            else:
                row = by_sha[sha]
                require(row["study_id"] == s and row["polarity"] == sign, "native assay mismatch")
                analysis, medium = row["proposed_analysis_id"], v["material"]
                factor = row["official_factor_record_key"]
            official = factors[s][factor]
            if s != "ST001930":
                raw = {v.strip() for v in official["raw_data"].split(";")}
                p = Path(row["archive_member"])
                require(p.name in raw or p.stem in raw, "no official raw declaration")
            require(official["study_id"] == s and official["local_sample_id"], "factor mismatch")
            require(assays[s, analysis]["ion_mode"].lower() == sign and
                    analysis in v["channel"].split(":"), "incompatible official method")
            if s == "ST002459":
                require("SampleType:sample" in official["factors"] and "Sampler:plasma" in official["factors"],
                        "unknown separated material")
            else:
                require(official["sample_source"] == {"serum": "Serum", "plasma": "Blood (plasma)"}[medium],
                        "incompatible native material")
            available = []
            if s == "ST003780" and re.search(r"(?i)\bsex\s*[:=]\s*(?:f|m|male|female)\b", official["factors"]):
                available.append("sex")
            retained.append(record(s, sign, medium, "metabolomics", factor, analysis, available, sha))
    require(len({x["source_sha256"] for x in retained}) == len(retained), "ambiguous native files")
    return retained


def confirm_native(audit, root, rows):
    """Validate local recovery receipts against the official, unchanged tables."""
    d = audit / "archive_frontier_20261017/official_metadata"
    pins = {s: {k: digest((d / f"{s}_{k}_response.json").read_bytes())
                for k in ("analysis", "factors")} for s in NATIVE}
    by_sha = {x["source_sha256"]: x for x in rows}
    entries = [x for x in lines(root / "more.jsonl") if x["study"] in NATIVE]

    def checked(entry):
        study, p = entry["study"], Path(entry["path"])
        receipt = load(p.parent / "source_receipt.json")
        req = receipt["request"]
        require(req["study_id"] == study and req["organism"] == "Homo sapiens" and
                req["factor_source_sha256"] == pins[study]["factors"] and
                req["analysis_source_sha256"] == pins[study]["analysis"] and
                req["match_method"] == "exact_official_raw_data_stem_with_known_vendor_extension_normalization" and
                receipt["native_entry_eof_without_warning"] and
                receipt["uncompressed_bytes"] == p.stat().st_size, "changed native source")
        row = by_sha.get(receipt["raw_sha256"])
        if row is None:
            return None
        require(row["study"] == study and row["medium"] == req["material"] and
                row["specimen_key"] == scope(study, "sample", req["factor_record_key"]),
                "official factor binding changed")
        return row | {"path_sha256": key(entry["path"])}

    with ThreadPoolExecutor(max_workers=12) as pool:
        confirmed = [x for x in pool.map(checked, entries) if x is not None]
    require(len(confirmed) == len(rows) and
            {x["source_sha256"] for x in confirmed} == set(by_sha), "incomplete technical registry")
    return confirmed


def verified(row, stage, original_studies):
    """Require a single digest and study, including legacy aliases."""
    sha = stage["source_sha256"]
    return bool(SHA.fullmatch(sha) and row["study"] not in EXCLUDED and
                row["path_sha256"] in (None, stage["path_sha256"]) and
                row["source_sha256"] in (None, sha) and
                row["study"] == stage["study"] == original_studies.get(sha, row["study"]))


def save(path, rows):
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.chmod(0o600)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", type=Path, default=Path("data/audit"))
    opts = parser.parse_args()
    root, audit = opts.root, opts.audit
    output = root / "metadata"
    output.mkdir(exist_ok=True, mode=0o700)
    history, raw_study, groups = legacy(audit)
    native = load(audit / "full_native_manifest_20261113_v7/selected_source_groups.json")
    local, rejections = metab_candidates(audit, root, history, native)
    st = confirm_native(audit, root, native_records(audit, native))
    by_sha = {x["source_sha256"]: x for x in st}
    by_path = {x["path_sha256"]: x for x in local}
    scanned = list(lines(root / "joined.jsonl"))
    matched, duplicates = [], Counter()
    seen = {}
    for stage in scanned:
        sha = stage["source_sha256"]
        row = by_path.get(stage["path_sha256"]) or by_sha.get(sha)
        if row is None:
            continue
        if not verified(row, stage, raw_study):
            rejections[row["study"] + "_mismatch"] += 1
            continue
        identity = (row["study"], row["specimen_key"], row["polarity"], row["method_key"])
        require(seen.setdefault(sha, identity) == identity, "duplicate raw with conflicting identity")
        matched.append(row | stage)
        duplicates[sha] += 1
    save(output / "eligible.jsonl", local)
    save(output / "native_sha.jsonl", st)
    save(output / "joined_verified.jsonl", matched)
    summary = dict(original=groups, denied={s: groups[s] for s in sorted(EXCLUDED)},
                   n_original=len(raw_study), n_original_outside_denied=len(history),
                   eligible_paths=Counter(x["study"] for x in local),
                   eligible_native=Counter(x["study"] for x in st),
                   native_legacy_exact=sum(k in raw_study for k in by_sha),
                   staged_verified=Counter(x["study"] for x in matched),
                   staged_distinct=len(seen),
                   staged_duplicated_paths=sum(n-1 for n in duplicates.values()),
                   staged_original_overlap=Counter(raw_study[k] for k in seen if k in raw_study),
                   excluded_or_held=rejections)
    (output / "metadata_audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({k: v for k, v in summary.items() if k != "original"}, sort_keys=True))


if __name__ == "__main__":
    main()
