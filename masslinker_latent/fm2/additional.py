"""Rebuild the supplemental CPU-only intake from local, pre-audited receipts.

Run from the project root with python -m masslinker_latent.fm2.additional
--root <private-workspace>. The prior source registries, technical QA receipts
and instrument files remain private. The complete catalogue still goes through
pack.join for raw-digest, area, identity and quality checks before admission.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from .area import Totals, require
from .workers import inspect, key, validate

# The first six entries identify the original technical inventories. The
# count is the number of acquisitions, including controls removed below.
ASSAYS = {
    "ST000292": (3, 105, "blood_candidate_metadata_resolution", "plasma"),
    "ST000552": (1, 80, "blood_candidate_metadata_resolution", "plasma"),
    "ST000919": (1, 140, "ST000919_inventory", "plasma"),
    "ST001849": (1, 2800, "large_blood_metadata", "plasma"),
    "ST004826": (1, 330, "large_blood_metadata", "plasma"),
    "ST005390": (1, 240, "next_orbitrap_metadata", "serum"),
}
DIRECT = set(ASSAYS) | {"ST001814", "ST004066"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def relative(raw):
    # Historical receipts use disk-specific mount prefixes. Keep exactly
    # the project-relative key already used by the parallel CPU reader.
    pieces = raw.split("/data/audit/")
    require(len(pieces) == 2, "unknown_archive")
    suffix = Path(pieces[1])
    require(not suffix.is_absolute() and ".." not in suffix.parts, "invalid_archive")
    return Path("data/audit") / suffix


def metadata(study, path, source, polarity, medium, specimen, *, subject=None,
             omics="metabolomics", coverage=(False, False, False), repeated=False):
    require(study in DIRECT and specimen and re.fullmatch(r"[a-f0-9]{64}", source), "registry")
    validate({"study": study, "path": str(path)})
    require(polarity in {"positive", "negative"}, "polarity")
    require(medium in {"plasma", "serum"} and omics in {"metabolomics", "lipidomics"}, "matrix")
    has_age, has_sex, has_gender = coverage
    sample = key(study + "|" + specimen)
    method = key(study + "|method|" + omics)
    return dict(study=study, path_sha256=key(str(path)), source_sha256=source,
                specimen_key=sample, subject_key=key(study + "|" + subject) if subject else None,
                method_key=method, repeat_key=key(sample + "|" + method + "|" + polarity) if repeated else None,
                polarity=polarity, medium=medium, omics=omics, has_age=has_age,
                has_sex=has_sex, has_gender=has_gender)


def available(sample):
    """Only existence flags survive. Do not infer age from age at onset."""
    aux = sample.get("Additional sample data", {})
    try:
        age = float(aux.get("Age (years)"))
    except (ValueError, TypeError):
        age = 0.
    def observed(value):
        return str(value).strip().lower() in {"male", "m", "female", "f"}
    return (0 < age <= 112, observed(aux.get("Sex")), observed(sample.get("Factors", {}).get("Gender")))


def annotations(study, registry, matrix):
    root = Path("data/audit") / (registry + "_20261114_v1")
    if study != "ST000919":
        root /= study
    result = defaultdict(set)
    for file in sorted(root.glob("AN*_mwtab.json")):
        if study == "ST004826" and file.stem.split("_")[0] not in ("AN008166", "AN008167"):
            continue
        sheet = read(file)
        require(sheet["SUBJECT"]["SUBJECT_SPECIES"] == "Homo sapiens", "species")
        require(sheet["CHROMATOGRAPHY"]["CHROMATOGRAPHY_TYPE"] in ("Reversed phase", "HILIC"), "method")
        require(sheet["MS"]["INSTRUMENT_TYPE"] in ("Orbitrap", "QTOF"), "instrument")
        require(any(matrix in str(sheet.get(k)).lower() for k in ("COLLECTION", "SAMPLEPREP")), "medium")
        for row in sheet["SUBJECT_SAMPLE_FACTORS"]:
            result[row["Sample ID"]].add(available(row))
    require(bool(result), "no_metadata")
    return result


def originals():
    for study, (version, n, registry, medium) in ASSAYS.items():
        directory = Path(f"data/audit/{study}_full_20261114_v{version}")
        jobs = read(directory / "completed_products.json")
        require(len(jobs) == n, "incomplete_study")
        ann = annotations(study, registry, medium)
        for r in jobs:
            job = r["job"]
            if job["role"] != "biological_candidate":
                continue
            if study == "ST004826":
                require(job["method_key"] in ("plasma_pos", "plasma_neg"), "not_plasma")
            require(not re.search("qc|blank|pooled", job["raw_file"], re.I), "technical_control")
            folder = relative(r["folder"])
            require(digest(folder / "record.json") == r["record_sha256"], "source_receipt")
            path, = (x for x in folder.iterdir() if x.suffix.lower() in (".mzml", ".mzxml"))
            values = ann.get(job["sample_key"].split("::")[-1], set())
            require(study == "ST004826" or bool(values), "unknown_specimen")
            yield metadata(study, path, r["raw_sha256"], job["polarity"], medium, job["sample_key"],
                           subject=job["subject_key"], coverage=next(iter(values)) if len(values) == 1
                           else (False, False, False), omics="lipidomics" if job.get("method_key", "").startswith(
                               "lipid_") else "metabolomics",
                           repeated=study == "ST000292" and job["same_sample_polarity_acquisitions"] == 2)
    source = Path("data/audit/ST001814_cohort_conversion_20261025_v2/conversion_progress.json")
    pointers = read(source)["receipts"]
    require(len(pointers) == 156, "conversion_count")
    for pointer in pointers:
        receipt = relative(pointer["receipt"])
        require(digest(receipt) == pointer["sha256"], "conversion_digest")
        row = read(receipt)
        require(row["no_peaks_or_scans_removed"] and row["independent_roundtrip_exact"]
                and row["xsd_valid"], "lossy_conversion")
        sample = Path(row["raw_directory"]).stem
        require("Parkinson_Plasma_LCMS" in row["raw_directory"]
                and not re.search("qc|blank|pool", sample, re.I), "unregistered_material")
        # Never select the paired, filtered mzML or any preflight test files.
        sign = {"pos": "positive", "neg": "negative"}[row["polarity"]]
        yield metadata("ST001814", relative(row["mzml"]), row["mzml_sha256"], sign, "plasma", sample)


def save(out, row, signals, info, archive):
    require(info["sha256"] == row["source_sha256"], "source_sha")
    require(set(signals) == {row["polarity"]}, "measured_polarity")
    info["mtime"] = archive.stat().st_mtime_ns
    out.mkdir(mode=0o700, exist_ok=True)
    path = out / (row["path_sha256"] + ".npz")
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, meta=json.dumps(info, sort_keys=True), **signals)
    tmp.replace(path)


def plasma(root):
    directory = Path("data/audit/ST004066_PDAC_plasma_20261124_v1")
    registration = read(directory / "encoding/local_QA_acquisition_registration.json")
    binding = directory / "encoding/archive_bindings.json"
    archive = directory / "ST004066_human_untarget.zip"
    pin, = (value for name, value in registration["pins"].items() if name.endswith(binding.name))
    require(digest(binding) == pin and digest(archive) == registration["archive_sha256"], "archive_digest")
    summary = read(directory / "metadata/summary.json")
    require(summary["study_id"] == "ST004066" and summary["species"] == "Homo sapiens"
            and summary["analysis_type"] == "LC-MS" and "untargeted" in summary["study_title"].lower(), "study")
    sources = read(directory / "metadata/factors.json")
    biological = {r["mb_sample_id"] for r in sources.values() if r["sample_source"] == "human_plasma"}
    members = read(binding)["members"]
    # The technical registry is restricted to the complete MS1-bearing
    # members. No additional views are substituted for truncated files.
    require(len(biological) == 207 and len(members) == 454 and len(registration["rows"]) == 229, "roster")
    with ZipFile(archive) as bundle:
        for identifier, receipt in registration["rows"].items():
            member = members[identifier]
            require(member["accession"] in biological and member["polarity"] == receipt["polarity"], "binding")
            row = metadata("ST004066", str(archive) + "!" + member["path"], receipt["source_sha256"],
                           receipt["polarity"], "plasma", member["accession"])
            with bundle.open(member["path"]) as stream:
                signals, info = inspect(stream)
            require(info["size"] == member["bytes"], "short_member")
            save(root / "zipstage", row, signals, info, archive)
            yield row


def export(path, rows, expected):
    rows = list(rows)
    require(len(rows) == expected == len({r["path_sha256"] for r in rows})
            == len({r["source_sha256"] for r in rows}), "archive_count_or_alias")
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    output = args.root / "metadata"
    output.mkdir(parents=True, exist_ok=True)
    export(output / "new.jsonl", originals(), 3833)
    export(output / "zip.jsonl", plasma(args.root), 229)
