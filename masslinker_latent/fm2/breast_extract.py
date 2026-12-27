"""Label-free extraction for the fixed four-study positive MS1 evaluation set.

Call extract() with trusted private receipts in roster order. Only the Thermo
rows require an independently pinned converter and historical QC arrays.
Use assemble() once all rows have been verified. All outputs are private.
"""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .area import BINS, read_ms1, require

STUDIES = {"MTBLS8920": 57, "ST003936": 71, "ST004098": 65, "MSV000097229": 155}


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_roster(rows, ids, study):
    """Bind to the sealed evaluation roster, with no access to endpoint arrays."""
    require(len(ids) == len(study) == len(rows) == sum(STUDIES.values()), "count")
    require(Counter(study) == STUDIES and len(set(ids)) == len(ids), "cohort_counts")
    for r, h, group in zip(rows, ids, study):
        require(re.fullmatch("[0-9a-f]{64}", h) and h == r["sha256"], "original_hash")
        require(group == r["study"], "study_mismatch")


def _check_thermo(mzml, row, bounds):
    # This reproduces an old conversion receipt only. None of its arrays or
    # clocks enter the area reader, the QC gates or the stored model inputs.
    from ..mzml_threshold_sensitivity_v1 import inspect
    require(digest(row["native_path"]) == row["native_sha256"], "reference_hash")
    _, computed = inspect(mzml, bounds, ("positive", "negative"))
    with np.load(row["native_path"], allow_pickle=False) as ref:
        require(len(computed) == 6 and set(computed) == set(ref.files), "reference_schema")
        for key, data in computed.items():
            if key.startswith("negative_"):
                data = data[:, :1828]
            require(np.array_equal(data, ref[key]), "conversion_difference")


def _convert(path, row, work, converter, bounds):
    require(digest(path) == row["sha256"], "raw_hash")
    require(digest(converter) == row["converter_sha256"], "converter_hash")
    name = row["rawname"]
    require(Path(name).name == name and name.lower().endswith(".raw"), "raw_basename")
    local = work / name
    # Keep the source read-only from the converter's perspective and accept
    # source archives mounted on a separate filesystem.
    from shutil import copyfile
    copyfile(path, local)
    require(digest(local) == row["sha256"], "local_hash")
    env = dict(os.environ, HOME=str(work), TMPDIR=str(work),
               DOTNET_BUNDLE_EXTRACT_BASE_DIR=str(work.parent / "converter_cache"),
               DOTNET_PROCESSOR_COUNT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
               DOTNET_EnableDiagnostics="0", CUDA_VISIBLE_DEVICES="")
    args = [str(Path(converter).resolve()), f"--input={local}", f"--output_directory={work}",
            "--format=1", "--metadata=0", "--msLevel=1", "--warningsAreErrors"]
    process = subprocess.run(args, cwd=work, env=env, timeout=300, capture_output=True)
    require(process.returncode == 0 and digest(local) == row["sha256"], "conversion")
    mzml = local.with_suffix(".mzML")
    h = digest(mzml)
    _check_thermo(mzml, row, bounds)
    return mzml, h


def extract(row, *, scratch, converter=None, bounds=None):
    """Check the original and return only positive MS1 area plus a private receipt."""
    path = Path(row["path"])
    require(row["study"] in STUDIES and path.stat().st_size == row["size"], "source")
    thermo = row["study"] == "MSV000097229"
    with TemporaryDirectory(dir=Path(scratch).resolve()) as tmp:
        if thermo:
            mzml, h = _convert(path, row, Path(tmp), converter, bounds)
        else:
            mzml, h = path, row["sha256"]
        with mzml.open("rb") as f:
            area, qc = read_ms1(f, "positive", expected_sha256=h)
        for key in ("scans", "other_polarity"):
            if key in row:
                require(qc.get(key, 0) == row[key], "historical_scan_count")
        require(len(qc["functions"]) == 1, "unresolved_functions")
        qc.update(study=row["study"], original_sha256=row["sha256"],
                  verified_conversion=thermo, area_sha256=sha256(area.tobytes()).hexdigest())
        return area, qc


def assemble(rows, ids, study, results):
    """Reject missing, duplicated or reordered inputs, retaining QC flags as audit only."""
    validate_roster(rows, ids, study)
    require(len(results) == len(rows), "missing_results")
    matrix = np.empty((len(ids), BINS), np.float64)
    for i, (area, qc) in enumerate(results):
        require(qc["original_sha256"] == ids[i] and qc["study"] == study[i], "binding")
        require(area.shape == (BINS,) and area.dtype == np.float64, "area_schema")
        require(np.isfinite(area).all() and (area >= 0).all() and area.sum() > 0, "bad_area")
        require(sha256(area.tobytes()).hexdigest() == qc["area_sha256"], "area_hash")
        require(np.isclose(area.sum(), qc["tic"], atol=0, rtol=1e-10), "tic_difference")
        matrix[i] = area
    return {"ids": np.asarray(ids), "study": np.asarray(study), "area": matrix}
