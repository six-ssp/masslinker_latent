"""Orchestrate the supplied encoder without loading cloud raw data locally.

Filter XML to explicit MS1 + requested polarity before calling the original
parser, which does not perform that filtering itself. No change to RBF fitting.
"""
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
import xml.etree.ElementTree as ET

from .data import collapse_groups, read_manifest, read_xlsx
from .schema import fingerprint, read_csv, save_json, write_csv


def tag(e):
    return e.tag.rsplit("}", 1)[-1]


def expand_refs(element, refs):
    for parent in element.iter():
        for child in list(parent):
            if tag(child) == "referenceableParamGroupRef":
                name = child.attrib["ref"]
                if name not in refs:
                    raise ValueError(f"Unknown referenceableParamGroup {name}")
                for cv in refs[name]:
                    parent.append(copy.deepcopy(cv))
                parent.remove(child)


def filter_ms1(source, destination, polarity, *, normalize_mzxml_peak_namespace=False):
    if polarity not in {"positive", "negative"}:
        raise ValueError("Explicit positive/negative polarity required")
    refs, counts, fmt = {}, {"scans":0, "kept":0, "other_level":0, "other_polarity":0}, None
    ET.register_namespace("", "http://psi.hupo.org/ms/mzml")
    # Reject unsupported compression instead of silently producing empty peaks.
    numpress = {"MS:1002312", "MS:1002313", "MS:1002314", "MS:1002746", "MS:1002747", "MS:1002748"}
    with open(destination, "wb") as out:
        for event, element in ET.iterparse(source, events=("start", "end")):
            name = tag(element)
            if event == "start":
                if fmt is None and name in {"mzML", "mzXML"}:
                    fmt = name
                    opening = '<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>' if fmt == "mzML" else '<mzXML><msRun>'
                    out.write(opening.encode())
                continue
            if name == "referenceableParamGroup":
                refs[element.attrib["id"]] = [copy.deepcopy(c) for c in element]
                element.clear()
            if fmt == "mzML" and name == "spectrum":
                expand_refs(element, refs)
                cv = {c.attrib.get("accession"):c.attrib for c in element if tag(c) == "cvParam"}
                counts["scans"] += 1
                if "MS:1000511" not in cv:
                    raise ValueError("Spectrum missing explicit MS level")
                if cv["MS:1000511"].get("value") != "1":
                    counts["other_level"] += 1
                else:
                    pos, neg = "MS:1000130" in cv, "MS:1000129" in cv
                    if pos == neg:
                        raise ValueError("MS1 spectrum has missing/ambiguous polarity")
                    if pos != (polarity == "positive"):
                        counts["other_polarity"] += 1
                    else:
                        all_cv = [c.attrib for c in element.iter() if tag(c) == "cvParam"]
                        if any(c.get("accession") in numpress for c in all_cv):
                            raise ValueError("MS-Numpress unsupported by supplied encoder; convert to float32/64 + optional zlib")
                        times = [c for c in all_cv if c.get("accession") == "MS:1000016"]
                        if not times or not times[0].get("value"):
                            raise ValueError("MS1 scan missing retention time")
                        for e in element.iter():
                            if tag(e) == "cvParam" and e.attrib.get("accession") == "MS:1000016":
                                unit = e.attrib.get("unitAccession")
                                if unit == "UO:0000031":
                                    e.set("unitName", "minute")
                                elif unit == "UO:0000010":
                                    e.set("unitName", "second")
                                elif e.attrib.get("unitName") not in {"minute", "min", "second", "s"}:
                                    raise ValueError("Unsupported/missing retention-time unit")
                        out.write(ET.tostring(element, encoding="utf-8"))
                        counts["kept"] += 1
                element.clear()
            elif fmt == "mzXML" and name == "scan":
                counts["scans"] += 1
                level, sign = element.attrib.get("msLevel"), element.attrib.get("polarity")
                if level is None:
                    raise ValueError("Scan missing explicit MS level")
                if level != "1":
                    counts["other_level"] += 1
                elif sign not in {"+", "-"}:
                    raise ValueError("Scan missing polarity")
                elif (sign == "+") != (polarity == "positive"):
                    counts["other_polarity"] += 1
                else:
                    scan = ET.Element("scan", element.attrib)
                    rt = element.attrib.get("retentionTime", "")
                    match = re.fullmatch(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", rt)
                    if not match or not any(match.groups()):
                        raise ValueError("Invalid mzXML retention time")
                    h, m, s = [float(v or 0) for v in match.groups()]
                    scan.set("retentionTime", f"PT{3600*h+60*m+s}S")
                    peaks = next((c for c in element if tag(c) == "peaks"), None)
                    if peaks is None:
                        raise ValueError("MS1 scan has no direct peaks element")
                    copied_peaks = copy.deepcopy(peaks)
                    if normalize_mzxml_peak_namespace:
                        # The supplied C++ mzXML parser finds literal <peaks and
                        # does not decompress mzXML binary arrays. Preserve the
                        # payload and all attributes for its supported format.
                        if peaks.attrib.get("compressionType", "none") != "none":
                            raise ValueError("mzxml_peak_namespace_v1 requires uncompressed mzXML peaks")
                        copied_peaks.tag = "peaks"
                    scan.append(copied_peaks)
                    out.write(ET.tostring(scan, encoding="utf-8"))
                    counts["kept"] += 1
                element.clear()
        if fmt is None:
            raise ValueError("Expected uncompressed mzML or mzXML; vendor RAW must first pass through MSConvert")
        out.write(b"</spectrumList></run></mzML>" if fmt == "mzML" else b"</msRun></mzXML>")
    if counts["kept"] < 2:
        raise ValueError(f"Fewer than 2 usable MS1 scans: {counts}")
    return counts


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encoder_intensity_args(executable, threshold):
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('intensity_min must be finite and nonnegative')
    # The supplied Windows binary predates this option. Passing the option to
    # it can turn its numeric argument into data_dir. Both versions default to 1000.
    if threshold == 1000.0:
        return []
    usage = subprocess.run([str(executable)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=10, check=False)
    if b'--intensity-min' not in usage.stdout:
        raise ValueError('Encoder does not support --intensity-min; rebuild from the updated source')
    return ['--intensity-min', str(threshold)]


def encode_manifest(manifest, executable, data_dir, schema, output, method="ridge", workers=1, timeout=21600, intensity_min=1000.0,
                    filter_strategy="strict_ms1_v1"):
    # Keep the default identity exactly compatible with existing verified caches.
    # Compatibility fixes are opt-in and must never reuse a differently filtered cache.
    if filter_strategy == "strict_ms1_v1":
        spectrum_filter, filter_identity = filter_ms1, {"filter_version": 1}
    elif filter_strategy == "explicit_optical_spectrum_skip_v1":
        from .optical_filter import FILTER_COMPATIBILITY_ID, filter_ms1_optical
        spectrum_filter = filter_ms1_optical
        filter_identity = {"filter_version": 2, "filter_compatibility_id": FILTER_COMPATIBILITY_ID}
    elif filter_strategy == "mzxml_peak_namespace_v1":
        spectrum_filter = partial(filter_ms1, normalize_mzxml_peak_namespace=True)
        filter_identity = {"filter_version": 3, "filter_compatibility_id": "mzxml_peak_namespace_v1"}
    elif filter_strategy == "mzxml_lossless_zlib_v1":
        from .mzxml_filter import filter_ms1_lossless_mzxml
        spectrum_filter = filter_ms1_lossless_mzxml
        filter_identity = {"filter_version": 4, "filter_compatibility_id": "mzxml_lossless_zlib_v1"}
    else:
        raise ValueError(f"Unknown filter_strategy: {filter_strategy}")
    if workers < 1 or timeout <= 0:
        raise ValueError("workers and timeout must be positive")
    executable, data_dir, output = Path(executable).resolve(), Path(data_dir).resolve(), Path(output).resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    intensity_args = encoder_intensity_args(executable, intensity_min)
    rows = read_csv(manifest)
    required = {"sample_id", "study_id", "subject_id", "polarity", "raw_path", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Raw manifest requires {sorted(required)}")
    if len({r['sample_id'] for r in rows}) != len(rows) or any(not r['sample_id'] for r in rows):
        raise ValueError("sample_id must be present and unique")
    source_views = set()
    for r in rows:
        source = Path(r['raw_path'])
        if not source.is_absolute():
            source = Path(manifest).resolve().parent/source
        view = (str(source.resolve()), r['polarity'].strip())
        if view in source_views:
            raise ValueError(f"Duplicate source file + polarity: {view}. Review duplicated catalog records first.")
        source_views.add(view)
    output.mkdir(parents=True, exist_ok=True)
    identity = {"exe_sha256":file_hash(executable), "method":method, "intensity_min":float(intensity_min), "schema_id":schema["schema_id"],
                "data_hashes":{p.name:file_hash(p) for p in (data_dir/"compounds.csv", data_dir/"pathways.csv", data_dir/"pathway_ids.txt")},
                **filter_identity}
    def one(row):
        row = {k:v.strip() for k,v in row.items()}
        src = Path(row["raw_path"])
        if not src.is_absolute():
            src = Path(manifest).resolve().parent/src
        if src.suffix.lower() not in {".mzml", ".mzxml"}:
            raise ValueError("raw_path must point to converted mzML/mzXML, not vendor RAW")
        stat = src.stat()
        key = fingerprint(row["sample_id"])[:24]
        sample_dir = output/"encoded"/key
        sample_dir.mkdir(parents=True, exist_ok=True)
        target, done = sample_dir/"sample"/"sample.xlsx", sample_dir/"complete.json"
        provenance = {**identity, "source":str(src.resolve()), "size":stat.st_size,
                      "mtime_ns":stat.st_mtime_ns, "polarity":row["polarity"]}
        if done.exists() and target.exists():
            previous = json.loads(done.read_text(encoding="utf-8"))
            if previous["provenance"] != provenance:
                raise ValueError("Existing encoding has different source/version/options; choose a new output directory")
            if previous.get("xlsx_sha256") != file_hash(target):
                raise ValueError("Existing encoded file checksum changed")
            return {**row, "encoded_path":str(target)}, "skipped_verified"
        with tempfile.TemporaryDirectory(prefix="input_", dir=sample_dir) as tmp:
            staged = Path(tmp)/("sample"+src.suffix.lower())
            scans = spectrum_filter(src, staged, row["polarity"])
            fresh_output = Path(tmp)/"result"
            fresh_output.mkdir()
            command = [str(executable), str(tmp), str(fresh_output), row["polarity"], str(data_dir), "--method", method, *intensity_args]
            with (sample_dir/"encoder.log").open("wb") as log:
                proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            fresh_xlsx = fresh_output/"sample"/"sample.xlsx"
            if proc.returncode or not fresh_xlsx.exists():
                raise RuntimeError(f"Encoder return={proc.returncode}; inspect {sample_dir/'encoder.log'}")
            x, valid = collapse_groups(read_xlsx(fresh_xlsx, schema), schema)
            target.parent.mkdir(exist_ok=True)
            fresh_xlsx.replace(target)
            save_json(done, {"provenance":provenance, "scans":scans, "xlsx_sha256":file_hash(target),
                             "observed_signals":int(valid.sum()), "zero_signal_fraction":float((x == 0).all(-1).mean())})
        return {**row, "encoded_path":str(target)}, "encoded"
    success, failures, states = {}, [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(one,r):r for r in rows}
        completed = 0
        for future in as_completed(pending):
            row = pending[future]
            completed += 1
            try:
                result, status = future.result()
                success[row["sample_id"]] = result
                states[row["sample_id"]] = status
                event = {"sample_id":row["sample_id"], "status":status}
            except Exception as exc:
                failures.append({"sample_id":row["sample_id"], "error":str(exc)})
                event = {"sample_id":row["sample_id"], "status":"failed", "error":str(exc)}
            with (output/"encode_events.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(event,ensure_ascii=False)+"\n")
            if completed % 100 == 0 or completed == len(rows):
                save_json(output/"encode_report.json", {"completed":len(success), "failed":failures, "status":states})
            print(f"Encoding completed {len(success)}/{len(rows)}, failed {len(failures)}", flush=True)
    if success:
        write_csv(output/"encoded_manifest.csv", [success[r["sample_id"]] for r in rows if r["sample_id"] in success])
    if failures:
        raise RuntimeError(f"{len(failures)} encodings failed; inspect encode_report.json and rerun (verified outputs are reused)")
    return {"encoded_manifest":str(output/"encoded_manifest.csv"), "records":len(success)}


def draft_manifest(mapping_csv, info_csv, output, prefix_from=None, prefix_to=None):
    """Create a REVIEW draft. Do not guess patient IDs or turn inferred groups into truth."""
    if bool(prefix_from) != bool(prefix_to):
        raise ValueError("Both path-prefix options must be provided together")
    infos, rows, rejected = {}, [], []
    def basename(p):
        return p.replace("\\", "/").rsplit("/",1)[-1]
    for r in read_csv(info_csv):
        match = re.search(r"MTBLS\d+", r["matched_s_file"])
        if not match:
            raise ValueError("Cannot infer study ID from matched_s_file")
        key = (match.group(), basename(r["assay_file"]), r["assay_row_index"])
        if key in infos:
            raise ValueError(f"Duplicate sample metadata key {key}")
        infos[key] = r
    normalize = {"positive":"positive", "negative":"negative", "positive scan":"positive",
                 "negative scan":"negative", "postive":"positive", "negtive":"negative"}
    for r in read_csv(mapping_csv):
        key = (r["study_id"], basename(r["assay_file"]), r["assay_row_index"])
        s = infos[key]
        if r["sample_name"] != s["sample_name"]:
            raise ValueError(f"Sample name mismatch at {key}")
        if not r["mzml_file_path"]:
            rejected.append({"key":list(key), "reason":"No converted mzML path", "status":r["status"]})
            continue
        path = r["mzml_file_path"]
        if prefix_from:
            canonical, prefix = path.replace("\\", "/"), prefix_from.replace("\\", "/").rstrip("/")
            if not (canonical == prefix or canonical.startswith(prefix+"/")):
                raise ValueError(f"Path not under requested prefix: {path}")
            path = prefix_to.rstrip("/\\")+canonical[len(prefix):]
        rows.append({"sample_id":f"{key[0]}_{fingerprint(key)[:16]}", "study_id":key[0],
                     "subject_id":"", "subject_id_candidate":s.get("sample_id", ""),
                     "sample_name":s["sample_name"], "polarity":normalize.get(s["polarity"].lower(), ""),
                     "polarity_raw":s["polarity"], "raw_path":path, "label":"", "label_raw":s.get("group", ""),
                     "group_source":s.get("group_source", ""), "split":""})
    if not rows:
        raise ValueError("No converted mzML records")
    write_csv(output, rows)
    views = [(r['raw_path'],r['polarity']) for r in rows]
    save_json(str(output)+".report.json", {"draft_records":len(rows), "excluded":rejected,
              "repeated_file_polarity_records":len(views)-len(set(views)),
              "review_required":["subject_id", "label", "polarity", "duplicate raw_path", "cloud paths"]})
    return {"draft_records":len(rows), "excluded":len(rejected), "review_required":True}
