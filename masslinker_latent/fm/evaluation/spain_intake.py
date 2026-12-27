"""MSV000092213 pre-unblinding amendment. Keep all row-level output private."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re

from .spain_visits import EXTRACTS

PANELS = ("POLAR", "APOLAR", "HILIC")
INVENTORY = "d08c2d16326c31765e06aa5f5c0b03d4573bb9e2aec2e5c676c3de11a33b894c"
HALT = "1b33bbec5b643d3f9906c373ed6bc771df2d12193c7ac38efb257e4ed41ea706"
RAG = "1cc34a1cf59213274bda9705421d6fe4ed1947370a8d94e8663d7a5d177df969"


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path, expected):
    require(not Path(path).is_symlink() and digest(path) == expected, "pin mismatch")


def put(path, obj, mode=0o400):
    data = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=1)+"\n").encode()
    with Path(path).open("xb") as f:
        os.fchmod(f.fileno(), mode)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256(data).hexdigest()


def amended_records(rows):
    """Return private tables and a public, label-free directory audit."""
    tables = {panel: {} for panel in PANELS}
    for row in rows:
        if row["collection"] != "raw":
            continue
        path = row["file_descriptor"]
        parts = path.split("/")
        require(len(parts) >= 4 and parts[0] == "f.MSV000092213"
                and parts[-1] == row["name"], "invalid archive path")
        folder, visit, name = parts[-3:]
        if folder in EXTRACTS:
            panel = ("APOLAR", "POLAR")[EXTRACTS.index(folder)]
            prefix = re.fullmatch(r"([A-Za-z][0-9]+)(?:_[^.]*)?\.mzdata\.xml", name, re.I)
        elif folder.upper() == "HILIC":
            panel = "HILIC"
            prefix = re.fullmatch(r"([A-Za-z]_[0-9]+)\.mzdata\.xml", name, re.I)
        else:
            require("NEGATIVE" in folder.upper(), "unrecognized archive arm")
            continue
        require(prefix is not None and visit.upper() in {"PRE", "POST", "CONTROL"},
                "unrecognized sample or visit")
        code = prefix[1].replace("_", "").upper()
        require(code not in tables[panel], "duplicate technical code")
        tables[panel][code] = (visit.upper(), sha256(path.encode()).hexdigest(), int(row["size"]))

    a, b = tables["POLAR"], tables["APOLAR"]
    conflicts = {k for k in a.keys() & b.keys() if a[k][0] != b[k][0]}
    require(len(conflicts) == 1, "amendment permits exactly one conflict")
    bad = next(iter(conflicts))
    require({a[bad][0], b[bad][0]} == {"PRE", "POST"}, "unexpected conflict type")
    audit = {}
    for panel, table in tables.items():
        n = len(table)
        # Do not match numeric substrings across unrelated letter namespaces.
        table.pop(bad, None)
        require(table and all((k[0], int(k[1:])) != (bad[0], int(bad[1:])) for k in table),
                "empty panel or ambiguous conflicting key")
        audit[panel] = dict(listed=n, removed=n-len(table), retained=len(table))
    audit["POLAR"]["exclusive"] = len(a.keys() - b.keys())
    audit["APOLAR"]["exclusive"] = len(b.keys() - a.keys())
    return tables, audit


def segregate(tables, checked):
    """Join only verified acquisitions, with technical-code uniqueness already enforced."""
    labels, roster, inputs = {}, {}, {}
    for panel in PANELS:
        base, follow, visits = {}, [], Counter()
        for visit, locator, n in tables[panel].values():
            entry = checked[locator]
            if entry.get("negative") is True:
                continue
            require(entry["cpp_checked"] is True and entry["bytes"] == n,
                    "unverified positive MS1")
            key = entry["sha256"]
            require(re.fullmatch("[a-f0-9]{64}", key) and key not in inputs,
                    "nonunique content or bad digest")
            inputs[key] = dict(locator=locator, mzml=entry["mzml_sha256"], scans=entry["scans"],
                               timestamp=entry["acquisition_time"])
            visits[visit] += 1
            if visit == "POST":
                follow.append(key)
            else:
                base[key] = int(visit == "PRE")
        require(all(visits[v] >= 10 for v in ("PRE", "CONTROL", "POST")), "N gate failed")
        roster[panel] = dict(baseline=sorted(base), followup=sorted(follow))
        labels[panel] = base
    return labels, roster, inputs


def seal_intake(root, listing):
    """One-way label writer. No score or spectrum arrays are visible here."""
    root = Path(root)
    private = root/"private"
    pin(listing, INVENTORY)
    pin(private/"halt.json", HALT)
    pin(root/"rag/denied.json", RAG)
    require(not (private/"outcomes_sealed.json").exists(), "already sealed")
    rows = json.loads(Path(listing).read_bytes())
    tables, audit = amended_records(rows)
    checked = {}
    for panel, table in tables.items():
        for _, locator, _ in table.values():
            mode = private/"raw"/(locator+".mode")
            if mode.exists():
                require(panel == "HILIC" and json.loads(mode.read_bytes())["negative"] is True,
                        "unexpected polarity")
                checked[locator] = {"negative": True}
            else:
                checked[locator] = json.loads((private/"decoded"/(locator+".json")).read_bytes())
        audit[panel]["eligible"] = sum(not checked[k].get("negative") for _, k, _ in table.values())
    labels, roster, inputs = segregate(tables, checked)
    pins = {"inputs.json": put(private/"inputs.json", inputs),
            "roster.json": put(private/"roster.json", roster),
            "outcomes_sealed.json": put(private/"outcomes_sealed.json", labels, mode=0)}
    return put(private/"intake.json", dict(technical=audit, pins=pins, minimum_passed=True,
                                          rag=RAG, halt=HALT, archive=INVENTORY))
