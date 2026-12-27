"""Fail-closed visit consistency audit for the two positive RP extracts.

Only aggregate counts may leave this function. A common file code is a
technical cross-check, not evidence of identity, visit order or eligibility.
The absence of a collision cannot authorize release of an outcome table.
"""
import re


EXTRACTS = ("POSITIVE IONIZATION APOLAR EXTRACT", "POSITIVE IONIZATION POLAR EXTRACT")


def audit_rp_paths(rows):
    """Examine the MassIVE file listing without any model or clinical data."""
    tables = {label: {} for label in EXTRACTS}
    for row in rows:
        if row["collection"] != "raw":
            continue
        parts = row["file_descriptor"].split("/")
        if len(parts) < 4 or parts[0] != "f.MSV000092213" or parts[-1] != row["name"]:
            raise ValueError("unexpected raw descriptor")
        extract, visit, name = parts[-3:]
        if extract not in tables:
            if any("POSITIVE" in part.upper() for part in parts[1:-1]):
                raise ValueError("unexpected positive extract directory")
            continue
        if visit.upper() not in {"PRE", "POST", "CONTROL"}:
            raise ValueError("unrecognized visit")
        if not name.lower().endswith(".mzdata.xml"):
            raise ValueError("unexpected suffix")
        # Preserve case and leading zeros. No numeric rounding, fuzzy matching
        # or use of the polarity-looking suffix to choose a visit.
        code = name[:-len(".mzdata.xml")].split("_", 1)[0]
        if not re.fullmatch(r"[A-Za-z][0-9]+", code):
            raise ValueError("unrecognized technical code")
        if code in tables[extract]:
            raise ValueError("duplicate code within extract")
        tables[extract][code] = visit.upper()

    a, b = (tables[label] for label in EXTRACTS)
    shared = a.keys() & b.keys()
    if not shared:
        raise ValueError("cannot check cross-extract consistency")
    disagreements = [{a[k], b[k]} for k in shared if a[k] != b[k]]
    return dict(apolar=len(a), polar=len(b), shared=len(shared),
                different_visits=len(disagreements),
                pre_post=sum(v == {"PRE", "POST"} for v in disagreements),
                status="STOP_VISIT_CONFLICT" if disagreements else "REQUIRES_IDENTITY_REVIEW")


def require_consistency(rows):
    report = audit_rp_paths(rows)
    if report["different_visits"]:
        raise ValueError("STOP_VISIT_CONFLICT")
    return report
