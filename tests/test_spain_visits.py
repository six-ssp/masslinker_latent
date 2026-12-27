"""Synthetic filenames only."""
import pytest

from masslinker_latent.fm.evaluation.spain_visits import (
    EXTRACTS, audit_rp_paths, require_consistency,
)


def row(i, visit, code="X0000"):
    name = code + ("_TEST" if i else "_OTHER") + ".mzData.xml"
    folder = f"f.MSV000092213/example/raw/{EXTRACTS[i]}/{visit}"
    return dict(name=name, collection="raw", file_descriptor=folder+"/"+name)


@pytest.mark.parametrize("left,right,n", [("pre", "post", 1), ("CONTROL", "PRE", 0)])
def test_conflict_never_resolved_by_order(left, right, n):
    rows = [row(0, left), row(1, right), row(0, "PRE", "Z01"), row(1, "PRE", "Z01")]
    result = audit_rp_paths(rows)
    assert result == audit_rp_paths(reversed(rows))
    assert result == dict(apolar=2, polar=2, shared=2, different_visits=1,
                          pre_post=n, status="STOP_VISIT_CONFLICT")
    with pytest.raises(ValueError, match="^STOP_VISIT_CONFLICT$"):
        require_consistency(rows)


def test_matching_is_not_clearance():
    rows = [row(0, "PRE"), row(1, "pre"), row(0, "post", "X0")]
    result = require_consistency(rows)
    assert result["shared"] == 1
    assert result["status"] == "REQUIRES_IDENTITY_REVIEW"


@pytest.mark.parametrize("bad", [
    [row(0, "pre"), row(1, "unknown")],
    [row(0, "pre"), row(0, "post"), row(1, "pre")],
    [row(0, "pre"), row(1, "pre", "X0")],
    [row(0, "pre"), dict(row(1, "pre"), name="unrelated")],
    [row(0, "pre"), row(1, "pre", "X")],
    [],
])
def test_inconsistent_listing_rejected(bad):
    with pytest.raises(ValueError):
        require_consistency(bad)
