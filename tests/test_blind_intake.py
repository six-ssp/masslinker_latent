from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

import pytest

from masslinker_latent.fm.evaluation.blind_intake import (
    header_summary, instrument_prefix, raw_directory, reconcile,
)


def archive(*entries):
    f = BytesIO()
    with ZipFile(f, "w", ZIP_DEFLATED) as z:
        z.writestr("folder/", b"")
        for name, content in entries:
            z.writestr(name, content)
    return f.getvalue()


@pytest.mark.parametrize("model, tsq, orbit, excluded", [
    ("TSQ8000 TRACE 1300 GC electron", True, False, 1),
    ("TSQ 8000 GC TRACE 1300 Q Exactive", True, True, 0),
    ("Orbitrap", False, True, 0),
    ("instrument not recorded", False, False, 0),
])
def test_not_a_file_extension_classifier(model, tsq, orbit, excluded):
    payload = ("Finnigan " + model).encode("utf-16-le")
    blob = archive(("folder/a.raw", payload))
    item, = raw_directory(blob, len(blob), [len(payload)])
    row = instrument_prefix(blob[item.header_offset:], item)
    assert (row["tsq"], row["orbit"]) == (tsq, orbit)
    row["id"] = "fixture"
    summary = header_summary([row], 2)
    assert summary["incompatible"] == excluded
    assert summary["missing"] == 1
    with pytest.raises(ValueError):
        header_summary([row, row], 2)
    with pytest.raises(ValueError):
        instrument_prefix(blob, item)


@pytest.mark.parametrize("name", ["../a.raw", "a.csv", "/a.raw"])
def test_reject_unsafe_members(name):
    blob = archive((name, b"x"))
    with pytest.raises(ValueError):
        raw_directory(blob, len(blob), [1])


def test_invalid_receipt_and_vendor():
    blob = archive(("a.raw", b"unknown"))
    with pytest.raises(ValueError):
        raw_directory(blob, len(blob), [900])
    item, = raw_directory(blob, len(blob), [7])
    with pytest.raises(ValueError):
        instrument_prefix(blob[item.header_offset:], item)


def test_reconcile_does_not_guess_or_promote_qc():
    r = reconcile(["tube01", "a", "b", "d", "e", "e"],
                  {"x": ["tube1.raw", "A.raw", "b.raw", "E.raw"],
                   "y": ["a.raw"], "pool": ["D.raw"]}, {"pool"})
    assert r["exact"] == 1 and r["unresolved"] == 5 and r["unassigned"] == 4
    assert r["duplicate_basenames"] == 1
    assert r["groups"][2] == dict(qc=True, files=1, exact=0)
    assert "tube" not in str(r)
