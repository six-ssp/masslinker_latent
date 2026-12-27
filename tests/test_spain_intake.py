"""Small synthetic manifests and isolated scan streams. No outcome archive needed."""
from hashlib import sha256

import numpy as np
import pytest

from masslinker_latent.fm.evaluation.spain_intake import (
    PANELS, amended_records, put, segregate,
)
from masslinker_latent.fm.evaluation.spain_visits import EXTRACTS
from scripts.m5_spain_prepare import range_evidence, sidecar


def sample(panel, code, visit):
    directory = dict(POLAR=EXTRACTS[1], APOLAR=EXTRACTS[0], HILIC="HILIC")[panel]
    root = "f.MSV000092213/synthetic/" + directory
    name = (code[0]+"_"+code[1:] if panel == "HILIC" else code+"_X")+".mzdata.xml"
    return dict(name=name, file_descriptor="/".join([root, visit, name]), collection="raw", size=1)


def fixture():
    rows = []
    for p in PANELS:
        rows.append(sample(p, "Q00", "PRE" if p != "APOLAR" else "POST"))
        for n in range(30):
            rows.append(sample(p, "X"+str(n), ("PRE", "POST", "CONTROL")[n//10]))
    rows.append(sample("APOLAR", "A44", "CONTROL"))
    return rows


def checked(tables):
    return {key: dict(cpp_checked=True, bytes=1, sha256=sha256(key.encode()).hexdigest(),
                      mzml_sha256="a"*64, scans=2, acquisition_time=None)
            for t in tables.values() for _, key, _ in t.values()}


def test_unique_conflict_also_dropped_from_hilic():
    rows = fixture()
    tables, audit = amended_records(rows)
    assert all("Q00" not in t for t in tables.values())
    assert [audit[p]["removed"] for p in PANELS] == [1, 1, 1]
    assert audit["APOLAR"]["exclusive"] == 1
    assert audit["POLAR"]["retained"] == 30
    y, r, inp = segregate(tables, checked(tables))
    assert len(inp) == 91 and sum(y["POLAR"].values()) == 10
    assert r["POLAR"]["baseline"] == sorted(y["POLAR"])
    assert set(r["POLAR"]["followup"]).isdisjoint(y["POLAR"])
    other, _ = amended_records(rows[::-1])
    assert segregate(other, checked(other)) == (y, r, inp)


def test_fail_closed_duplicates_additional_conflicts_missing_arm_and_short_cell():
    rows = fixture()
    for bad in (rows+[rows[0]], rows[1:], rows+[sample("POLAR", "A44", "PRE")]):
        with pytest.raises(ValueError):
            amended_records(bad)
    tables, _ = amended_records(rows)
    status = checked(tables)
    status[tables["HILIC"]["X0"][1]] = {"negative": True}
    with pytest.raises(ValueError, match="N gate"):
        segregate(tables, status)


def test_no_clobber(tmp_path):
    p = tmp_path/"private"
    put(p, {"a": 1})
    with pytest.raises(FileExistsError):
        put(p, {"a": 2})
    assert p.stat().st_mode & 0o777 == 0o400


def test_positive_area_overlaps_are_not_counted_twice():
    stream = [(float(i), np.array([5., 6., 7., 8., 9.]),
               np.array([1., 1000., 1001., 2., -4.], dtype="f4")) for i in range(2)]
    signals, qc = sidecar(stream, np.array([[5., 7.5], [6., 8.], [8., 9.]]), None)
    assert signals["strong"].tolist() == [2, 2, 0]
    assert qc["in_window"] == pytest.approx(2001 / 2004)
    assert qc["scans"] == 2 and qc["coverage"] == 3


def test_do_not_use_varying_peak_extrema_as_range(tmp_path):
    p = tmp_path/"synthetic"
    scan = b'<spectrumInstrument mzRangeStart="50" mzRangeStop="1000"/>'
    p.write_bytes(scan*2)
    assert range_evidence(p) == (50., 1000.)
    p.write_bytes(scan+scan.replace(b"50", b"51"))
    assert range_evidence(p) is None


def test_only_three_technical_directories_are_eligible():
    from scripts.m5_spain_transfer import candidates
    rows = fixture()
    negative = sample("POLAR", "Z44", "PRE")
    negative["file_descriptor"] = negative["file_descriptor"].replace(EXTRACTS[1], "NEGATIVE MODE")
    targets = candidates(rows + [negative, {"collection": "ccms_parameters"}])
    assert len(targets) == len(rows)
    assert all(path.startswith("/v05/MSV000092213/") for path, _ in targets.values())
    with pytest.raises(ValueError):
        candidates(rows + [rows[0]])
    with pytest.raises(ValueError):
        candidates([dict(negative, file_descriptor=negative["file_descriptor"]+"\n")])


def test_truncated_transfer_never_published(tmp_path):
    from scripts.m5_spain_transfer import download

    class Mock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def size(self, *args):
            return 123

        def noop(self, *args):
            return self

        voidcmd = transfercmd = settimeout = unwrap = voidresp = noop

        def recv(self, n):
            return b""

    path = tmp_path/"synthetic.xml"
    with pytest.raises(ValueError, match="incomplete"):
        download(Mock(), "fake", 123, path)
    assert not path.exists() and not path.with_suffix(".json").exists()
