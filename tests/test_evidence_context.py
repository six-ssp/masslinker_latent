"""Synthetic articles and tampered locators. No external files or services."""
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence import EvidenceIndex
from masslinker_latent.evidence.context import lookup_context


def digest(text):
    return sha256(text.encode()).hexdigest()


@pytest.fixture
def index(tmp_path):
    dbfile = tmp_path / "synthetic.sqlite3"
    samples = [
        ("101", "Synthetic marker in serum and NSCLC. Mice without cultured cells.", "lung"),
        ("102", "Synthetic marker. PDAC in serum. Synthetic marker in serum and PDAC.", "pancreas"),
        ("103", "Synthetic marker in serum and PDAC.", "renal"),
        ("104", "Synthetic marker activates a plasma membrane in vitro. No xenografts.", None),
        ("105", "Synthetic marker activates plasma cells in breast carcinoma.", None),
        ("106", "Synthetic marker in serum-free conditions.", "unknown"),
    ]
    with closing(sqlite3.connect(dbfile)) as db:
        db.executescript("""
            CREATE TABLE pathway(hsa,disease);
            CREATE TABLE article(pmid,doi,license,abstract,abstract_text,digest,year);
            CREATE TABLE clinical_context(pmid,tumor,medium);
            CREATE TABLE evidence(hsa,pmid,role,field,ordinal,term,cue,sentence_sha);
            INSERT INTO pathway VALUES ('hsa00001',0),('hsa00002',1),('hsa00003',0);
        """)
        for pmid, body, group in samples:
            raw = "<p>" + body + "</p>"
            db.execute("INSERT INTO article VALUES (?,?,?,?,?,?,?)",
                       (pmid, "synthetic/" + pmid, "cc by", raw, body, digest(raw), 2025))
            if group:
                db.execute("INSERT INTO clinical_context VALUES (?,?,?)", (pmid, group, "serum"))
                fields = ("blood_phrase", "abstract_text", -1, "synthetic marker", "", "")
            else:
                fields = ("cancer_cue", "abstract", 0, "synthetic marker", "activates",
                          digest(body.split(". ")[0].rstrip(".") + "."))
            hsa = "hsa00003" if group == "unknown" else "hsa00001"
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)", (hsa, pmid, *fields))
        db.commit()
    with EvidenceIndex(dbfile, sha256(dbfile.read_bytes()).hexdigest()) as evidence:
        yield evidence


def test_rank_joint_first_sentence_and_role(index):
    records = lookup_context(index, "hsa00001", "serum", 5)
    assert tuple(r.citation for r in records) == index.lookup("hsa00001", "serum", 5)
    assert records[:3] == lookup_context(index, "hsa00001", "serum")
    assert [r.role for r in records] == ["blood_phrase"] * 3 + ["cancer_cue"] * 2
    assert [r.joint for r in records] == ["same_sentence", "abstract_only", "missing", "missing", "missing"]
    assert all(r.requires_manual_review and r.medium == "serum" for r in records)
    assert all(r.citation.index == 0 for r in records)
    assert lookup_context(index, "hsa00002", "serum") == ()
    with pytest.raises(FrozenInstanceError):
        records[0].requires_manual_review = False
    assert "Synthetic marker" not in json.dumps([asdict(r) for r in records])


def test_cues_are_literal_and_scoped(index):
    first, = lookup_context(index, "hsa00001", "serum", 1)
    assert first.sentence_flags == ()
    assert set(first.abstract_flags) == {"animal", "culture_or_vitro", "cell_word", "negative"}
    a, b = lookup_context(index, "hsa00001", "plasma")
    assert a.joint == "missing" and b.joint == "same_sentence"
    assert set(a.sentence_flags) == {"culture_or_vitro", "ambiguous_medium"}
    assert set(a.abstract_flags) == set(a.sentence_flags) | {"negative", "animal"}
    assert set(b.sentence_flags) == {"cell_word", "ambiguous_medium"}
    assert b.requires_manual_review and first.requires_manual_review


def test_queries_and_unknown_group_fail_closed(index):
    lookup_context(index, "hsa00001", "plasma", 1)
    for args in [("diagnosis", "serum"), ("hsa00001", "lung"), ("hsa00001", "serum", 11),
                 ("hsa00001", "plasma", True), ("hsa00001", "plasma", 1.0)]:
        with pytest.raises(ValueError):
            lookup_context(index, *args)
    with pytest.raises(ValueError, match="unknown article"):
        lookup_context(index, "hsa00003", "serum")
    with pytest.raises(TypeError):
        lookup_context(index, "hsa00001", "serum", tumor="lung")


@pytest.mark.parametrize("change", [{"abstract_sha256": "x"}, {"sentence_sha256": "x"},
                                    {"index": 1}, {"hsa": "hsa00003"}, {"role": "cancer_cue"},
                                    {"role": "unknown"}])
def test_reject_mutated_cache(index, monkeypatch, change):
    original, = index.lookup("hsa00001", "serum", 1)
    monkeypatch.setattr(index, "lookup", lambda *args: (replace(original, **change),))
    with pytest.raises(ValueError):
        lookup_context(index, "hsa00001", "serum", 1)
