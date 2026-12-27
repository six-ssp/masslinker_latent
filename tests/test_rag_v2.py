"""Synthetic retrieval and provenance tests. No external resources."""
from contextlib import closing
from hashlib import sha256
import sqlite3

import pytest

from masslinker_latent.evidence.rag_v2 import DualTierRAG, RAG_FIELDS


def digest(text):
    return sha256(text.encode()).hexdigest()


A, B, C, D, E, F = [f"hsa9000{i}" for i in range(6)]
DENIED = dict(pmids=["801"], accessions=["ST900101"], previous=["ST900102"],
              dois=["10.9999/deny"])
PATHS = [
    dict(accession=code, official_name=name + " - Homo sapiens (human)",
         class_parts=["Human Diseases" if code == D else "Metabolism"])
    for code, name in zip((A, B, C, D, E, F), (
        "Amber cycle", "Blue conversion", "Copper relay", "Disease route",
        "Emerald transfer", "Fuchsia chain",
    ))
]


def library(tmp_path, papers, *, fault=None, wrong_class=False):
    path = tmp_path / "test.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE pathway(hsa TEXT, name TEXT, disease INTEGER);
            CREATE TABLE article(pmid TEXT PRIMARY KEY, doi, license, title, abstract,
                                 abstract_text, digest);
        """)
        for p in PATHS:
            db.execute("INSERT INTO pathway VALUES(?,?,?)",
                       (p["accession"], p["official_name"],
                        p["accession"] == D and not wrong_class))
        for key, title, text in papers:
            row = dict(pmid=key, doi="10.9999/" + key, license="cc0", title=title,
                       abstract=text, abstract_text=text.replace("<i>", "").replace("</i>", ""),
                       digest=digest(text))
            if fault:
                row.update(fault)
            db.execute("INSERT INTO article VALUES(?,?,?,?,?,?,?)", tuple(row.values()))
        db.commit()
    return path, sha256(path.read_bytes()).hexdigest()


def engine(tmp_path, papers, **kwargs):
    return DualTierRAG(*library(tmp_path, papers, **kwargs), pathways=PATHS, denied=DENIED)


def test_abstract_level_scope_and_retrace(tmp_path):
    abstract = "We sampled serum. The <i>amber cycle</i> is here."
    papers = [("100", "Other", abstract),
              ("101", "Other", "Plasma supports the amber cycle."),
              ("102", "Other", "Other amber cycle finding."),
              ("103", "Other", "The amber cycle and serum."),
              ("104", "Other", "The disease route and serum.")]
    with engine(tmp_path, papers) as db:
        hits = db.retrieve([D, A], "serum")
        assert [z["pmid"] for z in hits] == ["103", "100"]
        assert all(z.keys() == RAG_FIELDS and z["medium_match"] == "exact" for z in hits)
        assert [z["support_scope"] for z in hits] == ["same_sentence", "abstract"]
        assert hits[1]["abstract_sha256"] == digest(abstract)
        assert hits[1]["sentence_index"] == 1
        assert hits[1]["sentence_sha256"] == digest("The amber cycle is here.")
        assert db.verify([A, D], "serum", hits) == 2
        assert db.retrieve([A], "plasma")[0]["pmid"] == "101"
        assert db.retrieve([D], "serum") == []
        assert db.verify([D], "serum", []) == 0
        with pytest.raises(sqlite3.OperationalError):
            db._db.execute("DELETE FROM article")


def test_title_only_anchor_background_and_fallback(tmp_path):
    papers = [
        ("111", "Amber cycle analysis", "The specimen was plasma."),
        ("112", "Blue conversion analysis", "No medium identified."),
        ("113", "Other", "The copper relay was recorded."),
        ("114", "Other", "A second copper relay study."),
        ("115", "Other", "A pathway code hsa90005 is mentioned."),
    ]
    with engine(tmp_path, papers) as db:
        hits = db.retrieve([A, B, C, D, F], "serum")
        assert db.verify([A, B, C, D, F], "serum", hits) == 3
        assert hits[0]["medium_match"] == "related"
        assert hits[0]["support_scope"] == "pathway_title_only"
        assert hits[0]["evidence_tier"] == "biofluid_abstract"
        assert {z["hsa_id"] for z in hits[1:]} == {C, F}
        for r in hits[1:]:
            assert r["evidence_tier"] == "mechanism_background_only"
            assert r["medium_match"] == "none"
            assert r["requires_manual_review"] and r["forbid_individual_diagnosis"]


def test_card_deduplication_independent_of_rank_order(tmp_path):
    papers = [("121", "Other", "The amber cycle, serum and blue conversion."),
              ("122", "Other", "The amber cycle and serum."),
              ("123", "Other", "The amber cycle."),
              ("124", "Other", "A blue conversion study.")]
    with engine(tmp_path, papers) as db:
        hits = db.retrieve([A, B], "serum")
        assert hits == db.retrieve([B, A], "serum")
        assert {z["pmid"] for z in hits} == {"121", "122"}
        assert len(hits) == len({z["hsa_id"] for z in hits}) == 2


@pytest.mark.parametrize("word", [
    "Fetal bovine serum", "Plasma membranes", "Serum-free", "Cold plasma",
    "Serum starvation", "Plasma cells",
])
def test_non_blood_context_cannot_be_a_biofluid_hit(tmp_path, word):
    with engine(tmp_path, [("200", word, "Test of emerald transfer.")]) as db:
        assert db.retrieve([E], "serum")[0]["evidence_tier"] == "mechanism_background_only"


def test_excluded_records_are_not_retrievable_in_either_tier(tmp_path):
    papers = [
        ("801", "Blocked by PMID", "Serum and amber cycle."),
        ("802", "st-900101", "Amber cycle."),
        ("803", "Other", "Amber cycle ST900102."),
        ("804", "Other", "Prostatic studies and the amber cycle."),
        ("805", "Other", "Amber cycle in prostate samples."),
        ("806", "EDRN", "Serum and the amber cycle."),
        ("807", "Other", "Amber cycle linked to 10.9999/DENY."),
        ("808", "Other", "Consecutive words amber. Cycle without a phrase."),
    ]
    with engine(tmp_path, papers) as db:
        assert db.counts["searchable"] == 1
        assert db.retrieve([A], "serum") == []
        assert db.retrieve([A], "plasma") == []


@pytest.mark.parametrize("query", [
    ([], "serum"), ([A, A], "serum"), ([A, B, C, D, E, F], "plasma"),
    (["hsa99999"], "serum"), (["medical label"], "serum"), ([A], "positive"),
    ([A], "other cohort"), ([{"hsa": A}], "serum"), (A, "serum"),
])
def test_closed_query_interface(tmp_path, query):
    with engine(tmp_path, []) as db:
        with pytest.raises(ValueError):
            db.retrieve(*query)


def test_reject_tampering_and_missing_hits(tmp_path):
    with engine(tmp_path, [("501", "Other", "Amber cycle in serum.")]) as db:
        real = db.retrieve([A], "serum")
        for key in real[0]:
            value = real[0][key]
            changed = 1 if type(value) is bool else False if type(value) is int else "tampered"
            with pytest.raises(ValueError):
                db.verify([A], "serum", [{**real[0], key: changed}])
        for fake in ([], real * 2, [{**real[0], "extra": "unexpected"}]):
            with pytest.raises(ValueError):
                db.verify([A], "serum", fake)
        real[0].clear()
        assert db.verify([A], "serum", db.retrieve([A], "serum")) == 1


@pytest.mark.parametrize("fault", [
    {"license": "restricted"}, {"doi": ""}, {"digest": "bad"},
    {"abstract_text": "Unreliable."}, {"pmid": "malformed"},
])
def test_metadata_and_text_integrity_are_mandatory(tmp_path, fault):
    with pytest.raises(ValueError):
        engine(tmp_path, [("601", "Other", "Amber cycle.")], fault=fault)


def test_manifest_and_disease_mask_are_checked(tmp_path):
    path, actual = library(tmp_path, [], wrong_class=True)
    with pytest.raises(ValueError, match="digest"):
        DualTierRAG(path, "not the digest", pathways=PATHS, denied=DENIED)
    with pytest.raises(ValueError, match="disease"):
        DualTierRAG(path, actual, pathways=PATHS, denied=DENIED)
