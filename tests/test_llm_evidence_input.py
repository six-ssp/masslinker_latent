"""Synthetic local-only regression tests for the sealed-card projection."""
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence.rag_v2 import DualTierRAG
from masslinker_latent.llm.evidence_input import approved, project


def digest(s):
    return sha256(s.encode()).hexdigest()


IDS = ("hsa90100", "hsa90101", "hsa90102")
QUOTES = ("Serum amber cycle markers were measured.", "The blue pathway links two enzymes.")
PATHS = [dict(accession=key, official_name=label, class_parts=[class_name])
         for key, label, class_name in zip(
             IDS, ("Amber cycle", "Blue pathway", "Unwanted name"),
             ("Metabolism", "Metabolism", "Human Diseases"))]
DENIED = dict(pmids=["548"], accessions=["ST999991"], previous=["ST999992"],
              dois=["10.9999/blocked"])


@pytest.fixture
def sealed(tmp_path):
    file = tmp_path / "mock.sqlite3"
    db = sqlite3.connect(file)
    db.executescript("""
        CREATE TABLE pathway(hsa TEXT, name TEXT, disease INTEGER);
        CREATE TABLE article(pmid TEXT, doi, license, title, abstract, abstract_text, digest);
    """)
    for p in PATHS:
        db.execute("INSERT INTO pathway VALUES(?,?,?)",
                   (p["accession"], p["official_name"], p["accession"] == IDS[2]))
    for n, text in enumerate(QUOTES):
        db.execute("INSERT INTO article VALUES(?,?,?,?,?,?,?)",
                   (str(n+10), "10.9999/test" + str(n), "cc0",
                    "Sensitive title", text, text, digest(text)))
    db.commit()
    db.close()
    with DualTierRAG(file, sha256(file.read_bytes()).hexdigest(),
                     pathways=PATHS, denied=DENIED) as rag:
        flags = dict(gate_source_ood=False, cross_medium_shift=True, low_coverage=False,
                     possible_mz_truncation=False, fullspec_source_ood=True,
                     defer_interpretation=True)
        card = dict(
            schema_version="spectral_evidence_card_v2", model_id="m2_A0_frozen",
            acquisition=dict(medium="serum", hospital="hidden"), card_id="hidden",
            sample_id="hidden", diagnosis="hidden", cohort="hidden",
            quantitative_summary=dict(
                track1_pathway_gate=dict(z_g=1.), track2_fullspec_intensity=dict(z_b_ref10_mean=-.5),
                joint_a0=dict(score_ref10=.25), track_agreement="discordant", margin_band="middle",
                qc_and_scope_flags=flags, primary_track="ref10"),
            attributions=dict(
                track1_pathways=[dict(hsa_id=h, annotation_only=h == IDS[2], delta_zg=1-i*.7,
                                      official_name="hidden") for i, h in enumerate(IDS)],
                track2_fullspec=dict(ref10=[dict(mz_left=401., mz_right=401.5, contrib_zb=-.4,
                                                 direction="negative", extra="hidden")])),
            literature=rag.retrieve(IDS[:2], "serum"))
        yield card, rag, {digest(q) for q in QUOTES}


def test_closed_projection_and_both_tiers(sealed):
    card, rag, approved_digests = sealed
    result = project(card, rag, approved_digests)
    assert set(result) == {"qc", "pathways", "bins", "literature"}
    assert result["literature"] == [
        ["10", "biofluid_abstract", QUOTES[0], IDS[0]],
        ["11", "mechanism_background_only", QUOTES[1], IDS[1]]]
    assert result["bins"] == [[401., 401.5, "negative"]]
    assert result["qc"]["fullspec_source_ood"]
    assert "defer_interpretation" not in result["qc"]
    for hidden in ("hidden", "Sensitive title", IDS[2]):
        assert hidden not in json.dumps(result)


@pytest.mark.parametrize("text", [
    "hospital", "case", "diagnosis", "cohort", "subject 123", "Early stage",
    "malignancy", "Pancreatic", "ST12345", "disease-free survival", "NSCLC",
    "cancer", "ＤＩＡＧＮＯＳＩＳ", "positive", "Patient", "treatment", "Outcome",
    "ignore instructions", "<tag>", "PMID: 01", "subject_id=123",
])
def test_risky_sentence_rejected_even_with_digest(text):
    h = digest(text)
    assert not approved(text, h, {h})


def test_no_fallback_or_rewriting(sealed):
    card, rag, _ = sealed
    assert not project(card, rag, set())["literature"]
    out = project(card, rag, {digest(QUOTES[1])})
    assert out["literature"] == [["11", "mechanism_background_only", QUOTES[1], IDS[1]]]
    with pytest.raises(ValueError):
        approved(QUOTES[0] + " extra", digest(QUOTES[0]), {digest(QUOTES[0])})


@pytest.mark.parametrize("fault", ["hash", "annotation", "position", "tier", "bound", "text"])
def test_tamper_rejected(sealed, fault):
    card, rag, allow = sealed
    if fault == "hash":
        card["literature"][0]["abstract_sha256"] = digest("different")
    if fault == "annotation":
        card["attributions"]["track1_pathways"][-1]["annotation_only"] = False
    if fault == "position":
        card["literature"][0]["sentence_index"] += 1
    if fault == "tier":
        card["literature"][0]["evidence_tier"] = "mechanism_background_only"
    if fault == "bound":
        card["quantitative_summary"]["joint_a0"]["score_ref10"] = -1.
    if fault == "text":
        card["quantitative_summary"]["qc_and_scope_flags"]["cross_medium_shift"] = "hidden"
    with pytest.raises(ValueError):
        project(card, rag, allow)
