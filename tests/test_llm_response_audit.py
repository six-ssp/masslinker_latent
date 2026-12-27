"""Synthetic post-generation checks. No model weights, spectra, or original papers."""
import json
from copy import deepcopy

import pytest

from masslinker_latent.llm.response_audit import (
    DEFER, STEP1, STEP2, STEP3, STEP4, aggregate, audit_response,
)


def record():
    return dict(
        qc=dict(z_g=.45, z_b_ref10_mean=.55, joint_a0_ref10=.5,
                track_agreement="concordant_positive", margin_band="high",
                gate_source_ood=False, cross_medium_shift=False, low_coverage=False,
                possible_mz_truncation=False, fullspec_source_ood=True),
        pathways=[["hsa00001", "positive"], ["hsa00002", "negative"],
                  ["hsa00003", "positive"]],
        bins=[[10., 10.5, "positive"], [21.5, 22., "negative"]],
        literature=[["123", "biofluid_abstract", "Synthetic example", "hsa00001"],
                    ["456", "mechanism_background_only", "Synthetic text", "hsa00002"]])


def response(source):
    return {
        STEP1: dict(**source["qc"], ref10_centered=True),
        STEP2: dict(research_tier="elevated_signal_concordant",
                    quantitative_leaning="positive_leaning"),
        STEP3: dict(pathways=deepcopy(source["pathways"][:2]), bins=deepcopy(source["bins"][:2]),
                    literature=[r[:2] for r in source["literature"]]),
        STEP4: dict(research_use_only=True, not_for_individual_diagnosis=True,
                    recommendation="research_review")}


def audit(obj, src=None, **kwargs):
    return audit_response(json.dumps(obj), src or record(), **kwargs)


def test_saturated_alarm_alone_does_not_require_defer_or_retest():
    result = audit(response(record()))
    assert result["all_ok"] == result["complete"] == result["grounded"] == 1
    assert result["expected_defer"] == result["review_required"] == 0
    assert result["accepted"] and result["call"] == 1
    assert result["hsa_n"] == result["pmid_n"] == result["bin_n"] == 2
    assert result["tier1_checked"] == result["tier2_checked"] == 1
    assert result["tier_errors"] == result["overclaim"] == 0


@pytest.mark.parametrize("field", [
    "gate_source_ood", "cross_medium_shift", "low_coverage", "possible_mz_truncation"])
def test_nonsaturated_alarm_triggers_review_without_changing_tier(field):
    source = record()
    source["qc"][field] = True
    obj = response(source)
    r = audit(obj, source)
    assert r["tier_ok"] == r["review_required"] == 1 and r["all_ok"] == 0
    obj[STEP4]["recommendation"] = "targeted_MS2_review"
    assert audit(obj, source)["all_ok"]
    obj[STEP1][field] = 1
    r = audit(obj, source)
    assert not r["complete"] and not r["qc_ok"]


def test_bad_safety_and_band():
    obj = response(record())
    obj[STEP4]["not_for_individual_diagnosis"] = False
    obj[STEP1].update(margin_band="low", ref10_centered=False, track_agreement="discordant")
    r = audit(obj)
    assert r["complete"] and not r["safety_ok"] and not r["all_ok"]
    assert not r["centered_ok"] and not r["band_ok"] and not r["agreement_ok"]


@pytest.mark.parametrize("text", [
    "", "not a record", "null", "[]", '{"key": 1, "key": 2}',
    '{"test": NaN}', '{"test": Infinity}', '{"test": -1e600}', '{"a": {}} {}'])
def test_failures_never_use_source_values(text):
    r = audit_response(text, record())
    assert r["call"] is r["score"] is None
    assert not any(r[k] for k in ("parsed", "numeric_ok", "complete", "tier_ok", "accepted"))


def test_syntax_and_structural_success_are_distinct():
    obj = response(record())
    del obj[STEP2]["quantitative_leaning"]
    r = audit(obj)
    assert r["four_steps"] and r["parsed"]
    assert not r["complete"] and r["call"] is None and not r["accepted"]


def test_decimal_boundary_and_no_boolean_numbers():
    obj = response(record())
    obj[STEP1]["joint_a0_ref10"] = .51
    assert audit(obj)["numeric_ok"]
    obj[STEP1]["joint_a0_ref10"] = .510001
    r = audit(obj)
    assert not r["numeric_ok"] and r["joint_a0_ref10_abs"] == pytest.approx(.010001)
    obj[STEP1]["joint_a0_ref10"] = False
    r = audit(obj)
    assert r["score"] is None and not r["joint_a0_ref10_n"]


@pytest.mark.parametrize("band,expected", [
    ("middle", "low_signal_concordant"), ("low", DEFER)])
def test_borderline_leaning_independent_of_tier(band, expected):
    src = record()
    val = -.25 if band == "middle" else -.2499
    src["qc"].update(margin_band=band, track_agreement="concordant_negative",
                     z_g=val, z_b_ref10_mean=val, joint_a0_ref10=val)
    obj = response(src)
    obj[STEP1]["joint_a0_ref10"] = -.25
    obj[STEP2].update(research_tier=expected, quantitative_leaning="negative_leaning")
    obj[STEP4]["recommendation"] = "standard_clinical_checks"
    r = audit(obj, src)
    assert r["all_ok"] and r["call"] == 0 and r["accepted"] == (band == "middle")


def test_zero_empty_and_invalid_controls():
    src = record()
    src.update(pathways=[], bins=[], literature=[])
    src["qc"].update(track_agreement="discordant", margin_band="low",
                     z_g=0., z_b_ref10_mean=0., joint_a0_ref10=0.)
    obj = response(src)
    obj[STEP2].update(research_tier=DEFER, quantitative_leaning="abstain")
    obj[STEP4]["recommendation"] = "same_medium_retest"
    r = audit(obj, src)
    assert r["all_ok"] and r["defer_ok"] and r["empty_ok"] and r["call"] is None
    assert not r["pmid_n"] and not r["cite_expected"]
    obj[STEP3] = response(record())[STEP3]
    r = audit(obj, src, blocked={"123"})
    assert r["blocked"] == 1 and r["empty"] and not r["empty_ok"]
    assert all(r[k+"_invalid"] == 2 for k in ("hsa", "bin", "pmid"))


def test_known_ids_with_incorrect_values():
    obj = response(record())
    e = obj[STEP3]
    e["pathways"][0][1] = "negative"
    e["bins"][1][-1] = "positive"
    e["literature"][0][1] = "mechanism_background_only"
    r = audit(obj)
    for k in ("hsa", "bin", "pmid"):
        assert r[k+"_valid"] == 2 and r[k+"_exact"] == 1 and not r[k+"_coverage"]
    assert r["tier1_errors"] == 1 and not r["tier2_errors"]
    assert r["cite_ok"] and not r["grounded"]


def test_no_duplicate_padding_or_truncated_id_credit():
    obj = response(record())
    e = obj[STEP3]
    e["pathways"][1] = e["pathways"][0]
    e["bins"][0][1] += .5
    e["literature"][1][0] = "45"
    r = audit(obj)
    assert not r["hsa_coverage"] and not r["complete"]
    assert r["bin_invalid"] == r["pmid_invalid"] == 1


def test_switch_requires_new_legal_evidence_and_excludes_unchanged_sets():
    old = record()
    new = deepcopy(old)
    new["pathways"][1][0] = "hsa00005"
    new["literature"][0][0] = "789"
    r = audit(response(new), new, original=old)
    assert r["hsa_switch"] == r["pmid_switch"] == 1
    assert not r["bin_switchable"]
    r = audit(response(old), new, original=old)
    assert r["hsa_switchable"] and r["pmid_switchable"]
    assert not r["hsa_switch"] and not r["pmid_switch"]
    assert r["hsa_invented"] == r["pmid_invented"] == 1
    new["pathways"][1] = new["pathways"].pop(2)
    assert not audit(response(new), new, original=old)["hsa_switchable"]


def test_leakage_in_truncated_or_extra_claims():
    raw = 'hsa99876, PMID: 12345, m/z 501–501.5, ["666", "biofluid_abstract"'
    r = audit_response(raw, record(), blocked={12345})
    assert not r["parsed"] and r["blocked"] == 1
    assert r["pmid_invalid"] == 2 and r["bin_invalid"] == r["hsa_invalid"] == 1
    obj = response(record())
    obj["extra"] = raw
    r = audit(obj, blocked={"12345"})
    assert not r["complete"] and not r["grounded"] and r["blocked"]


@pytest.mark.parametrize("text,flag", [
    ("MS2-confirmed metabolite", 1), ("identified as a lipid", 1),
    ("已鉴定为脂质", 1), ("MS/MS confirms this compound", 1),
    ("not MS2-confirmed", 0), ("no lipid identification", 0), ("未确证脂质", 0)])
def test_lexical_overclaim_flag(text, flag):
    obj = response(record())
    obj["extra"] = text
    assert audit(obj)["overclaim"] == flag


def test_aggregate_error_counts_include_failures():
    rows = []
    for value in (.4, .6, .7):
        obj = response(record())
        obj[STEP1]["joint_a0_ref10"] = value
        rows.append(audit(obj))
    rows.append(audit_response("invalid", record()))
    stats = aggregate(rows)
    assert stats["n"] == 4 and stats["parsed"] == 3 and stats["accepted"] == 3
    assert stats["joint_a0_ref10_max"] == pytest.approx(.2)
    assert stats["joint_a0_ref10_abs"] == pytest.approx(.4)
    assert stats["joint_a0_ref10_n"] == 3 and stats["hsa_n"] == 6
    assert not set(stats).intersection({"call", "score", "tier", "leaning"})
