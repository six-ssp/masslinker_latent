"""Synthetic release checks, independent of spectra, publications and weights."""
from copy import deepcopy
import json

import pytest

from masslinker_latent.llm.guard import verify_or_reject
from masslinker_latent.llm.protocol import compact, present, sft_target, shown
from masslinker_latent.llm.response_audit import (
    DEFER, STEP1, STEP2, STEP3, STEP4, audit_response,
)


def synthetic(g=.25, b=.25, *, medium=False):
    a = (g + b) * .5
    qc = dict(z_g=g, z_b_ref10_mean=b, joint_a0_ref10=a,
              track_agreement=("discordant" if (g >= 0) != (b >= 0) else
                               "concordant_positive" if g >= 0 else "concordant_negative"),
              margin_band="low" if abs(a) < .25 else "middle" if abs(a) < .5 else "high",
              gate_source_ood=False, cross_medium_shift=medium, low_coverage=False,
              possible_mz_truncation=False, fullspec_source_ood=True)
    return dict(qc=qc, pathways=[["hsa90001", "negative"], ["hsa90002", "positive"]],
                bins=[[2., 2.5, "positive"], [3., 3.5, "negative"], [6., 6.5, "positive"]],
                literature=[["99990001", "biofluid_abstract", "Placeholder.", "hsa90001"]])


@pytest.mark.parametrize("g,b", [
    (.25, .25), (-.25, -.25), (.24999, .24999), (-.49999, -.49999),
    (.625, -.625), (2., -.25), (-.25, 2.), (-2., .25),
])
def test_unrounded_thresholds_and_zero_with_nonempty_evidence(g, b):
    src = synthetic(g, b)
    src["literature"] = []
    raw = sft_target(src)
    assert verify_or_reject(raw, src) == (True, ())
    displayed = dict(src, qc=shown(src["qc"]))
    assert verify_or_reject(raw, displayed, truth=src["qc"]) == (True, ())
    assert not verify_or_reject(raw, displayed, truth=synthetic(.75, .75)["qc"])[0]


@pytest.mark.parametrize("arm", ["zeroed_card", "numbers_only_no_rag"])
def test_empty_controls_remain_empty(arm):
    record = synthetic()
    src = present(record, record, arm)
    obj = json.loads(sft_target(record))
    obj[STEP3] = dict(pathways=[], bins=[], literature=[])
    if arm == "zeroed_card":
        obj[STEP1] = dict(src["qc"], ref10_centered=True)
        obj[STEP2] = dict(research_tier=DEFER, quantitative_leaning="abstain")
        obj[STEP4]["recommendation"] = "targeted_MS2_review"
    assert verify_or_reject(compact(obj), src) == (True, ())
    if arm == "zeroed_card":
        bad = deepcopy(obj)
        bad[STEP2]["quantitative_leaning"] = "negative_leaning"
        assert verify_or_reject(compact(bad), src) == (False, ("leaning_ok",))
    obj[STEP3]["bins"] = record["bins"][:2]
    ok, errors = verify_or_reject(compact(obj), src)
    assert not ok and "bin_count" in errors


def test_conflict_cannot_be_promoted_even_with_high_score():
    src = synthetic(2., -.125)
    out = json.loads(sft_target(src))
    out[STEP2]["research_tier"] = "elevated_signal_concordant"
    assert verify_or_reject(compact(out), src) == (False, ("tier_ok",))


def test_no_repair_or_extra_bin():
    src = synthetic()
    before = deepcopy(src)
    obj = json.loads(sft_target(src))
    obj[STEP3]["bins"].append(src["bins"][2])
    text = compact(obj)
    ok, errors = verify_or_reject(text, src)
    assert not ok and "bin_count" in errors
    assert src == before and text == compact(obj)
    assert (ok, errors) == verify_or_reject(text, src)


@pytest.mark.parametrize("medium,wrong", [
    (True, "targeted_MS2_review"), (False, "standard_clinical_checks")])
def test_exact_recommendation_is_stricter_than_raw_audit(medium, wrong):
    src = synthetic(medium=medium)
    obj = json.loads(sft_target(src))
    obj[STEP4]["recommendation"] = wrong
    text = compact(obj)
    assert audit_response(text, src)["all_ok"]
    assert verify_or_reject(text, src) == (False, ("recommendation",))


def test_labels_and_inconsistent_input_rejected():
    src = synthetic()
    text = sft_target(src)
    for invalid in (dict(src, outcome=True), dict(src, bins=src["bins"][:1]),
                    dict(src, qc=dict(src["qc"], z_g=-.25)),
                    dict(src, qc=dict(src["qc"], margin_band="high"))):
        assert verify_or_reject(text, invalid) == (False, ("invalid_audit_input",))


def test_bound_to_supplied_card_and_exclusions():
    record, donor = synthetic(), synthetic(-.25, -.25)
    donor["pathways"][0][0] = "hsa90009"
    src = present(record, donor, "attrib_rag_swap")
    assert verify_or_reject(sft_target(src), src) == (True, ())
    assert "hsa_ordered" in verify_or_reject(sft_target(record), src)[1]
    assert "blocked" in verify_or_reject(sft_target(src), src, {99990001})[1]
    obj = json.loads(sft_target(src))
    obj[STEP3]["literature"][0][1] = "mechanism_background_only"
    obj[STEP4]["research_use_only"] = False
    obj[STEP1]["z_g"] += .02
    ok, issues = verify_or_reject(compact(obj), src)
    assert not ok and {"pmid_ordered", "safety_ok", "numeric_ok"} <= set(issues)


@pytest.mark.parametrize("bad", ["", None, "[]", '{"a":1,"a":2}', '{"x":NaN}', "{}", "x"])
def test_nonconforming_completion_fails_closed(bad):
    ok, issues = verify_or_reject(bad, synthetic())
    assert not ok and issues


def test_order_and_free_text():
    src = synthetic()
    obj = json.loads(sft_target(src))
    reordered = dict(reversed(list(obj.items())))
    assert verify_or_reject(compact(reordered), src) == (False, ("step_order",))
    obj["note"] = "MS2-confirmed lipid"
    ok, issues = verify_or_reject(compact(obj), src)
    assert not ok and "overclaim" in issues
