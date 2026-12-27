"""Synthetic cards. No specimen records, labels or real abstracts."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import json

import pytest

from masslinker_latent.evidence.card_binding import audit_batch, bind_rosters
from masslinker_latent.evidence.claim_scope import ClaimScope
from masslinker_latent.evidence.context import CitationContext
from masslinker_latent.evidence.lookup import Citation


HSA = tuple(f"hsa{i:05d}" for i in range(256))
MODEL = "synthetic"


class Reviews:
    def __init__(self):
        self.calls = []

    def lookup(self, hsa, medium):
        self.calls.append((hsa, medium))
        if medium != "serum" or hsa not in HSA[:2]:
            return ()
        c = Citation(hsa, "12", "fake/12", "blood_phrase", 3, "a", "b")
        return (ClaimScope(CitationContext(c, medium, "same_sentence", (), ()), "test_limit"),)


def five(prefix="dummy", medium="serum"):
    effect = [1.5, -2., .25] + [0.] * 253
    return {
        i: dict(
            sample_id=f"{prefix}-{i}", schema_version="spectral_evidence_card_v1",
            scope="local_research_only", pathway_index_origin=0,
            occlusion_convention="unmasked_margin_minus_zeroed_pathway_margin_after_recentering_and_renormalization",
            acquisition=dict(medium=medium, polarity="positive", reference_mode="single_spectrum"),
            quality_control=dict(ood_flags=[]),
            quantitative_assessment=dict(model_id=MODEL, abstain_recommended=True,
                                         confidence_tier="low", decision_boundary=0.,
                                         research_margin=1., roster_margin_envelope=[1., 1.]),
            pathway_occlusion_delta_by_schema_index=effect.copy(),
            pathway_evidence_top_k=[
                dict(pathway_index=j, kegg_id=HSA[j], pathway_name="never sent",
                     model_occlusion_delta=effect[j], support_score=.6,
                     evidence_level="candidate_mz_window_only_not_confirmed_metabolite")
                for j in (0, 2, 1)
            ],
        )
        for i in range(5)
    }


def test_rank_and_empty_positions_preserved():
    group, reviews = five(), Reviews()
    frozen = deepcopy(group)
    out = bind_rosters(group, HSA, reviews, model_id=MODEL)
    assert reviews.calls == [(HSA[j], "serum") for j in (0, 2, 1)] * 5
    assert out.abstain_recommended and not out.supports_individual_diagnosis
    assert out.requires_manual_review and out.rows[0][1] == ()
    assert out.rows[4][2][0].context.citation.hsa == HSA[1]
    encoded = json.dumps(asdict(out))
    assert group == frozen and "dummy" not in encoded and "never sent" not in encoded
    with pytest.raises(FrozenInstanceError):
        out.abstain_recommended = False


def test_deduplicated_articles_and_separate_quality_warnings():
    g, h = five(), five("other")
    h[0]["quality_control"]["ood_flags"] = ["low_window_retention"]
    out = audit_batch([g, h], HSA, Reviews(), model_id=MODEL, expected_specimens=2)
    assert out["counts"] == dict(cards=10, items=30, linked_cards=10, linked_items=20,
                                 abstentions=10, card_sentences=10, specimen_sentences=2,
                                 specimens=2, linked_specimens=2, shared_pathway=2,
                                 same_sign=2, no_flip=2, in_range=2, no_warning=1,
                                 articles=1, sentences=1)
    assert out["limitations"] == {"test_limit": dict(items=20, cards=10, specimens=2, in_range=2)}
    assert "dummy" not in json.dumps(out)
    assert not out["supports_individual_diagnosis"] and out["requires_manual_review"]


def test_common_sentence_does_not_substitute_for_common_pathway():
    g = five()
    for k in range(5):
        g[k]["pathway_evidence_top_k"].pop(0 if k else 2)
    r = audit_batch([g], HSA, Reviews(), model_id=MODEL, expected_specimens=1)["counts"]
    assert r["linked_cards"] == 5 and r["sentences"] == 1
    assert r["shared_pathway"] == r["in_range"] == 0


def test_no_fallback_in_other_medium():
    out = audit_batch([five(medium="plasma")], HSA, Reviews(), model_id=MODEL, expected_specimens=1)
    assert out["counts"]["linked_items"] == 0 and out["limitations"] == {}
    assert out["counts"]["abstentions"] == 5


@pytest.mark.parametrize("issue", ["token", "size", "level", "model", "unsafe", "malformed", "support"])
def test_fail_closed(issue):
    g = five()
    h = five("other")
    item = h[0]["pathway_evidence_top_k"][0]
    if issue == "token":
        h[0]["sample_id"] = g[1]["sample_id"]
    elif issue == "level":
        item["evidence_level"] = "confirmed"
    elif issue == "model":
        for card in h.values():
            card["quantitative_assessment"]["model_id"] = "unverified"
    elif issue == "unsafe":
        h[3]["quantitative_assessment"]["abstain_recommended"] = False
    elif issue == "malformed":
        h[0]["quality_control"]["ood_flags"] = "source_distance_ood"
    elif issue == "support":
        item["support_score"] = float("nan")
    with pytest.raises(ValueError):
        audit_batch([g, h], HSA, Reviews(), model_id=MODEL, expected_specimens=3 if issue == "size" else 2)


def test_cross_medium_misjoin():
    class Broken(Reviews):
        def lookup(self, hsa, medium):
            return tuple(replace(x, context=replace(x.context, medium="plasma"))
                         for x in super().lookup(hsa, medium))
    with pytest.raises(ValueError):
        bind_rosters(five(), HSA, Broken(), model_id=MODEL)
