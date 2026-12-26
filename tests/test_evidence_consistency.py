from copy import deepcopy

import pytest

from masslinker_latent.evidence.consistency import compare_rosters

HSA = [f"hsa{n:05d}" for n in range(256)]


def five():
    group = {}
    for i in range(5):
        d = [1.0, (-1.)**i, 0., -1.] + [0.] * 252
        group[i] = dict(
            schema_version="spectral_evidence_card_v1", scope="local_research_only",
            pathway_index_origin=0, sample_id=str(i),
            occlusion_convention="unmasked_margin_minus_zeroed_pathway_margin_after_recentering_and_renormalization",
            acquisition=dict(polarity="positive", medium="serum", reference_mode="single_spectrum"),
            quantitative_assessment=dict(abstain_recommended=True, confidence_tier="low", model_id="fake",
                                         decision_boundary=0., research_margin=i-1, roster_margin_envelope=[-1, 3]),
            quality_control=dict(ood_flags=["source_distance_ood"] if i else []),
            pathway_occlusion_delta_by_schema_index=d,
            pathway_evidence_top_k=[dict(pathway_index=j, kegg_id=HSA[j], model_occlusion_delta=d[j])
                                    for j in range(3 if i == 0 else 4)],
        )
    return group


def test_agreement():
    cards = five()
    frozen = deepcopy(cards)
    x = compare_rosters(cards, HSA)
    assert cards == frozen
    assert x.margin_flip and x.any_ood and not x.all_ood and x.shared_first
    assert x.mean_jaccard == pytest.approx(.9)
    assert x.same_effect_sign == (HSA[0],)
    assert x.opposite_signs == (HSA[1],)
    assert x.near_zero == (HSA[2],)
    assert compare_rosters(dict(reversed(cards.items())), HSA) == x


@pytest.mark.parametrize("break_it", [
    lambda g: g.pop(1),
    lambda g: g[0].update(sample_id="1"),
    lambda g: g[1]["quantitative_assessment"].update(abstain_recommended=False),
    lambda g: g[4]["acquisition"].update(polarity="negative"),
    lambda g: g[2]["pathway_evidence_top_k"][1].update(kegg_id=HSA[2]),
    lambda g: g[3]["pathway_evidence_top_k"][1].update(model_occlusion_delta=9.),
    lambda g: g[1]["pathway_occlusion_delta_by_schema_index"].__setitem__(101, float("nan")),
    lambda g: g[4]["quantitative_assessment"].update(research_margin=9.),
])
def test_reject_inconsistent_group(break_it):
    group = five()
    break_it(group)
    with pytest.raises(ValueError):
        compare_rosters(group, HSA)
