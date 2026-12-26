"""Compare five sealed out-of-fold cards without generating medical claims."""
from dataclasses import dataclass
from itertools import combinations
import math
import re
from statistics import mean


@dataclass(frozen=True)
class Agreement:
    margin_flip: bool
    any_ood: bool
    all_ood: bool
    shared_first: bool
    mean_jaccard: float
    shared: tuple[str, ...]
    same_effect_sign: tuple[str, ...]
    near_zero: tuple[str, ...]
    opposite_signs: tuple[str, ...]


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("a finite number is required")
    return x


def compare_rosters(by_roster, ordered_hsa):
    """Check ranking and occlusion sign robustness for one local specimen.

    Callers must verify the private specimen join, OOF splits, ordered dictionary
    and file digests before grouping. This function cannot infer specimen identity
    or disjointness from anonymized cards. It never clears a refusal or copies
    names, margins, locators or specimen keys into the returned summary.
    """
    if (len(ordered_hsa) != 256 or len(set(ordered_hsa)) != 256
            or any(not re.fullmatch(r"hsa[0-9]{5}", s) for s in ordered_hsa)):
        raise ValueError("expected 256 distinct hsa entries")
    if set(by_roster) != set(range(5)) or any(type(i) is not int for i in by_roster):
        raise ValueError("expected exactly five distinct roster positions")
    signs, ood, first, trees, envelopes = [], [], [], [], []
    scope, tokens = set(), set()
    for i in range(5):
        card = by_roster[i]
        a = card["quantitative_assessment"]
        acq = card["acquisition"]
        if (card["schema_version"] != "spectral_evidence_card_v1"
                or card["scope"] != "local_research_only"
                or card["pathway_index_origin"] != 0
                or card["occlusion_convention"] !=
                "unmasked_margin_minus_zeroed_pathway_margin_after_recentering_and_renormalization"
                or acq["reference_mode"] != "single_spectrum"
                or acq["medium"] not in ("serum", "plasma")
                or acq["polarity"] not in ("positive", "negative")
                or a["abstain_recommended"] is not True or a["confidence_tier"] != "low"
                or _number(a["decision_boundary"]) != 0):
            raise ValueError("incompatible research-only card")
        scope.add((a["model_id"], acq["medium"], acq["polarity"]))
        tokens.add(card["sample_id"])
        margin = _number(a["research_margin"])
        envelope = tuple(map(_number, a["roster_margin_envelope"]))
        if len(envelope) != 2 or not envelope[0] - 1e-10 <= margin <= envelope[1] + 1e-10:
            raise ValueError("invalid roster envelope")
        envelopes.append(envelope)
        signs.append(margin >= 0)
        ood.append("source_distance_ood" in card["quality_control"]["ood_flags"])
        full = card["pathway_occlusion_delta_by_schema_index"]
        if len(full) != 256 or not all(math.isfinite(_number(x)) for x in full):
            raise ValueError("expected one effect per pathway")
        top = card["pathway_evidence_top_k"]
        if not 1 <= len(top) <= 5:
            raise ValueError("expected one to five supported items")
        effects = {}
        for item in top:
            j, hsa = item["pathway_index"], item["kegg_id"]
            if (type(j) is not int or not 0 <= j < 256 or hsa != ordered_hsa[j]
                    or hsa in effects or _number(item["model_occlusion_delta"]) != full[j]):
                raise ValueError("inconsistent occlusion or pathway identity")
            effects[hsa] = full[j]
        first.append(next(iter(effects)))
        trees.append(effects)
    if len(scope) != 1 or len(tokens) != 5 or len(set(envelopes)) != 1:
        raise ValueError("inconsistent roster group")
    if (envelopes[0][0] < 0 <= envelopes[0][1]) != (len(set(signs)) > 1):
        raise ValueError("roster disagreement does not match the stored envelope")
    shared = sorted(set.intersection(*(set(t) for t in trees)))
    pos, tiny, mixed = [], [], []
    for hsa in shared:
        deltas = [t[hsa] for t in trees]
        if min(deltas) < -1e-10 and max(deltas) > 1e-10:
            mixed.append(hsa)
        elif min(map(abs, deltas)) <= 1e-10:
            tiny.append(hsa)
        else:
            pos.append(hsa)
    jaccard = mean(len(a.keys() & b.keys()) / len(a.keys() | b.keys())
                   for a, b in combinations(trees, 2))
    return Agreement(len(set(signs)) > 1, any(ood), all(ood), len(set(first)) == 1,
                     jaccard, tuple(shared), tuple(pos), tuple(tiny), tuple(mixed))
