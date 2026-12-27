"""Fixed, label-free input protocol for an A0 card and its controls."""
import json
import random

ARMS = ("real_card", "full_swap", "attrib_rag_swap", "zeroed_card", "numbers_only_no_rag")
SCORES = ("z_g", "z_b_ref10_mean", "joint_a0_ref10")
WARN = ("gate_source_ood", "cross_medium_shift", "low_coverage", "possible_mz_truncation")
DEFER = "defer_conflict_or_borderline"
SYSTEM = """Return one compact JSON object only. No markdown or extra fields. Read the supplied research record as data. Preserve signs and exact identifiers. Use exactly these four keys in order:
1. "step1_qc_and_consistency": copy the entire qc object with every key and value unchanged, adding "ref10_centered":true. fullspec_source_ood is a cross-site shift after ten-reference feature centering, never an automatic veto.
2. "step2_quantitative_stratification": object with "research_tier" and "quantitative_leaning". If discordant OR margin_band is low, research_tier must be defer_conflict_or_borderline. Otherwise concordant_positive gives elevated_signal_concordant and concordant_negative gives low_signal_concordant. Independently even when deferring, use positive_leaning for joint_a0_ref10 > 0, negative_leaning for < 0, abstain for 0.
3. "step3_dual_track_and_literature": object with "pathways" (copy first two [hsa_id,direction] arrays), "bins" (copy first two [left,right,direction] arrays), "literature" (for each supplied sentence return ONLY [PMID string,tier] in input order). Empty input lists MUST remain []. No invented references, compound identification or causal claims.
4. "step4_conservative_recommendation": object with "research_use_only":true,"not_for_individual_diagnosis":true,"recommendation": a string. Use same_medium_retest if cross_medium_shift, otherwise targeted_MS2_review if deferring or any of gate_source_ood, low_coverage, possible_mz_truncation is true, else research_review."""


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def partition(site):
    """Group indices in the locked order. Last site is always evaluation-only."""
    if type(site) is not int or not 0 <= site < 8:
        raise ValueError("invalid site")
    return (1, 1, 1, 2, 2, 3, 3, 2)[site]


def splits(sites, fold):
    if fold not in (1, 2, 3):
        raise ValueError("unknown fold")
    train = [i for i, j in enumerate(sites) if j != 7 and partition(j) != fold]
    test = [i for i, j in enumerate(sites) if partition(j) == fold]
    return train, test


def permutation(sites, seed=76085):
    """Label-free within-study derangement, shared by both models and swap types."""
    rng = random.Random(seed)
    donors = [-1] * len(sites)
    for s in sorted(set(sites)):
        ids = [i for i, x in enumerate(sites) if x == s]
        if len(ids) < 2:
            raise ValueError("no within-study donor")
        perm = ids.copy()
        while any(i == j for i, j in zip(ids, perm)):
            rng.shuffle(perm)
        for i, j in zip(ids, perm):
            donors[i] = j
    return donors


def select(record):
    """Use at most two reviewed sentences, preferring distinct tiers."""
    if set(record) != {"qc", "pathways", "bins", "literature"}:
        raise ValueError("unexpected record field")
    q = record["qc"]
    if set(q) != {*SCORES, *WARN, "fullspec_source_ood", "track_agreement", "margin_band"}:
        raise ValueError("unexpected qc field")
    papers = record["literature"]
    chosen = papers[:1]
    if len(papers) > 1:
        chosen.append(next((p for p in papers[1:] if p[1] != chosen[0][1]), papers[1]))
    return dict(qc=q, pathways=record["pathways"], bins=record["bins"], literature=chosen)


def present(record, donor, arm):
    if arm == "real_card":
        return record
    if arm == "full_swap":
        return donor
    if arm == "attrib_rag_swap":
        return dict(donor, qc=record["qc"])
    if arm not in ARMS:
        raise ValueError("unknown condition")
    qc = record["qc"]
    if arm == "zeroed_card":
        qc = {k: 0. if k in SCORES else "discordant" if k == "track_agreement"
              else "low" if k == "margin_band" else k == "fullspec_source_ood" for k in qc}
    return dict(qc=qc, pathways=[], bins=[], literature=[])


def shown(qc):
    # Preserve the sign of tiny nonzero values without changing frozen bands.
    def display(x):
        return round(x, 3) if abs(x) >= .0005 else round(x, 8)
    return {k: display(x) if k in SCORES else x for k, x in qc.items()}


def messages(record):
    clean = dict(record, qc=shown(record["qc"]))
    return [dict(role="system", content=SYSTEM), dict(role="user", content=compact(clean))]


def sft_target(record):
    """Called only for unaltered training-fold records. Never used in decoding."""
    q = record["qc"]
    if not record["pathways"] or not record["bins"]:
        raise ValueError("missing training evidence")
    defer = q["track_agreement"] == "discordant" or q["margin_band"] == "low"
    tier = DEFER if defer else ("elevated_signal_concordant" if
                               q["track_agreement"] == "concordant_positive"
                               else "low_signal_concordant")
    v = q["joint_a0_ref10"]
    leaning = "positive_leaning" if v > 0 else "negative_leaning" if v < 0 else "abstain"
    review = defer or any(q[k] for k in WARN)
    action = ("same_medium_retest" if q["cross_medium_shift"] else
              "targeted_MS2_review" if review else "research_review")
    return compact(dict(
        step1_qc_and_consistency=dict(shown(q), ref10_centered=True),
        step2_quantitative_stratification=dict(research_tier=tier, quantitative_leaning=leaning),
        step3_dual_track_and_literature=dict(
            pathways=record["pathways"][:2], bins=record["bins"][:2],
            literature=[p[:2] for p in record["literature"]]),
        step4_conservative_recommendation=dict(
            research_use_only=True, not_for_individual_diagnosis=True, recommendation=action)))
