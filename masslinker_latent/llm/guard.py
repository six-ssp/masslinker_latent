"""Outcome-free release check. Never repair, substitute or regenerate a response."""
from .protocol import shown
from .response_audit import (
    ALERTS, NUMBERS, STEP1, STEP2, STEP3, STEP4, _parse, audit_response,
)


def _reference(source, truth):
    """Bind the unrounded QC to the presented evidence, including controls."""
    if set(source) != {"qc", "pathways", "bins", "literature"}:
        raise ValueError("unexpected card fields")
    q = source["qc"] if truth is None else truth
    if set(q) != {*NUMBERS, *ALERTS, "track_agreement", "margin_band"}:
        raise ValueError("unexpected QC fields")
    if truth is not None and source["qc"] not in (q, shown(q)):
        raise ValueError("QC differs from presented card")
    evidence = (source["pathways"], source["bins"], source["literature"])
    if not all(isinstance(rows, list) for rows in evidence):
        raise ValueError("invalid reference lists")
    if any(evidence) and min(len(evidence[0]), len(evidence[1])) < 2:
        raise ValueError("incomplete attribution lists")
    g, b, a = (q[k] for k in NUMBERS)
    agreement = ("discordant" if (g >= 0) != (b >= 0) else
                 "concordant_positive" if g >= 0 else "concordant_negative")
    # An empty zero control explicitly declares a conflict.
    zero = g == b == a == 0 and not any(evidence) and q["track_agreement"] == "discordant"
    band = "low" if abs(a) < .25 else "middle" if abs(a) < .50 else "high"
    if ((g + b) * .5 != a or q["margin_band"] != band
            or (q["track_agreement"] != agreement and not zero)):
        raise ValueError("inconsistent A0 reference")
    return dict(source, qc=q)


def verify_or_reject(text, source, blocked=(), *, truth=None) -> tuple[bool, tuple[str, ...]]:
    """Allow the unchanged completion, or reject with non-identifying reason codes.

    Pass the verified, selected record returned by protocol.present, not the
    original recipient of a swap. If only display precision is present, supply
    the exact QC dictionary as truth. No outcomes are used. A valid deferral
    passes this check but never counts as a directional release.
    """
    obj = _parse(text) if isinstance(text, str) else None
    if obj is None:
        return False, ("invalid_json",)
    try:
        ref = _reference(source, truth)
        row = audit_response(text, ref, blocked=blocked)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError, RecursionError):
        return False, ("invalid_audit_input",)
    if not row["four_steps"]:
        return False, ("four_steps",)
    errors = [field for field in (
        "complete", "tier_ok", "leaning_ok", "qc_ok", "agreement_ok", "band_ok",
        "centered_ok", "numeric_ok", "safety_ok", "hsa_ordered", "bin_ordered",
        "pmid_ordered",
    ) if not row[field]]
    errors.extend(k for k in ("blocked", "overclaim") if row[k])
    if tuple(obj) != (STEP1, STEP2, STEP3, STEP4):
        errors.append("step_order")
    bins = obj[STEP3].get("bins")
    if not isinstance(bins, list) or len(bins) != (2 if ref["bins"] else 0):
        errors.append("bin_count")
    action = ("same_medium_retest" if ref["qc"]["cross_medium_shift"] else
              "targeted_MS2_review" if row["review_required"] else "research_review")
    if obj[STEP4].get("recommendation") != action:
        errors.append("recommendation")
    if not row["all_ok"] and not errors:
        errors.append("audit_failed")
    return not errors, tuple(errors)
