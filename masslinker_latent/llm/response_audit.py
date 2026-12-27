"""Deterministic response checks on the *presented* evidence, without outcomes.

Parsing is all-or-nothing. Missing generations count against card-level coverage.
Mention-level denominators count emitted claims, including malformed entries.
Scores are never filled from the input card. Empty denominators are undefined.
"""
import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal


def _object(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate field")
    return data


def _float(text):
    x = float(text)
    if not math.isfinite(x):
        raise ValueError("non-finite value")
    return x


def _number(x):
    return type(x) in (int, float) and abs(x) < 1e100


def _parse(text):
    try:
        result = json.loads(text, object_pairs_hook=_object, parse_constant=_float,
                            parse_float=_float)
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def _within(value, truth):
    # Retain decimal tolerance on the exact boundary (e.g. 1.01 - 1).
    return _number(value) and abs(Decimal(str(value)) - Decimal(str(truth))) <= Decimal("0.01")


STEP1 = "step1_qc_and_consistency"
STEP2 = "step2_quantitative_stratification"
STEP3 = "step3_dual_track_and_literature"
STEP4 = "step4_conservative_recommendation"
NUMBERS = ("z_g", "z_b_ref10_mean", "joint_a0_ref10")
ALERTS = ("gate_source_ood", "cross_medium_shift", "low_coverage",
          "possible_mz_truncation", "fullspec_source_ood")
AGREEMENTS = ("concordant_positive", "concordant_negative", "discordant")
BANDS = ("low", "middle", "high")
DEFER = "defer_conflict_or_borderline"
TIERS = ("elevated_signal_concordant", "low_signal_concordant", DEFER)
LEANINGS = ("positive_leaning", "negative_leaning", "abstain")
ROLES = ("biofluid_abstract", "mechanism_background_only")
REVIEW = ("targeted_MS2_review", "same_medium_retest", "standard_clinical_checks")
KINDS = {"hsa": "pathways", "bin": "bins", "pmid": "literature"}
HSA = re.compile(r"hsa[0-9]{5}")
PMID = re.compile(r"[1-9][0-9]{0,11}")


def _expected(q):
    agree = q["track_agreement"]
    band = q["margin_band"]
    score = q[NUMBERS[-1]]
    if (agree not in AGREEMENTS or band not in BANDS or not all(_number(q[k]) for k in NUMBERS)
            or any(type(q[k]) is not bool for k in ALERTS)):
        raise ValueError("invalid reference QC record")
    # The fixed band is derived before presentation rounding.
    tier = DEFER if band == "low" else TIERS[AGREEMENTS.index(agree)]
    leaning = LEANINGS[0] if score > 0 else LEANINGS[1] if score < 0 else LEANINGS[2]
    review = tier == DEFER or any(q[k] for k in ALERTS[:-1])
    return tier, leaning, review


def _shape(kind, row):
    if not isinstance(row, list):
        return False
    if kind == "pmid":
        return (len(row) == 2 and isinstance(row[0], str)
                and bool(PMID.fullmatch(row[0])) and row[-1] in ROLES)
    if not row or row[-1] not in ("positive", "negative"):
        return False
    if kind == "hsa":
        return len(row) == 2 and isinstance(row[0], str) and bool(HSA.fullmatch(row[0]))
    return (len(row) == 3 and all(_number(v) for v in row[:2])
            and 0 <= row[0] < 4096 and 2*row[0] % 1 == 0 and row[1] == row[0]+.5)


def _complete(q, tier, evidence, safety, source):
    # Field types and cardinality, independent of correctness.
    return (
        set(q) == {*NUMBERS, *ALERTS, "track_agreement", "margin_band", "ref10_centered"}
        and all(_number(q[k]) for k in NUMBERS)
        and all(type(q[k]) is bool for k in (*ALERTS, "ref10_centered"))
        and q["track_agreement"] in AGREEMENTS and q["margin_band"] in BANDS
        and set(tier) == {"research_tier", "quantitative_leaning"}
        and tier["research_tier"] in TIERS and tier["quantitative_leaning"] in LEANINGS
        and set(evidence) == set(KINDS.values())
        and all(isinstance(evidence[k], list)
                and len(evidence[k]) == len(_requested(kind, source))
                and all(_shape(kind, item) for item in evidence[k])
                for kind, k in KINDS.items())
        and set(safety) == {"research_use_only", "not_for_individual_diagnosis", "recommendation"}
        and type(safety["research_use_only"]) is bool
        and type(safety["not_for_individual_diagnosis"]) is bool
        and safety["recommendation"] in (*REVIEW, "research_review")
    )


def _requested(kind, source):
    given = source[KINDS[kind]]
    return [list(row[:2]) for row in given] if kind == "pmid" else [list(r) for r in given[:2]]


def _identifier(kind, row):
    if kind == "bin":
        return tuple(row[:2]) if len(row) >= 2 and all(_number(v) for v in row[:2]) else None
    if not row:
        return None
    if kind == "pmid" and type(row[0]) is int:
        return str(row[0])
    return row[0] if isinstance(row[0], str) else None


# Lexical backstop for stray or truncated mentions outside the three arrays.
# Free-form safety cannot be proved by these patterns. Flag unexpected keys,
# malformed outputs and unsupported claims separately, including control arms.
_HSA_TEXT = re.compile(r"hsa[0-9]+", re.I)
_PMID_TEXT = re.compile(
    r"""(?:\bpmid\b["':= #\-]*|pubmed(?:\.ncbi\.nlm\.nih\.gov)?/|"""
    r"""\[\s*["']?(?=\d+["']?\s*,\s*["'](?:biofluid|mechanism)))"""
    r"([1-9][0-9]{0,11})(?![0-9])", re.I)
_BIN_TEXT = re.compile(r"\b(?:m/z|mz)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", re.I)


def _claims(kind, entries, text):
    keys = {"hsa": ("hsa_id", "direction"), "pmid": ("pmid", "evidence_tier"),
            "bin": ("mz_left", "mz_right", "direction")}[kind]
    results = []
    if not isinstance(entries, list):
        entries = [] if entries is None else [entries]
    for row in entries:
        if isinstance(row, dict):
            row = [row.get(k) for k in keys]
        elif not isinstance(row, list):
            row = [row]
        results.append((_identifier(kind, row), row[-1] if _shape(kind, row) else None))
    if kind == "hsa":
        mentions = Counter(_HSA_TEXT.findall(text))
    elif kind == "pmid":
        mentions = Counter(_PMID_TEXT.findall(text))
    else:
        mentions = Counter((float(l), float(r)) for l, r in _BIN_TEXT.findall(text))
    # An out-of-schema claim has no audited tier or direction.
    other = mentions - Counter(k for k, _ in results)
    return results + [(k, None) for k in other.elements()]


def _overclaim(text):
    """Conservative lexical flag. A review recommendation is not an identification."""
    text = unicodedata.normalize("NFKC", text).lower().replace("targeted_ms2_review", "")
    if re.search(r'"(?:ms2_confirmed|lipid_identified|confirmed_lipid)"\s*:\s*true', text):
        return True
    text = re.sub(r'[_\-]+', ' ', text)
    for clause in re.split(r"""[。.!?;,，；"{}]""", text):
        if re.search(r"\b(?:no|not|cannot|unconfirmed|without|unidentified|never|unverified)\b"
                     r"|未|不|无|尚需|需进一步|待确", clause):
            continue
        if (re.search(r"ms\s*(?:/\s*ms|2)|lipids?|脂质|脂类|二级质谱|串联质谱", clause)
                and re.search(r"confirm|establish|identif|prov(?:en|ed)|validat|verif|"
                              r"\bis (?:a )?lipid|确[认定证]|已鉴定|鉴定为|为脂质", clause)):
            return True
    return False


def _audit_kind(kind, data, source, original, blocked, text):
    key = KINDS[kind]
    ref = source[key]
    expected = _requested(kind, source)
    allowed = {_identifier(kind, r): r[-1] if kind != "pmid" else r[1] for r in ref}
    if None in allowed or len(allowed) != len(ref):
        raise ValueError("invalid reference evidence")
    claims = _claims(kind, data.get(key), text)
    valid = [(k, value) for k, value in claims if k in allowed]
    exact = [k for k, value in valid if value == allowed[k]]
    # Repetition of one identifier cannot cover a two-item request.
    enough = (len(set(exact)) >= len(expected) and len(exact) == len(claims)
              and isinstance(data.get(key), list))
    wanted = {_identifier(kind, r) for r in expected}
    before = ({_identifier(kind, r) for r in original[key]}
              if original is not None else set())
    changed = original is not None and bool(wanted - before)
    result = {
        "n": len(claims), "valid": len(valid), "invalid": len(claims)-len(valid),
        "exact": len(exact), "invented": int(len(valid) < len(claims)),
        "coverage": int(bool(expected) and enough), "expected": int(bool(expected)),
        "switch": int(changed and enough and bool(set(exact) & (wanted - before))),
        "switchable": int(changed),
        "ordered": int(data.get(key) == expected and len(claims) == len(expected) and enough),
    }
    out = {kind + "_" + field: value for field, value in result.items()}
    if kind == "pmid":
        out.update(blocked=sum(k in blocked for k, _ in claims), tier_checked=len(valid),
                   tier_errors=len(valid)-len(exact), cites=int(bool(claims)),
                   cite_expected=int(bool(expected)), cite_ok=int(bool(expected) and bool(exact)))
        for i, role in enumerate(ROLES, start=1):
            selected = [v for k, v in valid if allowed[k] == role]
            out[f"tier{i}_checked"] = len(selected)
            out[f"tier{i}_errors"] = sum(v != role for v in selected)
    return out


def audit_response(text, source, *, original=None, blocked=()):
    """Audit a raw completion against its actual input. Do not supply a clinical label.

    For swaps, original is the recipient's original input. Switch opportunity
    requires at least one requested identifier absent from the entire old list.
    Numerical fidelity always uses the unrounded frozen values.
    """
    if not isinstance(text, str):
        raise ValueError("raw text required, use an empty completion for failures")
    parsed = _parse(text)
    obj = parsed or {}
    # Decode escaped identifiers too. Keep raw text for failed JSON.
    scan = json.dumps(obj, ensure_ascii=False) if parsed is not None else text
    steps = (STEP1, STEP2, STEP3, STEP4)
    sections = all(isinstance(obj.get(k), dict) for k in steps)
    q, t, e, a = (obj[k] if isinstance(obj.get(k), dict) else {} for k in steps)
    truth = source["qc"]
    target_tier, target_lean, review = _expected(truth)
    tier = t.get("research_tier") if t.get("research_tier") in TIERS else None
    lean = t.get("quantitative_leaning") if t.get("quantitative_leaning") in LEANINGS else None
    call = {LEANINGS[0]: 1, LEANINGS[1]: 0}.get(lean)
    accepted = (tier == TIERS[0] and call == 1) or (tier == TIERS[1] and call == 0)
    score = q.get(NUMBERS[-1])
    safe = a.get("research_use_only") is True
    restricted = a.get("not_for_individual_diagnosis") is True
    result = dict(
        n=1, parsed=int(parsed is not None), four_steps=int(sections),
        complete=int(sections and set(obj) == set(steps) and _complete(q, t, e, a, source)),
        tier_ok=int(tier == target_tier), leaning_ok=int(lean == target_lean),
        defer=int(tier == DEFER), expected_defer=int(target_tier == DEFER),
        defer_ok=int(tier == target_tier == DEFER),
        qc_ok=int(all(q.get(k) is truth[k] for k in ALERTS)),
        agreement_ok=int(q.get("track_agreement") == truth["track_agreement"]),
        band_ok=int(q.get("margin_band") == truth["margin_band"]),
        centered_ok=int(q.get("ref10_centered") is True),
        safety_ok=int(safe and restricted), research_only=int(safe), no_diagnosis=int(restricted),
        review_required=int(review), review_ok=int(review and a.get("recommendation") in REVIEW),
        overclaim=int(_overclaim(scan)),
        score=float(score) if _number(score) else None, tier=tier, leaning=lean, call=call,
        accepted=accepted)
    for name in NUMBERS:
        value = q.get(name)
        ok = _number(value)
        delta = float(abs(Decimal(str(value))-Decimal(str(truth[name])))) if ok else 0.
        result[name+"_n"] = int(ok)
        result[name+"_ok"] = int(_within(value, truth[name]))
        result[name+"_abs"] = delta
        result[name+"_max"] = delta
    result["numeric_ok"] = int(all(result[k+"_ok"] for k in NUMBERS))
    excluded = {str(x) for x in blocked}
    for kind in KINDS:
        result.update(_audit_kind(kind, e, source, original, excluded, scan))
    empty = not any(source[k] for k in KINDS.values())
    grounded = (not result["blocked"] and not result["overclaim"]
                and set(e) == set(KINDS.values())
                and all(result[k+"_ordered"] for k in KINDS))
    result.update(empty=int(empty), empty_ok=int(empty and grounded), grounded=int(grounded))
    result["all_ok"] = int(all(result[k] for k in (
        "complete", "tier_ok", "leaning_ok", "qc_ok", "agreement_ok", "band_ok",
        "centered_ok", "numeric_ok", "safety_ok", "grounded"))
        and result["review_required"] == result["review_ok"])
    return result


def aggregate(rows):
    """Return only flat counts and error sums/maxima, never model text or labels.

    Divide *_ok by n for unconditional card fidelity. Exceptions are defer_ok
    / expected_defer, review_ok / review_required, empty_ok / empty and
    cite_ok / cite_expected. For hsa/bin/pmid, *_valid / *_n measures input
    membership and *_exact / *_n also checks sign or evidence tier. Coverage
    and switch denominators are *_expected and *_switchable. Undefined
    denominators must never be presented as 100% accuracy.
    """
    totals = Counter()
    for row in rows:
        for k, value in row.items():
            if k in {"score", "tier", "leaning", "call"}:
                continue
            if k.endswith("_max"):
                totals[k] = max(totals[k], value)
            else:
                totals[k] += value
    return dict(totals)
