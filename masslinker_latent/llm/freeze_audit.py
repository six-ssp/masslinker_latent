"""Outcome-free, paired audit of original and unmodified retained answers."""
from collections import Counter

from .guard import verify_or_reject
from .protocol import ARMS, DEFER, present, permutation
from .response_audit import STEP3, _parse, aggregate, audit_response


def audit_streams(records, sites, donors, indices, streams, blocked):
    """Use the original full-panel permutation even in a release-only subset.

    Returns aggregate counts plus private per-answer records in indices order.
    Rejected answers retain their original audit but have no deliverable score,
    tier, or direction. No fallback to source numbers or a programmatic answer.
    """
    idx = list(indices)
    subset = set(idx)
    if (len(records) != len(sites) or not idx or len(subset) != len(idx)
            or not subset <= set(range(len(sites))) or not blocked
            or list(donors) != permutation(sites)
            or {donors[i] for i in idx} != subset
            or set(streams) != set(ARMS) or any(set(x) != subset for x in streams.values())):
        raise ValueError("missing stream, invalid exclusions, or donor mismatch")
    summaries, raw, retained, inputs = {}, {}, {}, {}
    for arm in ARMS:
        rows, kept, q = [], [], []
        reasons, audit = Counter(), Counter()
        for i in idx:
            original = records[i]
            source = present(original, records[donors[i]], arm)
            q.append(source["qc"])
            text, ntok, eos = streams[arm][i]
            if type(ntok) is not int or ntok < 0 or type(eos) is not bool:
                raise ValueError("invalid generation metadata")
            row = audit_response(text, source, blocked=blocked,
                                 original=original if arm in ARMS[1:3] else None)
            valid, errors = verify_or_reject(text, source, blocked)
            if not eos:
                errors += ("unfinished",)
                valid = False
            reasons.update(errors)
            if valid and (not row["all_ok"] or errors):
                raise ValueError("inconsistent guard")
            obj = _parse(text)
            if row["four_steps"]:
                bins = obj[STEP3].get("bins")
                audit["bad_length"] += int(not isinstance(bins, list)
                                           or len(bins) != (2 if source["bins"] else 0))
            else:
                audit["length_unknown"] += 1
            row.update(tokens=ntok, eos=int(eos), no_lit=int(not source["literature"]),
                       silent_paper_invention=int(not source["literature"] and row["pmid_n"] > 0),
                       any_invented=int(any(row[t+"_invented"] for t in ("hsa", "bin", "pmid"))),
                       strict_evidence=int(row["grounded"] and row["complete"]))
            rows.append(row)
            kept.append(row if valid else dict(accepted=False, tier=None, call=None, score=None))
            audit["retained"] += int(valid)
            audit["defer_retained"] += int(valid and row["defer"])
            audit["abstain"] += int(row["leaning"] == "abstain")
            audit["abstain_retained"] += int(valid and row["leaning"] == "abstain")
            audit["unsafe_tier"] += int(row["expected_defer"] and row["tier"] not in (None, DEFER))
            audit["overdefer"] += int(not row["expected_defer"] and row["defer"])
            for name, use in (("raw", True), ("verified", valid)):
                audit[name+"_accepted"] += int(use and row["accepted"])
                audit[name+"_improper"] += int(use and row["accepted"] and row["expected_defer"])
        summaries[arm] = dict(stats=aggregate(rows), audit=dict(audit), reasons=dict(reasons))
        raw[arm], retained[arm], inputs[arm] = rows, kept, q
    pos = {j: k for k, j in enumerate(idx)}
    for arm in ARMS[1:]:
        paired = [raw["real_card"][pos[donors[i] if arm == "full_swap" else i]] for i in idx]
        summaries[arm]["same_decision"] = sum(
            a["tier"] is not None and a["leaning"] is not None and a["tier"] == b["tier"]
            and a["leaning"] == b["leaning"] for a, b in zip(raw[arm], paired))
        summaries[arm]["same_a0"] = sum(
            a["score"] is not None and b["score"] is not None and abs(a["score"]-b["score"]) <= .01
            for a, b in zip(raw[arm], paired))
    return summaries, raw, retained, inputs
