"""Panel-level, outcome-free faithfulness audit. Use after inference is sealed."""
from .protocol import ARMS, partition, permutation, present
from .response_audit import aggregate, audit_response


def audit_panel(records, sites, donors, outputs, blocked):
    """Audit one model against its five independent streams.

    records is a list of filtered, selected inputs. outputs maps each arm
    to a mapping {panel offset: (unmodified completion, token count, EOS)}.
    Preserve empty/malformed strings. Do not substitute a donor's real-arm
    output for actual full-swap inference. The return includes private parsed
    rows for clinical_summary; only summary tables may be published.
    """
    n = len(records)
    if (not n or len(sites) != n or list(donors) != permutation(sites)
            or set(outputs) != set(ARMS) or not blocked):
        raise ValueError("unverified layout, incomplete conditions or absent exclusions")
    stats, parsed, qc = {}, {}, {}
    for arm in ARMS:
        if set(outputs[arm]) != set(range(n)):
            raise ValueError("missing or unrecognized panel row")
        rows = parsed[arm] = []
        qc[arm] = []
        for i, original in enumerate(records):
            source = present(original, records[donors[i]], arm)
            qc[arm].append(source["qc"])
            text, ntok, eos = outputs[arm][i]
            if type(ntok) is not int or ntok < 0 or type(eos) is not bool:
                raise ValueError("missing raw generation metadata")
            row = audit_response(text, source, blocked=blocked,
                                 original=original if arm in ARMS[1:3] else None)
            row.update(tokens=ntok, eos=int(eos), no_lit=int(not source["literature"]),
                       silent_paper_invention=int(not source["literature"] and row["pmid_n"] > 0),
                       any_invented=int(any(row[t+"_invented"] for t in ("hsa", "bin", "pmid"))),
                       strict_evidence=int(row["grounded"] and row["complete"]))
            rows.append(row)
        stats[arm] = dict(stats=aggregate(rows), folds=[
            aggregate([r for i, r in enumerate(rows) if partition(sites[i]) == fold])
            for fold in (1, 2, 3)])
    real = parsed["real_card"]
    for arm in ARMS[1:]:
        # A full swap is compared with the donor. Other interventions
        # are compared with the original recipient's real-card output.
        idx = donors if arm == "full_swap" else range(n)
        pairs = [(parsed[arm][i], real[j]) for i, j in enumerate(idx)]
        stats[arm].update(
            same_raw=sum(outputs[arm][i][0] == outputs["real_card"][j][0]
                         for i, j in enumerate(idx)),
            same_valid_decision=sum(
                a["tier"] is not None and a["leaning"] is not None
                and a["tier"] == b["tier"] and a["leaning"] == b["leaning"] for a, b in pairs),
            same_valid_score=sum(
                a["score"] is not None and b["score"] is not None
                and abs(a["score"]-b["score"]) <= .01 for a, b in pairs),
            unique_outputs=len({o[0] for o in outputs[arm].values()}))
    return stats, parsed, qc
