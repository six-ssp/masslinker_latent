"""Bind reviewed sentence locators to sealed research cards without changing them.

The caller checks the release hashes, the OOF split, the five-way specimen join
and the ordered dictionary. No index search receives a specimen identifier,
free text, a prediction, a disease label or the name of the training study.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import isfinite

from .claim_scope import ClaimScope, ReviewedScopes
from .consistency import Agreement, compare_rosters


@dataclass(frozen=True)
class BoundGroup:
    """Local companion to five cards. Each cell is a tuple of zero or one scope.

    The two axes are the roster position and the original top-k rank. An empty
    tuple means that the query has no reviewed locator. Preserve that position.
    Never serialize this per-specimen structure into a public report.
    """

    rows: tuple[tuple[tuple[ClaimScope, ...], ...], ...]
    agreement: Agreement
    any_warning: bool
    abstain_recommended: bool = field(default=True, init=False)
    requires_manual_review: bool = field(default=True, init=False)
    supports_individual_diagnosis: bool = field(default=False, init=False)


def _bind(group, ordered_hsa, model_id, lookup):
    agreement = compare_rosters(group, ordered_hsa)
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("expected a pinned model id")
    rows = []
    warning = False
    for k in range(5):
        card = group[k]
        flags = card["quality_control"]["ood_flags"]
        if (card["quantitative_assessment"]["model_id"] != model_id
                or type(flags) is not list or any(type(f) is not str or not f for f in flags)):
            raise ValueError("wrong model or malformed warnings")
        warning |= bool(flags)
        medium = card["acquisition"]["medium"]
        cells = []
        for item in card["pathway_evidence_top_k"]:
            q = item["support_score"]
            if (type(q) not in (int, float) or not isfinite(q) or not 0 < q <= 1
                    or item["evidence_level"] != "candidate_mz_window_only_not_confirmed_metabolite"):
                raise ValueError("unsupported evidence or changed measurement scope")
            hsa = item["kegg_id"]
            hits = lookup(hsa, medium)
            if (type(hits) is not tuple or len(hits) > 1 or any(
                    type(hit) is not ClaimScope or hit.context.medium != medium
                    or hit.context.citation.hsa != hsa or hit.context.joint != "same_sentence"
                    or hit.requires_manual_review is not True
                    or hit.supports_individual_diagnosis is not False for hit in hits)):
                raise ValueError("invalid binding for this query")
            cells.append(hits)
        rows.append(tuple(cells))
    return BoundGroup(tuple(rows), agreement, warning)


def bind_rosters(group, ordered_hsa, reviews: ReviewedScopes, *, model_id: str) -> BoundGroup:
    """Read the reviewed release using only the card's listed pathway and medium."""
    return _bind(group, ordered_hsa, model_id, reviews.lookup)


def audit_batch(groups, ordered_hsa, reviews: ReviewedScopes, *, model_id: str,
                expected_specimens: int) -> dict:
    """Return aggregate coverage and repeated-citation counts for a sealed panel.

    One specimen may have multiple pathway hits on the same sentence. Count the
    sentence once per card, once per specimen and once across the entire panel.
    Stability requires the same *pathway* across rosters, even when several
    pathways refer to the same sentence. No coverage rule clears abstention.
    """
    if type(expected_specimens) is not int or expected_specimens < 1:
        raise ValueError("expected a positive panel size")
    totals, by_limit = Counter(linked_items=0), defaultdict(Counter)
    seen, sentences = set(), set()
    for group in groups:
        bound = bind_rosters(group, ordered_hsa, reviews, model_id=model_id)
        specimen = set()
        matched = set()
        scopes = defaultdict(set)
        for k, cells in enumerate(bound.rows):
            token = group[k]["sample_id"]
            if type(token) is not str or not token or token in seen:
                raise ValueError("missing or repeated card token")
            seen.add(token)
            totals["cards"] += 1
            totals["items"] += len(cells)
            totals["abstentions"] += int(bound.abstain_recommended)
            per_card = set()
            limits = set()
            for cell in cells:
                for hit in cell:
                    c = hit.context.citation
                    key = (c.pmid, c.index, c.sentence_sha256)
                    per_card.add(key)
                    matched.add(c.hsa)
                    totals["linked_items"] += 1
                    scopes[hit.limitation].add(c.hsa)
                    limits.add(hit.limitation)
                    by_limit[hit.limitation]["items"] += 1
            totals["linked_cards"] += int(bool(per_card))
            totals["card_sentences"] += len(per_card)
            specimen.update(per_card)
            for limit in limits:
                by_limit[limit]["cards"] += 1
        sentences.update(specimen)
        totals["specimens"] += 1
        totals["linked_specimens"] += int(bool(specimen))
        totals["specimen_sentences"] += len(specimen)
        a = bound.agreement
        stable = bool(matched.intersection(a.same_effect_sign))
        totals["shared_pathway"] += int(bool(matched.intersection(a.shared)))
        totals["same_sign"] += int(stable)
        totals["no_flip"] += int(stable and not a.margin_flip)
        in_range = stable and not a.margin_flip and not a.any_ood
        totals["in_range"] += int(in_range)
        totals["no_warning"] += int(in_range and not bound.any_warning)
        for limit, hs in scopes.items():
            by_limit[limit]["specimens"] += 1
            by_limit[limit]["in_range"] += int(in_range and bool(hs.intersection(a.same_effect_sign)))
    if totals["specimens"] != expected_specimens:
        raise ValueError("incomplete or unexpected panel")
    totals["articles"] = len({key[0] for key in sentences})
    totals["sentences"] = len(sentences)
    return dict(counts=dict(totals), limitations={k: dict(v) for k, v in by_limit.items()},
                requires_manual_review=True, supports_individual_diagnosis=False)
