"""Boundaries of the three reviewed citations in docs/evidence-strict-20261227.md §3.

The reviewed unit is a specific sentence for a specific pathway and medium.
No free-text query, disease label, sample or model score enters this interface.
"""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

from .context import CitationContext
from .lookup import Citation, EvidenceIndex
from .strict_blood import lookup_strict_blood, verify_blood_locator

# Medium, reviewed pathways, interpretation limit. The separate, trusted
# release manifest binds these limits to exact locators. Never infer new ones.
_REVIEW = {
    "37095081": ("serum", 1, "mixed_serum_and_cell_experiment"),
    "37138260": ("serum", 4, "within_cohort_chemotherapy_followup"),
    "37475010": ("plasma", 1, "protein_enrichment"),
}


@dataclass(frozen=True)
class ClaimScope:
    context: CitationContext
    limitation: str
    requires_manual_review: bool = field(default=True, init=False)
    supports_individual_diagnosis: bool = field(default=False, init=False)


class ReviewedScopes:
    """Check this release against a sealed, read-only EvidenceIndex.

    Use an independently pinned digest for the reviewed locator manifest,
    never a checksum generated from untrusted input at query time. The
    manifest contains only locator metadata. It cannot set a scope or
    override the refusal policy. An unknown valid query returns no results.
    """

    def __init__(self, index: EvidenceIndex, path, expected_digest: str):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != expected_digest:
            raise ValueError("unexpected review manifest digest")
        manifest = json.loads(raw)
        if (type(manifest) is not dict or set(manifest) != {"version", "records"}
                or manifest["version"] != "strict_review_20261227"
                or type(manifest["records"]) is not list):
            raise ValueError("unknown review version")
        self._index = index
        self._reviewed = {}
        counts = Counter()
        anchors = {}
        for entry in manifest["records"]:
            if type(entry) is not dict or set(entry) != {"citation", "medium"}:
                raise ValueError("invalid review metadata")
            try:
                c = Citation(**entry["citation"])
                medium, _, limit = _REVIEW[c.pmid]
            except (KeyError, TypeError) as exc:
                raise ValueError("unreviewed citation") from exc
            query = (c.hsa, medium)
            if (medium != entry["medium"] or type(c.index) is not int
                    or type(c.hsa) is not str or query in self._reviewed):
                raise ValueError("invalid or repeated review query")
            # All pathway hits for one reviewed paper refer to ONE sentence.
            key = c.doi, c.abstract_sha256, c.index, c.sentence_sha256
            if anchors.setdefault(c.pmid, key) != key:
                raise ValueError("inconsistent reviewed sentence")
            matched = [r for r in lookup_strict_blood(index, *query, limit=10)
                       if r.citation == c]
            if len(matched) != 1:
                raise ValueError("review no longer matches the index")
            self._reviewed[query] = ClaimScope(matched[0], limit)
            counts[c.pmid] += 1
        if counts != {p: row[1] for p, row in _REVIEW.items()}:
            raise ValueError("incomplete review release")

    def verify(self, hsa: str, medium: str, record: CitationContext) -> ClaimScope:
        """Bind a supplied locator to the original query and the review release."""
        if (type(record) is not CitationContext or type(record.citation) is not Citation
                or record.joint != "same_sentence" or record.medium != medium
                or record.citation.hsa != hsa or record.requires_manual_review is not True):
            raise ValueError("expected a same-sentence locator for the requested query")
        verify_blood_locator(self._index, record)
        hit = self._reviewed.get((hsa, medium))
        if hit is None or record != hit.context:
            raise ValueError("no scope for this locator")
        return hit

    def lookup(self, hsa: str, medium: str) -> tuple[ClaimScope, ...]:
        """Return only reviewed, reverified same-sentence hits for this query."""
        rows = lookup_strict_blood(self._index, hsa, medium, limit=10)
        hit = self._reviewed.get((hsa, medium))
        if hit is None:
            return ()
        if hit.context not in rows:
            raise ValueError("reviewed sentence missing")
        return (self.verify(hsa, medium, hit.context),)
