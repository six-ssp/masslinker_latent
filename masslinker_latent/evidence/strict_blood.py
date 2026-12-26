"""Review-only blood-literature locators from an independently sealed EvidenceIndex.

Scan all eligible articles and all indexed abstract phrase occurrences before
applying a display limit. No new source, free-text search or clinical input.
Adjacent sentences are a disjoint diagnostic, never single-sentence evidence.
"""
from contextlib import closing
from dataclasses import dataclass, field
from itertools import groupby
import re
from typing import Literal, Optional

from .context import CitationContext, _flags, _GROUPS, _MEDIUM
from .lookup import Citation, EvidenceIndex, _hash, normalize


@dataclass(frozen=True)
class AdjacentBlood:
    """The pathway occurs in citation. Both positions require human inspection."""
    citation: Citation
    medium: str
    neighbor_index: int
    neighbor_sha256: str
    sentence_flags: tuple[str, ...]
    neighbor_flags: tuple[str, ...]
    abstract_flags: tuple[str, ...]
    joint: Literal["adjacent_sentences"] = field(default="adjacent_sentences", init=False)
    requires_manual_review: bool = field(default=True, init=False)

    @property
    def role(self) -> str:
        return self.citation.role


@dataclass(frozen=True)
class _Candidate:
    first: Citation
    same: Optional[CitationContext]
    adjacent: Optional[AdjacentBlood]


_SQL = """
    SELECT e.*,a.doi,a.license,a.abstract,a.abstract_text,a.digest
    FROM evidence e JOIN pathway p USING(hsa) JOIN article a USING(pmid)
    WHERE e.hsa=? AND p.disease=0 AND e.role='blood_phrase'
      AND e.field='abstract_text' AND EXISTS
        (SELECT 1 FROM clinical_context c WHERE c.pmid=e.pmid AND c.medium=?)
    ORDER BY a.year DESC,e.pmid,e.ordinal,e.term
"""


def _article(db, rows, medium):
    first, text, terms = None, None, set()
    for row in rows:
        # Blood phrases are abstract-level links. Unlike mechanism cues they
        # have no preselected ordinal or sentence digest in the sealed schema.
        if row["ordinal"] != -1 or row["cue"] or row["sentence_sha"]:
            raise ValueError("unexpected blood link metadata")
        verified = EvidenceIndex._verify(row)
        if verified is None:
            # A phrase spanning a sentence boundary cannot be a locator.
            if f" {row['term']} " not in f" {normalize(row['abstract_text'])} ":
                raise ValueError("missing indexed phrase")
            continue
        if first is None:
            first, text = verified, row["abstract_text"]
        elif (first.doi, first.abstract_sha256) != (verified.doi, verified.abstract_sha256):
            raise ValueError("inconsistent article")
        terms.add(f" {row['term']} ")
    if first is None:
        return None
    with closing(db.execute("SELECT tumor FROM clinical_context WHERE pmid=? AND medium=?",
                            (first.pmid, medium))) as source:
        groups = {a[0] for a in source}
    if not groups or not groups <= _GROUPS.keys():
        raise ValueError("missing or unknown article context")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    anchors, cues = [], []
    for i, sentence in enumerate(sentences):
        s = f" {normalize(sentence)} "
        if any(term in s for term in terms):
            anchors.append(i)
        has_medium = bool(_MEDIUM[medium].search(sentence))
        has_group = any(_GROUPS[g].search(sentence) for g in groups)
        cues.append((has_medium, has_group))
    if first.index not in anchors:
        raise ValueError("invalid pathway locator")

    def locator(i):
        return Citation(first.hsa, first.pmid, first.doi, first.role, i,
                        first.abstract_sha256, _hash(sentences[i]))

    # Test every anchor before admitting any adjacent pair for this PMID.
    for i in anchors:
        if all(cues[i]):
            match = CitationContext(locator(i), medium, "same_sentence",
                                    _flags(sentences[i]), _flags(text))
            return _Candidate(first, match, None)
    for i in anchors:
        for j in (i - 1, i + 1):
            if 0 <= j < len(sentences) and all(cues[i][k] or cues[j][k] for k in (0, 1)):
                match = AdjacentBlood(locator(i), medium, j, _hash(sentences[j]),
                                      _flags(sentences[i]), _flags(sentences[j]), _flags(text))
                return _Candidate(first, None, match)
    return _Candidate(first, None, None)


def _candidates(index: EvidenceIndex, hsa: str, medium: str) -> tuple[_Candidate, ...]:
    if (not isinstance(index, EvidenceIndex) or type(hsa) is not str or
            not re.fullmatch(r"hsa[0-9]{5}", hsa) or type(medium) is not str or medium not in _MEDIUM):
        raise ValueError("expected a verified index, hsa accession and serum/plasma")
    db = index._db
    if db.execute("PRAGMA query_only").fetchone()[0] != 1:
        raise ValueError("read-only evidence index required")
    found = []
    with closing(db.execute(_SQL, (hsa, medium))) as cursor:
        for _, group in groupby(cursor, key=lambda r: r["pmid"]):
            result = _article(db, group, medium)
            if result is not None:
                found.append(result)
    if len({x.first.pmid for x in found}) != len(found):
        raise ValueError("repeated article")
    return tuple(found)


def _lookup(index, hsa, medium, limit, adjacent):
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("expected integer limit from 1 to 10")
    matches = _candidates(index, hsa, medium)
    results = (x.adjacent if adjacent else x.same for x in matches)
    return tuple(z for z in results if z is not None)[:limit]


def lookup_strict_blood(index: EvidenceIndex, hsa: str, medium: str,
                        limit: int = 3) -> tuple[CitationContext, ...]:
    """Find same-sentence phrase, medium and indexed tumor words, one locator per PMID.

    Use only a previously audited index with its independently trusted digest.
    Word co-occurrence does not establish any relation, specimen or diagnosis.
    """
    return _lookup(index, hsa, medium, limit, False)


def lookup_adjacent_blood(index: EvidenceIndex, hsa: str, medium: str,
                          limit: int = 3) -> tuple[AdjacentBlood, ...]:
    """Return neighboring-sentence leads only where the same query has no strict hit for the PMID."""
    return _lookup(index, hsa, medium, limit, True)


def verify_blood_locator(index: EvidenceIndex, record) -> bool:
    """Reconstruct a canonical record with both hashes, flags and any neighboring locator."""
    if type(record) not in (CitationContext, AdjacentBlood) or type(record.citation) is not Citation:
        raise ValueError("expected a blood locator")
    c = record.citation
    if (c.role != "blood_phrase" or type(c.index) is not int or
            (isinstance(record, AdjacentBlood) and type(record.neighbor_index) is not int)):
        raise ValueError("invalid blood locator")
    for x in _candidates(index, c.hsa, record.medium):
        if x.first.pmid == c.pmid and record in (x.same, x.adjacent):
            return True
    raise ValueError("locator does not match the sealed index")
