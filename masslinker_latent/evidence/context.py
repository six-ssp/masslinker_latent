"""Optional lexical checks on verified citations. No text or inference is returned."""
from contextlib import closing
from dataclasses import dataclass, field
import re
from typing import Literal

from .lookup import Citation, EvidenceIndex

Level = Literal["same_sentence", "abstract_only", "missing"]


@dataclass(frozen=True)
class CitationContext:
    citation: Citation
    medium: str
    joint: Level
    sentence_flags: tuple[str, ...]
    abstract_flags: tuple[str, ...]
    requires_manual_review: bool = field(default=True, init=False)

    @property
    def role(self) -> str:
        return self.citation.role


def _words(pattern):
    return re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])", re.I)


# Fixed vocabulary from the article index. Callers cannot supply disease terms.
_MEDIUM = {name: _words(name) for name in ("serum", "plasma")}
_GROUPS = {
    "lung": _words("lung cancer|lung adenocarcinoma|lung carcinoma|NSCLC"),
    "pancreas": _words("pancreatic cancer|pancreatic ductal adenocarcinoma|pancreatic adenocarcinoma|PDAC"),
    "renal": _words("kidney cancer|renal cancer|renal cell carcinoma|clear cell renal cell carcinoma"),
    "breast": _words("breast cancer|breast carcinoma|breast adenocarcinoma"),
}
_FLAGS = {
    "negative": _words(r"no|not|never|without|neither|nor|cannot|lack(?:s|ed|ing)?|fail(?:s|ed|ing)? to"),
    "cell_word": _words(r"cells?|cellular"),
    "culture_or_vitro": _words(r"in[ -]vitro|ex[ -]vivo|cell[ -]lines?|cell[ -]cultures?|"
                               r"cultured cells?|organoids?|cell[ -]based"),
    "animal": _words(r"animals?|mice|mouse|murine|rats?|xenografts?|zebrafish|rabbits?|"
                     r"hamsters?|rodents?|canine|porcine|bovine|monkeys?|drosophila"),
    "ambiguous_medium": _words(r"plasma[ -](?:membranes?|cells?)|serum[ -]free|"
                               r"(?:bovine|calf|horse|mouse|murine|rat) serum"),
}


def _flags(text):
    return tuple(name for name, pattern in _FLAGS.items() if pattern.search(text))


def _locate(db, citation):
    # Recheck even cached results, including the raw abstract, normalized text,
    # first matching phrase, sentence position, both hashes and mechanism cue.
    sql = """
        SELECT e.*,a.doi,a.license,a.abstract,a.abstract_text,a.digest
        FROM evidence e JOIN pathway p USING(hsa) JOIN article a USING(pmid)
        WHERE e.hsa=? AND e.pmid=? AND e.role=? AND p.disease=0
        ORDER BY e.ordinal,e.term
    """
    with closing(db.execute(sql, (citation.hsa, citation.pmid, citation.role))) as rows:
        for row in rows:
            bound = EvidenceIndex._verify(row)
            if bound is None:
                continue
            if bound != citation or (citation.role == "cancer_cue" and row["field"] != "abstract"):
                break
            text = row["abstract_text"]
            return text, re.split(r"(?<=[.!?])\s+", text)[citation.index]
    raise ValueError("citation does not match the indexed evidence")


def _context(db, citation, medium):
    if citation.role == "blood_phrase":
        sql = "SELECT tumor FROM clinical_context WHERE pmid=? AND medium=?"
        with closing(db.execute(sql, (citation.pmid, medium))) as rows:
            groups = {row[0] for row in rows}
        if not groups or not groups <= _GROUPS.keys():
            raise ValueError("missing or unknown article context")
    elif citation.role == "cancer_cue":
        groups = _GROUPS.keys()
    else:
        raise ValueError("unsupported evidence role")
    text, sentence = _locate(db, citation)

    def joint(part):
        return _MEDIUM[medium].search(part) and any(_GROUPS[k].search(part) for k in groups)

    level = "same_sentence" if joint(sentence) else "abstract_only" if joint(text) else "missing"
    return CitationContext(citation, medium, level, _flags(sentence), _flags(text))


def lookup_context(index: EvidenceIndex, hsa: str, medium: str, limit: int = 3) -> tuple[CitationContext, ...]:
    """Annotate the original ranking without changing the query or picking another sentence.

    Joint presence requires the requested medium and an indexed tumor group
    for blood articles. Mechanism articles are checked against any of the four
    groups. The title is excluded. Flags are literal cues, with no assessment
    of negation scope, study population or evidential support.
    """
    if (not isinstance(index, EvidenceIndex) or type(hsa) is not str or not re.fullmatch(r"hsa[0-9]{5}", hsa)
            or type(medium) is not str or medium not in _MEDIUM
            or type(limit) is not int or not 1 <= limit <= 10):
        raise ValueError("expected a verified index, hsa accession, serum/plasma and integer limit")
    db = index._db
    if db.execute("PRAGMA query_only").fetchone()[0] != 1:
        raise ValueError("read-only evidence index required")
    citations = index.lookup(hsa, medium, limit)
    if (len(citations) > limit or any(not isinstance(c, Citation) or c.hsa != hsa for c in citations)
            or len({c.pmid for c in citations}) != len(citations)):
        raise ValueError("invalid citation roster")
    return tuple(_context(db, c, medium) for c in citations)
