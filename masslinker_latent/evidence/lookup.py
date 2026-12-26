"""Traceable local lookup with no disease query, sample identifiers or free text."""
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import html
from pathlib import Path
import re
import sqlite3
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.casefold())
    text = text.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    return " ".join(re.findall("[a-z0-9]+", text))


def _hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Citation:
    """A locator, not a medical claim or a copy of the abstract."""
    hsa: str
    pmid: str
    doi: str
    role: str
    index: int
    abstract_sha256: str
    sentence_sha256: str

    @property
    def source(self):
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


class EvidenceIndex:
    """Offline, read-only research lookup. Use as a context manager.

    The database must be independently audited and sealed. The two supported
    roles are an exact phrase in a blood-context article and a pathway phrase
    with a mechanism cue in one sentence. Neither implies a study in a specific
    cohort or a direction of effect. Other bibliographic links are not exposed.
    """
    def __init__(self, path, expected_digest: str):
        path = Path(path).resolve(strict=True)
        if _file_hash(path) != expected_digest:
            raise ValueError("unexpected evidence database digest")
        conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA query_only=ON")
        self._db = conn
        self.lookup = lru_cache(maxsize=1024)(self._lookup)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lookup.cache_clear()
        self._db.close()

    @staticmethod
    def _verify(row):
        pmid = row["pmid"]
        if not re.fullmatch(r"[1-9][0-9]*", pmid) or not row["doi"]:
            raise ValueError("missing PMID or DOI")
        if row["license"] not in {"cc by", "cc0"}:
            raise ValueError("unapproved licensing metadata")
        if _hash(row["abstract"]) != row["digest"]:
            raise ValueError("abstract digest mismatch")
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", row["abstract"])).split())
        if text != row["abstract_text"]:
            raise ValueError("abstract text mismatch")
        sentences = re.split(r"(?<=[.!?])\s+", text)
        term = row["term"]
        if not term or term != normalize(term):
            raise ValueError("invalid phrase")
        index = row["ordinal"]
        if row["role"] == "blood_phrase":
            # Do not turn title-only or cross-sentence links into sentence evidence.
            if row["field"] != "abstract_text":
                return None
            index = next((j for j, s in enumerate(sentences)
                          if f" {term} " in f" {normalize(s)} "), -1)
            if index < 0:
                return None
        if not 0 <= index < len(sentences):
            raise ValueError("invalid sentence offset")
        sentence = sentences[index]
        if f" {term} " not in f" {normalize(sentence)} ":
            raise ValueError("missing pathway phrase")
        if row["role"] == "cancer_cue":
            if _hash(sentence) != row["sentence_sha"] or not row["cue"]:
                raise ValueError("sentence digest or cue mismatch")
            if row["cue"].casefold() not in sentence.casefold():
                raise ValueError("missing cue")
        return Citation(row["hsa"], pmid, row["doi"], row["role"], index,
                        row["digest"], _hash(sentence))

    def _lookup(self, hsa: str, medium: str, limit: int = 3) -> tuple[Citation, ...]:
        if not re.fullmatch(r"hsa[0-9]{5}", hsa):
            raise ValueError("expected one public hsa accession")
        if medium not in {"serum", "plasma"} or type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("invalid medium or limit")
        sql = """
            SELECT e.*,a.doi,a.license,a.abstract,a.abstract_text,a.digest
            FROM evidence e JOIN pathway p USING(hsa) JOIN article a USING(pmid)
            WHERE e.hsa=? AND p.disease=0 AND
            (e.role='cancer_cue' OR (e.role='blood_phrase' AND EXISTS
                (SELECT 1 FROM clinical_context c WHERE c.pmid=e.pmid AND c.medium=?)))
            ORDER BY CASE e.role WHEN 'blood_phrase' THEN 0 ELSE 1 END,
                     a.year DESC, e.pmid, e.ordinal, e.term
        """
        found = {}
        with closing(self._db.execute(sql, (hsa, medium))) as cursor:
            for row in cursor:
                citation = self._verify(row)
                if citation is not None:
                    found.setdefault(citation.pmid, citation)
                if len(found) == limit:
                    break
        return tuple(found.values())
