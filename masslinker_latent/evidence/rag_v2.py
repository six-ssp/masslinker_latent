"""Read-only, two-tier abstract locators for spectral_evidence_card_v2.

The only query inputs are public hsa accessions and a serum/plasma token.
This module never consumes a model score, sample record or clinical outcome.
It returns provenance, not article text or diagnostic claims.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import html
import json
from pathlib import Path
import re
import sqlite3

from .lookup import _file_hash, _hash, normalize


RAG_FIELDS = frozenset({
    "hsa_id", "pmid", "doi", "license", "evidence_tier", "medium_match",
    "scope_caution", "abstract_sha256", "sentence_sha256", "sentence_index",
    "support_scope", "requires_manual_review", "forbid_individual_diagnosis",
})
_BLOOD = "biofluid_abstract"
_BACKGROUND = "mechanism_background_only"
_CAUTION = {
    _BLOOD: "abstract-level association; not validated for individual diagnosis",
    _BACKGROUND: "mechanism background only; not validated for individual diagnosis",
}
_MEDIA = ("serum", "plasma")
_NOT_BLOOD = re.compile(
    r"\b(?:fetal|foetal|calf|bovine|horse|donkey|goat)\s+serum\b"
    r"|\bserum (?:free|starv\w*|depriv\w*|supplemented|containing|replacement)\b"
    r"|\b(?:cold|atmospheric|coupled|argon|thermal|discharge|nonthermal) plasma\b"
    r"|\bplasma (?:membrane\w*|cell\w*|ionization|jets?|discharge|treatment)\b"
)
_PAPER = "SELECT pmid,doi,license,title,abstract,abstract_text,digest FROM article"


def _clean(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def _sentences(text):
    # Same rendering and zero-based offsets as the original collection.
    return re.split(r"(?<=[.!?])\s+", text)


def _verified_text(row):
    if (not re.fullmatch(r"[1-9][0-9]*", row["pmid"])
            or not re.fullmatch(r"10\.\d{4,9}/\S+", row["doi"])
            or row["license"] not in {"cc by", "cc0"}):
        raise ValueError("invalid PMID, DOI or license")
    text = _clean(row["abstract"])
    if not text or _hash(row["abstract"]) != row["digest"] or text != row["abstract_text"]:
        raise ValueError("unverified abstract")
    return text


def _read(path, digest):
    if _file_hash(path) != digest:
        raise ValueError("reference file digest mismatch")
    return json.loads(path.read_bytes())


def _compact(text):
    return normalize(text).replace(" ", "")


class _Exclusions:
    def __init__(self, deny):
        self.pmids = frozenset(deny["pmids"])
        codes = list(deny["accessions"]) + list(deny["previous"]) + list(deny["dois"])
        self.tokens = tuple(_compact(s) for s in codes)
        if not self.pmids or not codes or not all(self.tokens):
            raise ValueError("empty exclusion policy")

    def reason(self, row):
        if row["pmid"] in self.pmids:
            return "pmid"
        text = _compact(row["title"] + " " + row["abstract_text"] + " " + row["doi"])
        if any(token in text for token in self.tokens):
            return "accession_or_doi"
        if "prostat" in text:
            return "prostate"
        if ("earlydetectionresearchnetwork" in text or
                re.search(r"\bedrn\b", row["title"] + " " + row["abstract_text"], re.I)):
            return "recruitment"
        return None


def _terms(hsa, official_name):
    """Use literal pathway names and tightly delimited name variants only."""
    title = official_name.split(" - Homo sapiens")[0]
    name = normalize(title)
    if not name:
        raise ValueError("empty pathway name")
    keys = {hsa, name}
    # Allow a parenthesized alternative cycle name, two independent routes
    # separated by a slash, and generic suffixes in official pathway names.
    if name.endswith(" signaling pathway"):
        keys.add(name.removesuffix(" pathway"))
    if name.endswith(" animal"):
        keys.add(name.removesuffix(" animal"))
    if " / " in title and " - " not in title:
        keys.update(normalize(part) for part in title.split(" / "))
    cycle = re.fullmatch(r"(.+ cycle) \((.+ cycle)\)", title)
    if cycle:
        keys.update(normalize(part) for part in cycle.groups())
    return tuple(sorted(keys))


def _media(text):
    return frozenset(_NOT_BLOOD.sub(" ", text).split()).intersection(_MEDIA)


@dataclass(frozen=True)
class _Anchor:
    hsa: str
    pmid: str
    doi: str
    license: str
    abstract: str
    sentence: str
    ordinal: int
    medium: str
    scope: str
    relevance: int

    def locator(self):
        tier = _BACKGROUND if self.medium == "none" else _BLOOD
        return dict(hsa_id=self.hsa, pmid=self.pmid, doi=self.doi, license=self.license,
                    evidence_tier=tier, medium_match=self.medium, scope_caution=_CAUTION[tier],
                    abstract_sha256=self.abstract, sentence_sha256=self.sentence,
                    sentence_index=self.ordinal, support_scope=self.scope,
                    requires_manual_review=True, forbid_individual_diagnosis=True)


def _anchors(row, terms):
    sentences = _sentences(row["abstract_text"])
    texts = [normalize(_clean(row["title"])), *map(normalize, sentences)]
    media = [_media(t) for t in texts]
    present = set().union(*media)
    positions = defaultdict(set)
    for j, line in enumerate(texts):
        padded = " " + line + " "
        for token in set(line.split()).intersection(terms):
            for phrase, hsa in terms[token]:
                if phrase in padded:
                    # -1 denotes the title. Never hash the title as a sentence.
                    positions[hsa].add(j - 1)
    for hsa, positions_here in positions.items():
        in_title = -1 in positions_here
        body = sorted(positions_here - {-1})
        for medium in _MEDIA:
            match = "exact" if medium in present else "related" if present else "none"
            if body:
                i = min(body, key=lambda j: (medium not in media[j + 1],
                                              not media[j + 1], j))
                scope = ("background" if not present else
                         "same_sentence" if media[i + 1] else "abstract")
            else:
                # A title-only pathway can support an abstract-level hit if
                # a serum/plasma sentence can be located. It cannot be Tier 2.
                candidates = [j for j, m in enumerate(media[1:]) if m]
                if not candidates:
                    continue
                i = min(candidates, key=lambda j: (medium not in media[j + 1], j))
                scope = "pathway_title_only"
            score = (8 * bool(body) + 4 * (scope == "same_sentence")
                     + 2 * in_title + min(3, len(body)))
            yield medium, _Anchor(hsa, row["pmid"], row["doi"], row["license"],
                                  row["digest"], _hash(sentences[i]), i, match, scope, score)


def _rank(item):
    return (item.medium != "exact", -item.relevance, int(item.pmid), item.ordinal)


class DualTierRAG:
    """Local sealed lookup. Use open_local for the full archived catalog.

    The general constructor takes an independently verified SQLite digest,
    the official pathway dictionary and a mandatory exclusion manifest.
    """

    def __init__(self, database, expected_digest, *, pathways, denied):
        path = Path(database).resolve(strict=True)
        if _file_hash(path) != expected_digest:
            raise ValueError("unexpected SQLite digest")
        self._policy = _Exclusions(denied)
        self._db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("PRAGMA query_only=ON")
            self._index(pathways)
        except Exception:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._db.close()

    def _index(self, pathways):
        expected = {p["accession"]: (p["official_name"], p["class_parts"][0] == "Human Diseases")
                    for p in pathways}
        actual = {r[0]: (r[1], r[2]) for r in self._db.execute("SELECT hsa,name,disease FROM pathway")}
        if expected != actual or not expected or len(expected) != len(pathways):
            raise ValueError("pathway catalog or disease mask mismatch")
        self._ids = frozenset(expected)
        terms = defaultdict(list)
        for hsa, (name, disease) in expected.items():
            if not re.fullmatch(r"hsa[0-9]{5}", hsa):
                raise ValueError("invalid public accession")
            if not disease:
                for phrase in _terms(hsa, name):
                    terms[phrase.split()[0]].append((" " + phrase + " ", hsa))

        self._digests = {}
        self._dois = set()
        self._licenses = Counter()
        skipped = Counter()
        buckets = defaultdict(list)
        for row in self._db.execute(_PAPER):
            self._record(row)
            reason = self._policy.reason(row)
            if reason:
                skipped[reason] += 1
                continue
            for medium, item in _anchors(row, terms):
                buckets[item.hsa, medium, item.medium != "none"].append(item)
        self._buckets = {k: tuple(sorted(v, key=_rank)) for k, v in buckets.items()}
        self.counts = dict(database=len(self._digests), searchable=len(self._digests) - sum(skipped.values()),
                           excluded=dict(skipped), blocked_pmids=len(self._policy.pmids),
                           disease_paths=sum(d for _, d in expected.values()))

    def _record(self, row):
        _verified_text(row)
        key, doi = row["pmid"], row["doi"].casefold()
        if key in self._digests or doi in self._dois:
            raise ValueError("duplicate PMID or DOI")
        self._dois.add(doi)
        self._digests[key] = row["digest"]
        self._licenses[row["license"]] += 1

    @classmethod
    def open_local(cls, root):
        """Check the pre-existing independent seals, including bibliography-only items."""
        root = Path(root)
        kb = root / "kb" / "local"
        index = root / "kb2"
        source = index / "private"
        plan = _read(source / "plan.json", json.loads((index / "complete.json").read_bytes())["plan"])
        pathways = _read(kb / "kegg.json", plan["pins"]["kegg.json"])
        denied = _read(kb / "blocked.json", plan["pins"]["blocked.json"])
        digest = json.loads((index / "verified.json").read_bytes())["database"]
        status = json.loads((index / "catalog_status.json").read_bytes())
        catalog = _read(source / "catalog.json", status["catalog"])
        if catalog["index"] != digest or len(pathways) != 256 or len(set(denied["pmids"])) != 341:
            raise ValueError("wrong catalog, pathway dictionary or exclusions")
        instance = cls(source / "evidence.sqlite3", digest, pathways=pathways, denied=denied)
        try:
            instance._audit_catalog(source, catalog, status)
        except Exception:
            instance._db.close()
            raise
        return instance

    def _audit_catalog(self, source, catalog, status):
        for name, digest in catalog["supplements"].items():
            if Path(name).name != name or not name.endswith(".json"):
                raise ValueError("invalid bibliography file")
            supp = _read(source / "reference_only" / name, digest)
            if supp["role"] != "bibliography_only":
                raise ValueError("unrecognized document role")
            for key, row in supp["records"].items():
                if row["pmid"] != key:
                    raise ValueError("supplement PMID mismatch")
                # Validate the supplemental abstracts but never index them.
                self._record({**row, "abstract_text": _clean(row["abstract"])})
        n = len(self._digests)
        extra = n - self.counts["database"]
        if (n != status["total"] or extra != status["extra"]
                or self._digests != catalog["abstracts"] or self._licenses != status["licenses"]
                or (n, extra, self.counts["disease_paths"]) != (2317, 22, 67)):
            raise ValueError("bibliographic integrity check failed")
        self.counts.update(catalog=n, bibliography_only=extra, licenses=dict(self._licenses))

    def retrieve(self, hsa_ids, medium):
        """At most two blood hits or one background hit per eligible hsa.

        Prevent duplicates across a card. Give first articles priority over
        second articles. Never turn an existing blood hit into a background
        claim just because the same PMID was taken by another pathway.
        """
        if (type(medium) is not str or medium not in _MEDIA
                or type(hsa_ids) not in (list, tuple) or not 1 <= len(hsa_ids) <= 5
                or any(type(h) is not str or h not in self._ids for h in hsa_ids)
                or len(set(hsa_ids)) != len(hsa_ids)):
            raise ValueError("expected one to five distinct public IDs and a medium")
        seen = set()
        result = []
        for blood, limit in ((True, 2), (False, 1)):
            groups = {}
            for h in hsa_ids:
                if not blood and (h, medium, True) in self._buckets:
                    continue
                groups[h] = self._buckets.get((h, medium, blood), ())
            for _ in range(limit):
                for h in sorted(groups, key=lambda x: (len(groups[x]), x)):
                    top = next((a for a in groups[h] if a.pmid not in seen), None)
                    if top is not None:
                        seen.add(top.pmid)
                        result.append(top.locator())
        return result

    def verify(self, hsa_ids, medium, hits):
        """Reproduce rank and citation fields, then re-read every original locator."""
        expected = self.retrieve(hsa_ids, medium)
        if (type(hits) is not list or len(hits) != len(expected)
                or any(type(r) is not dict or r.keys() != RAG_FIELDS
                       or any(type(r[k]) is not type(e[k]) or r[k] != e[k] for k in RAG_FIELDS)
                       for r, e in zip(hits, expected))):
            raise ValueError("citation set, order or retrieval policy mismatch")
        for hit in hits:
            row = self._db.execute(_PAPER + " WHERE pmid=?", (hit["pmid"],)).fetchone()
            if row is None or self._policy.reason(row):
                raise ValueError("unknown or excluded article")
            sentences = _sentences(_verified_text(row))
            i = hit["sentence_index"]
            if (hit["doi"] != row["doi"] or hit["license"] != row["license"]
                    or hit["abstract_sha256"] != row["digest"] or not 0 <= i < len(sentences)
                    or hit["sentence_sha256"] != _hash(sentences[i])):
                raise ValueError("article or sentence verification failed")
        return len(hits)
