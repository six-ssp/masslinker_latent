"""Match a sealed local KEGG module supplement to the audited pathway order."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re

from .lookup import EvidenceIndex


@dataclass(frozen=True)
class ModuleLink:
    accession: str
    label: str

    @property
    def url(self):
        return f"https://www.kegg.jp/entry/{self.accession}"


@dataclass(frozen=True)
class PathwayMetadata:
    hsa: str
    position: int
    title: str
    category: str
    description_sha256: str | None
    modules: tuple[ModuleLink, ...]
    response_sha256: str
    review_only: bool = field(default=True, init=False)


def _canonical(text):
    return " ".join(text.split())


def _record(row, source):
    key, index = row["hsa"], row["idx"]
    if (source["pathway_index"] != index or source["accession"] != key
            or not re.fullmatch(r"hsa[0-9]{5}", key)):
        raise ValueError("pathway order mismatch")
    agrees = (source["title"] == _canonical(row["name"])
              and source["category"] == _canonical(row["category"])
              and source["has_description"] == bool(row["has_description"]))
    if source["source_verified"] is not agrees:
        raise ValueError("annotation snapshot disagreement")
    restricted = bool(row["disease"]) or not agrees
    if source["metadata_only"] is not restricted:
        raise ValueError("inconsistent retrieval eligibility")
    if restricted:
        return None
    response, description = source["response_sha256"], source["original_description_sha256"]
    if (not re.fullmatch(r"[a-f0-9]{64}", response)
            or (description is not None and not re.fullmatch(r"[a-f0-9]{64}", description))
            or row["has_description"] != int(description is not None)):
        raise ValueError("missing provenance")
    if not re.fullmatch(r"https://rest\.kegg\.jp/get/hsa[0-9]{5}(?:\+hsa[0-9]{5}){0,9}", source["source"]):
        raise ValueError("unexpected source")
    if key not in source["source"].split("/")[-1].split("+"):
        raise ValueError("pathway missing from source batch")
    links = []
    seen = set()
    for entry in source["modules"]:
        code = entry["code"]
        if (not re.fullmatch(r"hsa_M[0-9]{5}", code) or code in seen
                or not entry["name"].strip()):
            raise ValueError("invalid module")
        module = ModuleLink(code, entry["name"])
        if module.url != entry["link"]:
            raise ValueError("inconsistent module link")
        seen.add(code)
        links.append(module)
    return PathwayMetadata(key, index, row["name"], row["category"], description,
                           tuple(links), response)


class PathwayCatalog:
    """Local research metadata only. An absent description stays absent.

    Use the digest of an independently sealed supplement. Only entries that
    agree with the literature index and pass its disease exclusion are exposed.
    Module labels describe a pathway entry, not activity in a specimen.
    """

    def __init__(self, index: EvidenceIndex, path, expected_digest: str):
        if (not isinstance(index, EvidenceIndex)
                or index._db.execute("PRAGMA query_only").fetchone()[0] != 1):
            raise ValueError("read-only index required")
        text = Path(path).read_bytes()
        if sha256(text).hexdigest() != expected_digest:
            raise ValueError("unexpected module supplement digest")
        supplement = json.loads(text)
        rows = list(index._db.execute("SELECT * FROM pathway ORDER BY idx"))
        if len(rows) != 256 or [r["idx"] for r in rows] != list(range(256)):
            raise ValueError("expected all 256 ordered human pathways")
        self._entries = {row["hsa"]: _record(row, item)
                         for row, item in zip(rows, supplement, strict=True)}
        if len(self._entries) != len(rows):
            raise ValueError("duplicate pathway")

    def lookup(self, hsa: str) -> PathwayMetadata | None:
        if type(hsa) is not str or not re.fullmatch(r"hsa[0-9]{5}", hsa):
            raise ValueError("expected one human pathway ID")
        return self._entries.get(hsa)
