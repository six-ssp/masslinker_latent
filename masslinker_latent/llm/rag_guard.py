"""M5-only deny overlay for the immutable dual-tier abstract catalog.

The historical ledger and SQLite file stay byte-identical. A trusted manifest
pin is mandatory. Only counts leave the metadata scan, never article text.
"""
from collections import Counter
from contextlib import closing
import html
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import unquote

from ..evidence.lookup import _file_hash
from ..evidence.rag_v2 import DualTierRAG, _Exclusions, _clean, _read


_FIELDS = ("pmid", "pmcid", "doi", "title", "authors", "abstract_text", "url")
_EXTRA = {"accessions", "dois", "pmids", "centers"}


def _tokens(value):
    # Preserve non-ASCII organization names. Handle DOI URLs and markup.
    text = _clean(html.unescape(unquote(value)))
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _inputs(root):
    local = root / "kb/local"
    source = root / "kb2/private"
    return {"database": source/"evidence.sqlite3", "catalog": source/"catalog.json",
            "blocked": local/"blocked.json", "kegg": local/"kegg.json",
            "status": root/"kb2/catalog_status.json"}


def _validate(extra):
    if not isinstance(extra, dict) or set(extra) != _EXTRA:
        raise ValueError("missing exclusion class")
    for key, values in extra.items():
        if (not isinstance(values, list) or not values or
                not all(isinstance(v, str) and _tokens(v) for v in values)):
            raise ValueError("empty or malformed exclusion")
    if (not all(re.fullmatch(r"[1-9][0-9]+", v) for v in extra["pmids"])
            or not all(re.fullmatch(r"10\.\d{4,9}/\S+", v) for v in extra["dois"])):
        raise ValueError("malformed PMID or DOI")


def make_policy(root, *, extra):
    """Bind the append-only exclusions to the independently sealed M4 inputs."""
    _validate(extra)
    root = Path(root)
    pins = {key: _file_hash(path) for key, path in _inputs(root).items()}
    release = root/"kb2"
    catalog_plan = _read(release/"private/plan.json",
                         json.loads((release/"complete.json").read_bytes())["plan"])
    for key, name in (("blocked", "blocked.json"), ("kegg", "kegg.json")):
        if catalog_plan["pins"][name] != pins[key]:
            raise ValueError("changed historical dictionary or deny list")
    if (json.loads((release/"verified.json").read_bytes())["database"] != pins["database"]
            or json.loads(_inputs(root)["status"].read_bytes())["catalog"] != pins["catalog"]):
        raise ValueError("changed literature archive")
    return {"version": "m5-ro-1", "pins": pins,
            "extra": {k: sorted(set(v)) for k, v in extra.items()}}


class _Overlay:
    """Resolve aliases to excluded PMIDs before any anchors are indexed."""

    def __init__(self, original, extra):
        _validate(extra)
        self.before = _Exclusions(original)
        self.added = set(extra["pmids"])
        self.pmids = self.added.union(original["pmids"])
        self.terms = []
        for key in ("accessions", "dois", "centers"):
            values = list(extra[key]) + list(original.get(key, []))
            if key == "accessions":
                values += original["previous"]
            for value in values:
                compact = "".join(_tokens(value))
                short = key == "centers" and compact.isascii() and len(compact) <= 5
                self.terms.append((key, compact, short))

    def match(self, row):
        reasons = set()
        if row["pmid"] in self.pmids:
            reasons.add("pmids")
        for field in _FIELDS:
            words = _tokens(row[field] or "")
            compact = "".join(words)
            for key, term, short in self.terms:
                if term in (words if short else compact):
                    reasons.add(key)
            if self.added.intersection(words) or any(
                    "pmid"+key in compact or "pubmed"+key in compact for key in self.added):
                reasons.add("pmids")
        return reasons

    def compile(self, rows):
        counts = Counter(total=0, historical=0, matched=0, additional=0)
        excluded = set(self.pmids)
        for row in rows:
            reasons = self.match(row)
            old = bool(self.before.reason(row))
            counts["total"] += 1
            counts["historical"] += old
            counts["matched"] += bool(reasons)
            counts["additional"] += bool(reasons) and not old
            counts.update(reasons)
            if reasons:
                excluded.add(row["pmid"])
        return excluded, dict(counts)


def open_guarded(root, policy_path, expected_sha256):
    """Open an M5 RAG index. Use it for both retrieve() and verify()/project()."""
    paths = _inputs(Path(root))
    manifest = _read(Path(policy_path), expected_sha256)
    if (manifest.get("version") != "m5-ro-1"
            or manifest["pins"] != {k: _file_hash(p) for k, p in paths.items()}):
        raise ValueError("unexpected M5 inputs")
    pins = manifest["pins"]
    catalog = _read(paths["catalog"], pins["catalog"])
    blocked = _read(paths["blocked"], pins["blocked"])
    status = _read(paths["status"], pins["status"])
    pathways = _read(paths["kegg"], pins["kegg"])
    if (catalog["index"] != pins["database"] or status["catalog"] != pins["catalog"]
            or len(pathways) != 256 or len(set(blocked["pmids"])) != 341):
        raise ValueError("wrong archive")
    policy = _Overlay(blocked, manifest["extra"])
    src = paths["database"].resolve(strict=True)
    with closing(sqlite3.connect(src.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        pmids, report = policy.compile(db.execute("SELECT "+",".join(_FIELDS)+" FROM article"))

    def extras():
        for name, digest in catalog["supplements"].items():
            if Path(name).name != name or not name.endswith(".json"):
                raise ValueError("bad supplement")
            doc = _read(src.parent/"reference_only"/name, digest)
            for row in doc["records"].values():
                yield dict(row, abstract_text=_clean(row["abstract"]))

    supplement, separate = policy.compile(extras())
    denied = dict(blocked, pmids=sorted(pmids | supplement))
    instance = DualTierRAG(src, pins["database"], pathways=pathways, denied=denied)
    try:
        instance._audit_catalog(src.parent, catalog, status)
        n = report["total"] - report["historical"] - report["additional"]
        if n != instance.counts["searchable"] or separate["total"] != status["extra"]:
            raise ValueError("coverage mismatch")
        instance.counts.update(m5_main=report, m5_supplement=separate)
        return instance
    except Exception:
        instance._db.close()
        raise
