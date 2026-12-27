"""Synthetic text and locator checks for the fixed review release."""
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence import claim_scope as scope
from masslinker_latent.evidence.lookup import EvidenceIndex
from masslinker_latent.evidence.strict_blood import (
    lookup_adjacent_blood, lookup_strict_blood, verify_blood_locator,
)


def save(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    # The articles, vocabulary and IDs here are all artificial.
    monkeypatch.setattr(scope, "_REVIEW", {
        "100": ("serum", 1, "type_a"),
        "101": ("serum", 4, "type_b"),
        "102": ("plasma", 1, "type_c"),
    })
    path = tmp_path / "fixture.db"
    manifest = tmp_path / "release.json"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE pathway(hsa,disease);
            CREATE TABLE article(pmid,doi,license,abstract,abstract_text,digest,year);
            CREATE TABLE clinical_context(pmid,tumor,medium);
            CREATE TABLE evidence(hsa,pmid,role,field,ordinal,term,cue,sentence_sha);
        """)
        for i in range(10):
            db.execute("INSERT INTO pathway VALUES (?,?)", (f"hsa{i:05d}", int(i == 7)))
        for i, pathways in enumerate(((0,), (1, 2, 3, 4, 6), (5,), (7, 8), (9,))):
            pmid = str(100+i)
            medium = "plasma" if i == 2 else "serum"
            phrase = "Synthetic marker" + ("." if i == 4 else "")
            text = f"Paper {i}. {phrase} for {medium} and PDAC."
            db.execute("INSERT INTO article VALUES (?,?,?,?,?,?,?)",
                       (pmid, "fixture/" + pmid, "cc0", text, text, sha256(text.encode()).hexdigest(), 2030))
            db.execute("INSERT INTO clinical_context VALUES (?, 'pancreas', ?)", (pmid, medium))
            for j in pathways:
                db.execute("INSERT INTO evidence VALUES (?,?,'blood_phrase','abstract_text',"
                           "-1,'synthetic marker','','')", (f"hsa{j:05d}", pmid))
        db.commit()
    with EvidenceIndex(path, sha256(path.read_bytes()).hexdigest()) as index:
        rows = []
        for i in range(6):
            medium = "plasma" if i == 5 else "serum"
            record, = lookup_strict_blood(index, f"hsa{i:05d}", medium)
            rows.append(dict(citation=asdict(record.citation), medium=medium))
        data = dict(version="strict_review_20261227", records=rows)
        yield index, manifest, data


def test_scope_and_article_count(bundle):
    index, file, data = bundle
    registry = scope.ReviewedScopes(index, file, save(file, data))
    hits = [registry.lookup(f"hsa{i:05d}", "plasma" if i == 5 else "serum")[0]
            for i in range(6)]
    assert [x.limitation for x in hits] == ["type_a"] + ["type_b"] * 4 + ["type_c"]
    assert len({x.context.citation.pmid for x in hits}) == 3
    assert all(x.requires_manual_review and not x.supports_individual_diagnosis for x in hits)
    assert "Synthetic marker" not in json.dumps([asdict(x) for x in hits])
    with pytest.raises(FrozenInstanceError):
        hits[0].supports_individual_diagnosis = True
    assert registry.lookup("hsa00000", "plasma") == ()
    assert registry.lookup("hsa00007", "serum") == ()
    assert registry.lookup("hsa99999", "serum") == ()
    for args in [("other", "serum"), ("hsa00000", "all")]:
        with pytest.raises(ValueError):
            registry.lookup(*args)
    with pytest.raises(TypeError):
        registry.lookup("hsa00000", "serum", disease="test")
    index._db.execute("PRAGMA query_only=OFF")
    with pytest.raises(ValueError):
        registry.lookup("hsa00000", "serum")


def test_valid_but_unreviewed_and_swapped(bundle):
    index, file, data = bundle
    registry = scope.ReviewedScopes(index, file, save(file, data))
    # A fifth pathway in an otherwise reviewed paper, an unknown paper and an adjacent hit.
    for i in (6, 8, 9):
        hsa = f"hsa{i:05d}"
        search = lookup_adjacent_blood if i == 9 else lookup_strict_blood
        record, = search(index, hsa, "serum")
        assert verify_blood_locator(index, record)
        assert registry.lookup(hsa, "serum") == ()
        with pytest.raises(ValueError):
            registry.verify(hsa, "serum", record)
    a, = lookup_strict_blood(index, "hsa00001", "serum")
    b, = lookup_strict_blood(index, "hsa00002", "serum")
    for changed in (b, replace(a, joint="missing"), replace(a, sentence_flags=("animal",)),
                    replace(a, citation=replace(a.citation, pmid="100")),
                    replace(a, citation=replace(a.citation, index=True)),
                    replace(a, citation=replace(a.citation, sentence_sha256="x"))):
        with pytest.raises(ValueError):
            registry.verify("hsa00001", "serum", changed)
    with pytest.raises(ValueError):
        registry.verify("hsa00001", "plasma", a)


@pytest.mark.parametrize("issue", ["signature", "version", "incomplete", "duplicate", "extra",
                                   "index", "pmid", "doi", "abstract_sha256", "sentence_sha256",
                                   "medium", "role", "hsa", "wrong_counts"])
def test_manifest_binding(bundle, issue):
    index, path, data = bundle
    rows = data["records"]
    if issue == "version":
        data["version"] = "later"
    elif issue == "incomplete":
        rows.pop()
    elif issue == "duplicate":
        rows[-1] = rows[0]
    elif issue == "extra":
        rows[0]["supports_individual_diagnosis"] = True
    elif issue == "medium":
        rows[0]["medium"] = "plasma"
    elif issue == "wrong_counts":
        z, = lookup_strict_blood(index, "hsa00006", "serum")
        rows[0]["citation"] = asdict(z.citation)
    elif issue != "signature":
        rows[0]["citation"][issue] = True if issue == "index" else "x"
    digest = save(path, data)
    with pytest.raises(ValueError):
        scope.ReviewedScopes(index, path, "x" if issue == "signature" else digest)
