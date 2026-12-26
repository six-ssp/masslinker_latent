"""No KEGG text, biomedical labels or individual records."""
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence.lookup import EvidenceIndex
from masslinker_latent.evidence.modules import PathwayCatalog


def fixture(tmp_path):
    db = tmp_path / "synthetic.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE pathway (hsa TEXT, idx INT, name TEXT, category TEXT, "
                 "disease INT, has_description INT)")
    rows = []
    for i in range(256):
        k = f"hsa{i:05d}"
        conn.execute("INSERT INTO pathway VALUES (?,?,?,?,?,?)",
                     (k, i, "Demo", "Section", int(i == 1), int(i == 3)))
        rows.append(dict(accession=k, pathway_index=i, title="Different" if i == 2 else "Demo",
                         category="Section", has_description=i == 3, source_verified=i != 2,
                         metadata_only=i in (1, 2), source="https://rest.kegg.jp/get/" + k,
                         original_description_sha256="a"*64 if i == 3 else None,
                         response_sha256="c"*64, modules=[
                             dict(code="hsa_M88888", name="Synthetic module",
                                  link="https://www.kegg.jp/entry/hsa_M88888")
                         ] if i == 0 else []))
    conn.commit()
    conn.close()
    return EvidenceIndex(db, sha256(db.read_bytes()).hexdigest()), rows


def write(path, rows):
    path.write_text(json.dumps(rows))
    return sha256(path.read_bytes()).hexdigest()


def test_provenance_and_suppression(tmp_path):
    db, rows = fixture(tmp_path)
    source = tmp_path / "fixture.json"
    with db:
        cat = PathwayCatalog(db, source, write(source, rows))
        a = cat.lookup("hsa00000")
        assert a.review_only and a.description_sha256 is None
        assert a.modules[0].accession == "hsa_M88888" and a.position == 0
        for i in (1, 2, 500):
            assert cat.lookup(f"hsa{i:05d}") is None
        b = cat.lookup("hsa00003")
        assert b.description_sha256 == "a"*64 and not b.modules
        with pytest.raises(ValueError):
            cat.lookup("sample")
        with pytest.raises(ValueError):
            PathwayCatalog(db, source, "b"*64)


@pytest.mark.parametrize("issue", ["order", "disease", "missing", "module", "url", "query", "title"])
def test_broken_metadata(tmp_path, issue):
    db, rows = fixture(tmp_path)
    source = tmp_path / "fixture.json"
    if issue == "order":
        rows.reverse()
    elif issue == "disease":
        rows[1]["metadata_only"] = False
    elif issue == "missing":
        rows.pop()
    elif issue == "module":
        rows[0]["modules"] *= 2
    elif issue == "url":
        rows[0]["modules"][0]["link"] = "other"
    elif issue == "query":
        rows[0]["source"] = rows[1]["source"]
    else:
        rows[0]["title"] = "Changed"
    with db, pytest.raises(ValueError):
        PathwayCatalog(db, source, write(source, rows))
