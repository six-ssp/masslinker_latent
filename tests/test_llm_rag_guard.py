"""Synthetic article identifiers, institutions and catalog only."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence.rag_v2 import DualTierRAG
from masslinker_latent.llm.rag_guard import _Overlay, _validate, open_guarded


ORIGINAL = dict(pmids=["700"], dois=["10.9999/old"], accessions=["ST900900"],
                previous=["ST900999"])
EXTRA = dict(pmids=["720"], dois=["10.9999/amber.42"],
             accessions=["AN900777"], centers=["Indigo University", "天青医院", "XYZ"])


def article(key="710", **fields):
    paper = dict(pmid=key, pmcid="", doi="10.9999/" + key, title="Indigo",
                 authors="A. Test", abstract_text="Amber cycle serum.", url="")
    paper.update(fields)
    return paper


@pytest.mark.parametrize("field,value,reason", [
    ("pmid", "720", "pmids"),
    ("abstract_text", "PMID720", "pmids"),
    ("url", "https://example.invalid/lookup/720", "pmids"),
    ("abstract_text", "A.n. 900777", "accessions"),
    ("pmcid", "ST900999", "accessions"),
    ("doi", "10.9999/AMBER.42", "dois"),
    ("title", "https://doi.org/10.9999%2Famber.42", "dois"),
    ("authors", "Study at Indigo <i>UniverSity</i>", "centers"),
    ("title", "天青 医院", "centers"),
    ("abstract_text", "xyz investigators", "centers"),
])
def test_aliases(field, value, reason):
    guard = _Overlay(ORIGINAL, EXTRA)
    assert reason in guard.match(article(**{field: value}))
    assert not guard.match(article(title="XYZ123 unrelated"))


def test_old_and_new_denials_apply_before_rank_and_reference_check(tmp_path):
    papers = [article("700"), article("701", authors="Indigo University"),
              article("702", title="AN900777"), article("703")]
    denied, stats = _Overlay(ORIGINAL, EXTRA).compile(papers)
    assert stats["historical"] == 1 and stats["additional"] == 2
    assert {"700", "701", "702", "720"} <= denied and "703" not in denied
    path = tmp_path/"library.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE pathway(hsa, name, disease);
            INSERT INTO pathway VALUES ('hsa90001','Amber cycle',0);
            CREATE TABLE article(pmid, doi, license, title, abstract, abstract_text, digest);
        """)
        for paper in papers:
            text = paper["abstract_text"]
            conn.execute("INSERT INTO article VALUES(?,?,?,?,?,?,?)",
                         (paper["pmid"], paper["doi"], "cc0", paper["title"], text, text,
                          sha256(text.encode()).hexdigest()))
        conn.commit()
    key = ["hsa90001"]
    paths = [dict(accession=key[0], official_name="Amber cycle", class_parts=["Metabolism"])]
    with DualTierRAG(path, sha256(path.read_bytes()).hexdigest(), pathways=paths,
                     denied=dict(ORIGINAL, pmids=sorted(denied))) as rag:
        hits = rag.retrieve(key, "serum")
        assert [h["pmid"] for h in hits] == ["703"]
        assert rag.verify(key, "serum", hits) == 1
        with pytest.raises(ValueError):
            rag.verify(key, "serum", [dict(hits[0], pmid="701")])


@pytest.mark.parametrize("field", list(EXTRA))
def test_no_empty_class(field):
    with pytest.raises(ValueError):
        _validate({**EXTRA, field: []})


def test_overlay_receipt_is_mandatory(tmp_path):
    policy = tmp_path/"overlay"
    policy.write_text(json.dumps(EXTRA))
    wanted = sha256(policy.read_bytes()).hexdigest()
    policy.write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        open_guarded(tmp_path, policy, wanted)
