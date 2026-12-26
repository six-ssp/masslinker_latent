"""Synthetic records only. No internet or private study files."""
from contextlib import closing
from hashlib import sha256
import sqlite3

import pytest

from masslinker_latent.evidence import EvidenceIndex


def hashtext(text):
    return sha256(text.encode()).hexdigest()


def sample(tmp_path, *, fault=False):
    path = tmp_path / "library.sqlite3"
    body = "Synthetic background. A control term activates a signal."
    quote = body.split(". ", 1)[1]
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE pathway(hsa, disease);
        CREATE TABLE article(pmid,doi,license,abstract,abstract_text,digest,year);
        CREATE TABLE clinical_context(pmid,medium);
        CREATE TABLE evidence(hsa,pmid,role,field,ordinal,term,cue,sentence_sha);
        INSERT INTO pathway VALUES ('hsa00001',0), ('hsa00002',1), ('hsa00003',0);
        INSERT INTO clinical_context VALUES ('101','serum');
        """)
        for k in ["101", "102", "103"]:
            db.execute("INSERT INTO article VALUES (?,?,?,?,?,?,?)",
                       (k, "synthetic/" + k, "cc by", body, body, hashtext(body), 2025))
        for h in ["hsa00001", "hsa00002"]:
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)",
                       (h, "101", "blood_phrase", "abstract_text", -1, "control term", "", ""))
            for _ in range(2):
                db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)",
                           (h, "102", "cancer_cue", "abstract", 1, "control term", "activates",
                            hashtext(quote if not fault else "tampered")))
        for role in ("topic_only", "kegg_citation", "disease_metadata", "blood_phrase"):
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)",
                       ("hsa00003", "103", role, "title", -1, "control term", "", ""))
        db.commit()
    return path, sha256(path.read_bytes()).hexdigest()


def test_medium_deduplication_and_disease_isolation(tmp_path):
    path, digest = sample(tmp_path)
    with EvidenceIndex(path, digest) as db:
        serum = db.lookup("hsa00001", "serum")
        assert [r.pmid for r in serum] == ["101", "102"]
        assert db.lookup("hsa00001", "serum", 1) == serum[:1]
        assert db.lookup("hsa00001", "plasma") == serum[1:]
        assert all(r.index == 1 for r in serum)
        assert serum[0].sentence_sha256 == hashtext("A control term activates a signal.")
        assert db.lookup("hsa00002", "serum") == ()
        assert db.lookup("hsa00003", "serum") == ()
        for args in [("diagnosis", "serum"), ("hsa00001", "unsupported"),
                     ("hsa00001", "serum", 11)]:
            with pytest.raises(ValueError):
                db.lookup(*args)


def test_reject_modified_inputs(tmp_path):
    path, digest = sample(tmp_path, fault=True)
    with pytest.raises(ValueError, match="digest"):
        EvidenceIndex(path, "0" * 64)
    with EvidenceIndex(path, digest) as db:
        with pytest.raises(ValueError, match="sentence digest"):
            db.lookup("hsa00001", "plasma")
