"""Synthetic-only review locators. No index, text or query from production."""
from contextlib import closing, contextmanager
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
import json
import sqlite3

import pytest

from masslinker_latent.evidence import EvidenceIndex
from masslinker_latent.evidence.context import lookup_context
from masslinker_latent.evidence.strict_blood import (
    lookup_adjacent_blood, lookup_strict_blood, verify_blood_locator,
)

H = "hsa00001"


def digest(s):
    return sha256(s.encode()).hexdigest()


@contextmanager
def fixture(path, broken=None, fillers=0):
    samples = [
        "Synthetic marker. Nothing else. Serum for PDAC.",
        "PDAC in serum. Synthetic marker in mice.",
        "Synthetic marker in serum. PDAC without cell lines.",
        "Synthetic marker. PDAC serum. Synthetic marker in serum and PDAC.",
        "Synthetic marker in serum. Zeta marker in serum and PDAC.",
        "Synthetic marker in plasma and PDAC. No cells.",
        "Synthetic marker in serum-free PDAC cells.",
        "Synthetic marker in serum and NSCLC.",
        "Synthetic marker in serum and PDAC.",
        "Synthetic marker in serum and PDAC.",
        "Synthetic marker in serum and PDAC.",
        "Synthetic marker in serum and PDAC.",
        "Synthetic. Marker in serum and PDAC.",
        "Synthetic markers in serum and PDAC. Synthetic marker.",
    ]
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE pathway(hsa,disease);
            CREATE TABLE article(pmid,doi,license,abstract,abstract_text,digest,year);
            CREATE TABLE clinical_context(pmid,tumor,medium);
            CREATE TABLE evidence(hsa,pmid,role,field,ordinal,term,cue,sentence_sha);
            INSERT INTO pathway VALUES ('hsa00001',0),('hsa00002',1);
        """)
        for i, text in enumerate(samples, 1):
            pmid = str(i+100)
            if i == 10:
                text = "Synthetic marker activates a target in serum and PDAC."
            raw = "<p>" + text + "</p>"
            db.execute("INSERT INTO article VALUES (?,?,?,?,?,?,?)",
                       (pmid, "synthetic/" + pmid, "cc0", raw, text, digest(raw), 2030-i))
            db.execute("INSERT INTO clinical_context VALUES (?,?,?)",
                       (pmid, "pancreas", "plasma" if i == 6 else "serum"))
            # A different medium must not supply the tumor group.
            if i == 8:
                db.execute("INSERT INTO clinical_context VALUES (?,?,?)", (pmid, "lung", "plasma"))
            role = {9: "kegg_citation", 10: "cancer_cue"}.get(i, "blood_phrase")
            hsa = "hsa00002" if i == 11 else H
            field = "title" if i == 12 else "abstract_text"
            terms = ["synthetic marker", "zeta marker"] if i == 5 else ["synthetic marker"]
            for term in terms:
                fields = (field, -1, term, "", "")
                if i == 10:
                    fields = ("abstract", 0, term, "activates", digest(text))
                db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)", (hsa, pmid, role, *fields))
        for i in range(fillers):
            pmid = str(500 + i)
            text = "Synthetic marker only."
            db.execute("INSERT INTO article VALUES (?,?,?,?,?,?,?)",
                       (pmid, "synthetic/" + pmid, "cc by", text, text, digest(text), 2050))
            db.execute("INSERT INTO clinical_context VALUES (?,?,?)", (pmid, "pancreas", "serum"))
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)",
                       (H, pmid, "blood_phrase", "abstract_text", -1, "synthetic marker", "", ""))
        if broken:
            db.execute(broken)
        db.commit()
    with EvidenceIndex(path, sha256(path.read_bytes()).hexdigest()) as index:
        yield index


def test_filter_first_and_recover_later_sentences(tmp_path):
    with fixture(tmp_path / "test.db") as index:
        old = lookup_context(index, H, "serum")
        assert len(old) == 3 and all(x.joint != "same_sentence" for x in old)
        strict = lookup_strict_blood(index, H, "serum")
        assert [(x.citation.pmid, x.citation.index) for x in strict] == [
            ("104", 2), ("105", 1), ("107", 0)]
        assert strict == lookup_strict_blood(index, H, "serum", 10)
        assert strict[:1] == lookup_strict_blood(index, H, "serum", 1)
        assert all(x.role == "blood_phrase" and x.joint == "same_sentence" for x in strict)
        assert all(verify_blood_locator(index, x) and x.requires_manual_review for x in strict)
        assert strict[0].citation.sentence_sha256 == digest("Synthetic marker in serum and PDAC.")
        assert "ambiguous_medium" in strict[2].sentence_flags
        assert lookup_context(index, H, "serum") == old
        assert lookup_strict_blood(index, "hsa00002", "serum") == ()
        assert lookup_strict_blood(index, "hsa99999", "serum") == ()
        plasma, = lookup_strict_blood(index, H, "plasma")
        assert plasma.citation.pmid == "106" and "negative" in plasma.abstract_flags
        assert "Synthetic marker" not in json.dumps([asdict(x) for x in strict])


def test_adjacent_does_not_promote_or_cross_documents(tmp_path):
    with fixture(tmp_path / "test.db") as index:
        adjacent = lookup_adjacent_blood(index, H, "serum")
        assert [(x.citation.pmid, x.citation.index, x.neighbor_index) for x in adjacent] == [
            ("102", 1, 0), ("103", 0, 1), ("114", 1, 0)]
        assert adjacent[0].neighbor_sha256 == digest("PDAC in serum.")
        assert "animal" in adjacent[0].sentence_flags
        assert "negative" in adjacent[1].neighbor_flags
        assert all(x.joint == "adjacent_sentences" and x.requires_manual_review for x in adjacent)
        assert all(verify_blood_locator(index, x) for x in adjacent)
        assert not {x.citation.pmid for x in adjacent} & {
            x.citation.pmid for x in lookup_strict_blood(index, H, "serum")}
        with pytest.raises(FrozenInstanceError):
            adjacent[0].requires_manual_review = False
        x = adjacent[0]
        for bad in [replace(x, neighbor_index=2), replace(x, neighbor_sha256="0"*64),
                    replace(x, medium="plasma"), replace(x, sentence_flags=()),
                    replace(x, citation=replace(x.citation, index=0))]:
            with pytest.raises(ValueError):
                verify_blood_locator(index, bad)
        strict = lookup_strict_blood(index, H, "serum")[0]
        for key in ({"sentence_sha256": "x"}, {"abstract_sha256": "y"}, {"index": 0},
                    {"role": "cancer_cue"}, {"doi": "changed"}):
            with pytest.raises(ValueError):
                verify_blood_locator(index, replace(strict, citation=replace(strict.citation, **key)))


@pytest.mark.parametrize("failure", [
    "UPDATE article SET license='restricted' WHERE pmid='108'",
    "UPDATE article SET digest='bad' WHERE pmid='108'",
    "UPDATE article SET abstract_text='bad' WHERE pmid='108'",
    "UPDATE article SET doi='' WHERE pmid='108'",
    "UPDATE clinical_context SET tumor='unknown' WHERE pmid='108'",
    "UPDATE evidence SET term='missing' WHERE pmid='108'",
    "UPDATE evidence SET ordinal=4 WHERE pmid='108'",
])
def test_check_even_beyond_display_limit(tmp_path, failure):
    with fixture(tmp_path / "test.db", failure) as index:
        with pytest.raises(ValueError):
            lookup_strict_blood(index, H, "serum", 1)


def test_closed_query_and_read_only(tmp_path):
    with fixture(tmp_path / "test.db") as index:
        for fn in (lookup_strict_blood, lookup_adjacent_blood):
            for args in [(H, "test"), ("free text", "serum"), (H, "serum", True),
                         (H, "serum", 0), (H, "serum", 11), (H, "plasma", 1.0)]:
                with pytest.raises(ValueError):
                    fn(index, *args)
            with pytest.raises(TypeError):
                fn(index, H, "serum", tumor="test")
        index._db.execute("PRAGMA query_only=OFF")
        with pytest.raises(ValueError):
            lookup_strict_blood(index, H, "serum")


def test_uncapped_input_and_same_medium_eligibility(tmp_path):
    with fixture(tmp_path / "test.db", fillers=12) as index:
        assert all(x.joint == "missing" for x in lookup_context(index, H, "serum", 10))
        assert [x.citation.pmid for x in lookup_strict_blood(index, H, "serum")] == ["104", "105", "107"]
        assert lookup_adjacent_blood(index, H, "serum", 1)[0].citation.pmid == "102"
