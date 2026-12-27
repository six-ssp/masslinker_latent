"""Only synthetic document rows. No local article database is needed."""
import pytest

from masslinker_latent.llm import spain_exclusions as policy
from masslinker_latent.llm.rag_guard import _Overlay, _FIELDS


EXTRA = dict(accessions=["ST000000"], dois=["10.9999/mock"], centers=["Testcity"], pmids=["9999"])
OLD = dict(pmids=["9988"], accessions=["MSV000000001"], previous=[], dois=[])


def test_append_only():
    updated = policy.extend(EXTRA)
    for name, terms in updated.items():
        assert set(terms) == set(EXTRA[name]) | set(policy.ADDITIONS[name])
    assert policy.extend(updated) == updated
    with pytest.raises(ValueError):
        policy.extend({"pmids": []})


@pytest.mark.parametrize("term", [
    "PMC 10629266", "MSV000092213", "PMID:37843028", "10.25345%2Fc5bn9xd04",
    "https://doi.org/10.1021/ACS.JPROTEOME.3C00356", "Hospital Juan Ramón Jiménez",
    "University of Huelva", "Universidad de Sevilla", "Seville", "Navarre",
    "Universidad de Navarra", "CIBERES", "Testcity", "ST000000", "MSV000000001",
])
def test_synthetic_rows(term):
    overlay = _Overlay(OLD, policy.extend(EXTRA))
    safe = dict.fromkeys(_FIELDS, "")
    safe.update(pmid="123", title="Synthetic test")
    assert not overlay.match(safe)
    denied, _ = overlay.compile([safe, dict(safe, pmid="456", authors=term)])
    assert "123" not in denied
    assert {"456", "9999", "9988", policy.PMID} <= denied


def test_mismatch_before_open(tmp_path):
    old, dest = tmp_path/"parent", tmp_path/"next"
    old.write_bytes(b"{}")
    with pytest.raises(ValueError, match="parent"):
        policy.seal(tmp_path, old, dest)
    assert not dest.exists()
