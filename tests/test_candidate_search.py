"""Only toy registries, file listings and synthetic MS1 scans."""
from base64 import b64encode
from io import BytesIO
import json
import os
import struct

import pytest

from masslinker_latent.fm.evaluation import candidate_search as search
from masslinker_latent.fm.evaluation import mzdata_prefix as mz


def sample():
    x = b64encode(struct.pack("<dd", 103.123456789, 221.25)).decode()
    y = b64encode(struct.pack("<ff", 38.5, 12001.25)).decode()

    def scan(rt):
        return f"""
          <spectrum><spectrumInstrument msLevel="1">
           <cvParam accession="PSI:1000036" value="Scan"/>
           <cvParam accession="PSI:1000037" value="Positive"/>
           <cvParam accession="PSI:1000038" value="{rt}"/>
          </spectrumInstrument>
          <mzArrayBinary><data precision="64" endian="little" length="2">{x}</data></mzArrayBinary>
          <intenArrayBinary><data precision="32" endian="little" length="2">{y}</data></intenArrayBinary>
          </spectrum>"""

    return ("""<mzData version="1.05"><description>
           <admin><sampleName>NEVER_COPY</sampleName><sourceFile>
             <fileType>Agilent</fileType></sourceFile></admin>
           <instrument><cvParam accession="PSI:1000008" value="Esi"/>
             <cvParam accession="PSI:1000010" value="QuadrupoleTimeOfFlight"/>
           </instrument><cvParam accession="PSI:1000035" value="PeakDetectedSpectrum"/>
          </description><spectrumList>""" + scan(.2) + scan(.3) + "<spectrum><data").encode()


def test_prefix_omits_metadata_and_partial_scan():
    block = sample()
    info = mz.check_prefix(block, reader=os.environ.get("MS1_PREFIX_READER"))
    assert info["positive_ms1"] == 2
    assert set(info) == {"positive_ms1", "sha256", "bytes", "cpp_checked"}
    assert b"NEVER_COPY" not in mz._fixture(mz._scans(block))
    assert [s.seconds for s in mz._scans(block)] == [12., 18.]


@pytest.mark.parametrize(("a", "b"), [
    (b"Positive", b"Negative"), (b'msLevel="1"', b'msLevel="2"'),
    (b"Scan", b"MRM"), (b"little", b"big"), (b'length="2"', b'length="3"'),
    (b"Esi", b"EI"), (b"Agilent", b"Other"), (b'precision="64"', b'precision="32"'),
    (b'value="0.3"', b'value="0.1"'), (b'value="0.3"', b'value="nan"'), (b"<mzData ", b"<!DOCTYPE a><mzData "),
    (b"<spectrum><data", b"</spectrumList></mzData>"),
])
def test_bad_files_fail_closed(a, b):
    assert a in sample()
    with pytest.raises(ValueError):
        mz.check_prefix(sample().replace(a, b, 1))


class Reply(BytesIO):
    status = 200
    headers = {}


def test_transfer_always_limited():
    stream = Reply(b"x"*(mz.CAP*3))
    assert len(mz.limited_header(stream, mz.CAP*3)) == stream.tell() == mz.CAP
    with pytest.raises(ValueError):
        mz.limited_header(stream, mz.CAP)
    assert stream.tell() == mz.CAP
    stream.status = 206
    with pytest.raises(ValueError):
        mz.limited_header(stream, mz.CAP*3)
    stream.headers = {"Content-Range": f"bytes 0-{mz.CAP-1}/{mz.CAP*3}"}
    assert len(mz.limited_header(stream, mz.CAP*3)) == mz.CAP
    stream.status = 429
    with pytest.raises(ValueError):
        mz.limited_header(stream, mz.CAP*3)


def test_registry_aliases_and_publication_overlap():
    old = {"ST900001": dict(projects=["PR999"], pmids=["1234567"],
                           dois=["10.9999/Ab"], sites=["Institución de Prueba"])}
    hits = search.intersections(old, "MTBLS99900", projects=["pr999"], pmids=["1234567"],
                                dois=["https://doi.org/10.9999/ab"], sites=["Institucion de prueba"])
    assert hits.pop("accession") == []
    assert all(v == ["ST900001"] for v in hits.values())
    with pytest.raises(ValueError):
        search.registry_keys(old)


def test_study_screen_deduplicates_before_exclusion():
    row = dict(study_id="ST900001", species="Human", study_title="Other", analysis_type="LC-MS")
    sources = [{"Study ID": "ST900001", "Sample source": "Blood"}]
    assert search.workbench_screen([row, row], sources, {"ST900001"}) == (1, [])
    assert search.workbench_screen([dict(row, species="Rat")], sources, {}) == (0, [])


def test_compound_ids_and_used_studies_are_not_leads(monkeypatch):
    entries = [{"id": n} for n in ("MTBLS998", "MTBLS999", "MTBLC777")]
    monkeypatch.setattr(search, "_metadata", lambda url: json.dumps(
        dict(hitCount=len(entries), entries=entries)).encode())
    assert search.lights_screen({"MTBLS999"}) == (2, ["MTBLS998"])


def test_directory_counts_not_subjects():
    study = {"title": "Human lung cancer plasma", "dataset": "MSV000999999", "task": "test"}
    assert search.massive_screen([study], {study["dataset"]})[1] == {}
    with pytest.raises(ValueError):
        search.massive_screen([study, study], {})
    items = [dict(name="a.mzML", collection="ccms_peak"),
             dict(name="b.mzData.xml", collection="raw")]
    start = "var dataset_files = "
    assert search.technical_directory(start+json.dumps(dict(row_data=items, total_rows=2))) == {
        "ccms_peak/.mzml": 1, "raw/mzdata_name": 1}
    with pytest.raises(ValueError):
        search.technical_directory(start+json.dumps(dict(row_data=items, total_rows=5)))


def test_prefix_selection_uses_technical_attributes_only():
    study = "MSV000999999"
    rows = [dict(collection="raw", file_descriptor=f"f.{study}/positive/{a}.xml")
            for a in ["a", "b", "c", "stdmix", "qc", "blank"]]
    first = search.positive_mzdata_entries(rows, study)
    assert all(item in rows[:3] for item in first)
    assert first == search.positive_mzdata_entries(rows[::-1], study)
    with pytest.raises(ValueError):
        search.positive_mzdata_entries(rows + rows[:1], study)


def test_rejected_prefix_request_never_connects(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network must not be used")

    monkeypatch.setattr(search, "urlopen", forbidden)
    ledger = {f"MSV{n:09d}": {} for n in range(159)}
    ledger.update({"ST001937": {}, "ST002498": {}})
    row = dict(file_descriptor="f.MSV000000001/raw/positive/a.xml", size=9999999, collection="raw")
    with pytest.raises(ValueError):
        search.massive_prefix(row, ledger)
    with pytest.raises(ValueError):
        search.sample_entries("MSV000000001", "b"*32, ledger)


def test_extensions_only(monkeypatch):
    def fetch(url):
        if "public-data-files" in url:
            return json.dumps({"files": ["a.d.zip", "a.d.zip", "info.txt", "b.mzML"]}).encode()
        return json.dumps(dict(compressed_file_content={"zip": [{"name": "a.raw"}]})).encode()

    monkeypatch.setattr(search, "_metadata", fetch)
    assert search.directory("ST900001") == {".raw": 1}
    assert search.directory("MTBLS900001") == {"d.zip": 1, "mzml": 1}


def test_literal_xml_and_codec_safety():
    bad = sample().replace(b"</data>", b"!</data>", 1)
    with pytest.raises(ValueError):
        mz.check_prefix(bad)
    with pytest.raises(ValueError):
        mz.check_prefix(sample() + b"x"*mz.CAP)


def test_no_organ_name_required_for_second_pass():
    registry = [
        dict(dataset="MSV000900001", title="Pan-cancer serum metabolomics", task="a"),
        dict(dataset="MSV000900002", title="Plasma screening of solid lesions by lipidomics", task="b"),
        dict(dataset="MSV000900003", title="Plasma profiling by lipidomics", task="c"),
    ]
    counts, extra = search.massive_recheck(registry, {"MSV000900003"})
    assert extra == ["MSV000900002"]
    assert counts["blood_cancer"] == 2
    assert counts["blood_cancer_extra"] == 1
    assert counts["blood_extra"] == 2


def test_missing_assay_and_mixed_species_are_reviewed_once():
    human = dict(study_id="ST900005", study_title="Other", species="Homo sapiens",
                 analysis_type="MS")
    mouse = dict(human, species="Mus musculus")
    for rows in ([human, mouse], [mouse, human]):
        counts, extra = search.workbench_recheck(rows, [], [], set())
        assert counts == {"remaining": 1, "broad": 1}
        assert extra == ["ST900005"]
        assert search.workbench_recheck(rows, [], [], {"ST900005"})[1] == []


def test_ebi_recheck_merges_repeated_accessions(monkeypatch):
    calls = []

    def page(url):
        calls.append(url)
        return json.dumps({"entries": [{"id": "MTBLS90001"}, {"id": "MTBLC888"}], "hitCount": 2})

    monkeypatch.setattr(search, "_metadata", page)
    assert search.lights_screen(set(), expanded=True) == (1, ["MTBLS90001"])
    assert len(set(calls)) == 14


def test_cached_probes_bound_to_all_three_distinct_directory_rows(monkeypatch):
    from hashlib import sha256
    study = "MSV000900010"
    ledger = {f"MSV{n:09d}": {} for n in range(159)}
    ledger.update({"ST001937": {}, "ST002498": {}})
    rows = [dict(collection="raw", file_descriptor=f"f.{study}/positive/{i}.xml",
                 size=4*mz.CAP) for i in range(3)]
    selected = search.positive_mzdata_entries(rows, study)
    blocks = [sample().replace(b"NEVER_COPY", str(i).encode()).ljust(mz.CAP, b" ") for i in range(3)]
    receipts = [dict(key=sha256(r["file_descriptor"].encode()).hexdigest(),
                     size=int(r["size"]), sha=sha256(b).hexdigest(), bytes=len(b))
                for r, b in zip(selected, blocks)]

    def fail_on_network(*args, **kwargs):
        raise AssertionError("offline only")

    monkeypatch.setattr(search, "urlopen", fail_on_network)
    reader = os.environ.get("MS1_PREFIX_READER")
    if reader:
        info = search.replay_mzdata_prefixes(rows, study, ledger, receipts, blocks, reader)
        assert info == dict(headers=3, bytes=3*mz.CAP, complete_positive_ms1=6, cpp_matches=3)
    for changed in (blocks[1:], blocks[::-1], blocks[:2] + [blocks[0]]):
        with pytest.raises(ValueError):
            search.replay_mzdata_prefixes(rows, study, ledger, receipts, changed, "unused")
    updated = [dict(row, size=row["size"]+1) for row in rows]
    with pytest.raises(ValueError):
        search.replay_mzdata_prefixes(updated, study, ledger, receipts, blocks, "unused")
