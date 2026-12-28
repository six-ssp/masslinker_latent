"""Study-level overlap only. All examples are synthetic and in memory."""
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from reports.phase0_baseline_20261226.fm2_audit_t235.src import overlap as o


def test_accession_boundaries_and_related_groups():
    assert o._ids('prefix_mtbls1122_POS/file') == {'MTBLS1122'}
    assert o.TARGET not in o._ids('MTBLS11221-MTBLS11224-other')
    assert not o._ids('xMTBLS1122')
    counts = o._coverage(Counter(MTBLS1122=2, MTBLS1124=3, MTBLS11221=5))
    assert counts == dict(rows=10, studies=3, target=2, related=3)
    assert o.SKIP.search('outcomes_sealed')
    assert o.SKIP.search('external_blind')


def test_separate_study_id_from_summary_mentions():
    raw = BytesIO()
    with ZipFile(raw, 'w') as z:
        z.writestr('xl/sharedStrings.xml',
                   '<sst><si><t>MTBLS1122</t></si><si><t>MTBLS1124</t></si>'
                   '<si><t>tissues in MTBLS1122 and MTBLS1124</t></si></sst>')
        z.writestr('xl/worksheets/sheet1.xml', '<worksheet><sheetData>'
                   '<row r="2"><c r="A2" t="s"><v>0</v></c><c r="C2" t="s"><v>2</v></c></row>'
                   '<row r="3"><c r="A3" t="s"><v>1</v></c><c r="C3" t="s"><v>2</v></c></row>'
                   '</sheetData></worksheet>')
    assert o._catalog(raw) == dict(cells=['sheet1!A2'], cited_accessions=['MTBLS1122', 'MTBLS1124'],
                                    medium_terms=['tissues'])
