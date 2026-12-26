from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from masslinker_latent.data import collapse_groups, fit_normalizer, read_manifest, read_xlsx, split_manifest
from masslinker_latent.schema import build_schema, write_csv
from conftest import synthetic_data


def test_window_aliases_share_one_group_across_pathways(tmp_path):
    compounds = tmp_path / "compounds.csv"
    pathways = tmp_path / "pathways.csv"
    compounds.write_text(
        "id,mz_min,mz_max\nA,1.0,1.10\nB,1,1.1\nC,2,2.1\n", encoding="utf-8"
    )
    pathways.write_text(
        "kegg_id,compound_names\np1,A\np1,B\np2,C\np2,A\n", encoding="utf-8"
    )
    s = build_schema(pathways, compounds)
    assert [r["group"] for r in s["rows"]] == [0, 0, 1, 0]
    assert [g["rows"] for g in s["groups"]] == [[0, 1, 3], [2]]
    assert s["groups"][0]["compounds"] == ["A", "B"]
    assert s["pathway_groups"] == [[0], [0, 1]]


@pytest.mark.skipif(
    not all(Path("assets", name).is_file() for name in ("pathway_compound_detail.csv", "compounds.csv")),
    reason="Optional audit requires the local reference mapping",
)
def test_production_schema_matches_audited_counts():
    s=build_schema("assets/pathway_compound_detail.csv","assets/compounds.csv")
    assert (len(s["rows"]),len(s["groups"]),len(s["pathways"])) == (5194,1828,256)
    assert sorted(i for g in s["groups"] for i in g["rows"]) == list(range(5194))


def test_xlsx_headers_determine_order_and_channel_layout(tmp_path,schema):
    x=np.arange(9*60,dtype=np.float32).reshape(9,60)
    x[8]=x[0]
    wb=Workbook()
    wb.remove(wb.active)
    for pathway in reversed(schema['pathways']):
        sheet=wb.create_sheet(pathway)
        indices=[i for i,r in enumerate(schema['rows']) if r['pathway']==pathway][::-1]
        headers=[]
        columns=[]
        for i in indices:
            for c,suffix in enumerate(('weights','centers','sigmas')):
                headers.append(f"{pathway}_{schema['rows'][i]['compound']}_{suffix}")
                columns.append(x[i,c*20:(c+1)*20])
        sheet.append(headers)
        for row in np.asarray(columns).T:
            sheet.append(row.tolist())
    path=tmp_path/'x.xlsx'
    wb.save(path)
    got=read_xlsx(path,schema)
    np.testing.assert_array_equal(got,x)
    compact,valid=collapse_groups(got,schema)
    assert compact.shape==(8,60) and valid.all()
    got[8,0]+=100
    with pytest.raises(ValueError,match='aliases disagree'):
        collapse_groups(got,schema)


def test_normalizer_never_reads_validation_or_test(tmp_path,schema):
    info=synthetic_data(tmp_path,schema)
    before=fit_normalizer(tmp_path,info)
    for r in info['records']:
        if r['split']!='train':
            np.savez(tmp_path/r['cache'],x=np.full((8,60),1e20,np.float32),valid=np.ones(8,bool))
    after=fit_normalizer(tmp_path,info)
    np.testing.assert_array_equal(before['mean'],after['mean'])
    np.testing.assert_array_equal(before['std'],after['std'])


def test_group_split_and_leakage_rejection(tmp_path):
    rows=[]
    for i in range(20):
        for mode in ('positive','negative'):
            rows.append(dict(sample_id=f'{i}_{mode}',study_id='study',subject_id=str(i),polarity=mode,
                             encoded_path=f'{i}_{mode}.xlsx',label=str(i%2)))
    source,target=tmp_path/'source.csv',tmp_path/'split.csv'
    write_csv(source,rows)
    split_manifest(source,target)
    result=read_manifest(target)
    assert len(result)==40
    assert all(len({r['split'] for r in result if r['subject_id']==str(i)})==1 for i in range(20))
    result[1]['split']='test' if result[0]['split']!='test' else 'train'
    write_csv(target,result)
    with pytest.raises(ValueError,match='leakage'):
        read_manifest(target)

