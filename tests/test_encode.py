import base64
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from masslinker_latent.encode import encode_manifest, encoder_intensity_args, filter_ms1
from masslinker_latent.schema import write_csv


def test_threshold_capability_and_validation(monkeypatch):
    from types import SimpleNamespace
    assert encoder_intensity_args('old_encoder', 1000.) == []
    for invalid in [-1., float('inf'), float('nan')]:
        with pytest.raises(ValueError, match='finite and nonnegative'):
            encoder_intensity_args('old_encoder', invalid)
    monkeypatch.setattr('masslinker_latent.encode.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=b'Usage: --method'))
    with pytest.raises(ValueError, match='rebuild'):
        encoder_intensity_args('old_encoder', 100.)
    monkeypatch.setattr('masslinker_latent.encode.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=b'Usage: --intensity-min'))
    assert encoder_intensity_args('new_encoder', 100.) == ['--intensity-min', '100.0']


def write_mzml(path, scans):
    root=ET.Element('mzML')
    spectra=ET.SubElement(ET.SubElement(root,'run'),'spectrumList')
    for i,(level,positive,rt,mz,intensity) in enumerate(scans):
        s=ET.SubElement(spectra,'spectrum',id=str(i))
        ET.SubElement(s,'cvParam',accession='MS:1000511',value=str(level))
        ET.SubElement(s,'cvParam',accession='MS:1000130' if positive else 'MS:1000129',value='')
        scan=ET.SubElement(ET.SubElement(s,'scanList'),'scan')
        ET.SubElement(scan,'cvParam',accession='MS:1000016',value=str(rt),unitAccession='UO:0000010')
        arrays=ET.SubElement(s,'binaryDataArrayList')
        for accession,values in [('MS:1000514',mz),('MS:1000515',intensity)]:
            a=ET.SubElement(arrays,'binaryDataArray')
            ET.SubElement(a,'cvParam',accession=accession)
            ET.SubElement(a,'cvParam',accession='MS:1000523')
            ET.SubElement(a,'cvParam',accession='MS:1000576')
            ET.SubElement(a,'binary').text=base64.b64encode(np.asarray(values,dtype='<f8').tobytes()).decode()
    ET.ElementTree(root).write(path,encoding='utf-8')


def test_filter_removes_ms2_and_other_polarity(tmp_path):
    source,target=tmp_path/'raw.mzML',tmp_path/'filtered.mzml'
    scans=[(1,True,1,[100],[5000]),(2,True,2,[100],[999999]),
           (1,False,3,[100],[888888]),(1,True,4,[100],[6000])]
    write_mzml(source,scans)
    report=filter_ms1(source,target,'positive')
    assert report==dict(scans=4,kept=2,other_level=1,other_polarity=1)
    tree=ET.parse(target)
    assert len([e for e in tree.iter() if e.tag.endswith('spectrum')])==2


def test_built_encoder_end_to_end_and_verified_resume(tmp_path,schema):
    configured = os.environ.get('MASSLINKER_ENCODER')
    exe = Path(configured or 'encoder/build/msi_linker').resolve()
    if not exe.exists():
        if configured:
            pytest.fail(f'MASSLINKER_ENCODER does not exist: {exe}')
        pytest.skip('Build encoder/build/msi_linker on Linux or set MASSLINKER_ENCODER')
    data=tmp_path/'encoder_data'
    data.mkdir()
    write_csv(data/'compounds.csv',[dict(id=f'C{i:05}',mz_min=i,mz_max=i+.1) for i in range(8)])
    write_csv(data/'pathways.csv',[dict(pathway_id=p,compound_ids=';'.join(r['compound'] for r in schema['rows'] if r['pathway']==p)) for p in schema['pathways']])
    (data/'pathway_ids.txt').write_text('\n'.join(schema['pathways']))
    source=tmp_path/'raw.mzML'
    scans=[(1,True,float(t),(np.arange(8)+1.057825).tolist(),(np.ones(8)*(2000+3000*np.exp(-((t-15)/7)**2))).tolist()) for t in range(32)]
    write_mzml(source,scans)
    manifest=tmp_path/'raw.csv'
    write_csv(manifest,[dict(sample_id='r1',study_id='study',subject_id='s1',polarity='positive',raw_path=str(source),label='case')])
    result=encode_manifest(manifest,exe,data,schema,tmp_path/'out',timeout=60)
    assert result['records']==1
    result=encode_manifest(manifest,exe,data,schema,tmp_path/'out',timeout=60)
    report=json.loads((tmp_path/'out/encode_report.json').read_text())
    assert report['status']=={'r1':'skipped_verified'}
