import numpy as np
import torch
import pytest

from masslinker_latent.train import evaluate, export_latents, load_checkpoint, train
from conftest import synthetic_data


def test_pretrain_probe_evaluate_export_and_resume(tmp_path,schema):
    root=tmp_path/'data'
    synthetic_data(root,schema)
    cfg=dict(model=dict(dim=32,heads=4,latent_tokens=4,pathway_layers=1,latent_layers=0,dropout=0),
             epochs=2,batch_size=5,grad_accum=3,lr=.003,warmup_epochs=0,num_workers=0,
             precision='fp32',device='cpu',cpu_threads=2,seed=4)
    pretrain=tmp_path/'pretrain'
    best=train(root,cfg,pretrain)
    enc=load_checkpoint(best)
    assert enc['epoch']>=0
    probe=tmp_path/'probe'
    best_probe=train(root,{**cfg,'epochs':3,'lr':.02},probe,stage='probe',init=best)
    trained=load_checkpoint(best_probe)
    for key in enc['model']:
        torch.testing.assert_close(enc['model'][key],trained['model'][key],rtol=0,atol=0)
    result=evaluate(root,best_probe,tmp_path/'eval',device='cpu')
    assert result['metrics']['samples']==4
    assert 'training_majority_baseline' in result
    export_latents(root,best,tmp_path/'export',device='cpu')
    assert np.load(tmp_path/'export/latents.npy').shape==(4,4,32)
    # Resuming an already completed run is a no-op, not a new training schedule.
    before=load_checkpoint(pretrain/'last.pt')['model']
    train(root,cfg,pretrain,resume=pretrain/'last.pt')
    after=load_checkpoint(pretrain/'last.pt')['model']
    for key in before:
        torch.testing.assert_close(before[key],after[key],rtol=0,atol=0)


def test_resume_matches_uninterrupted_training(tmp_path,schema,monkeypatch):
    import importlib
    module=importlib.import_module('masslinker_latent.train')
    root=tmp_path/'data'
    synthetic_data(root,schema)
    cfg=dict(model=dict(dim=16,heads=2,latent_tokens=2,pathway_layers=0,latent_layers=0,dropout=.1),
             epochs=3,batch_size=4,grad_accum=2,lr=.002,warmup_epochs=0,num_workers=0,
             precision='fp32',device='cpu',cpu_threads=2,seed=17)
    train(root,cfg,tmp_path/'continuous')
    original=module.validate
    calls=0
    def interrupt(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:
            raise RuntimeError('simulated interruption')
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'validate',interrupt)
    with pytest.raises(RuntimeError,match='simulated interruption'):
        train(root,cfg,tmp_path/'interrupted')
    monkeypatch.setattr(module,'validate',original)
    train(root,cfg,tmp_path/'interrupted',resume=tmp_path/'interrupted/last.pt')
    a=load_checkpoint(tmp_path/'continuous/last.pt')['model']
    b=load_checkpoint(tmp_path/'interrupted/last.pt')['model']
    for key in a:
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_prepare_and_new_sample_inference(tmp_path,schema):
    from masslinker_latent.data import prepare
    from masslinker_latent.inference import LatentEncoder
    from masslinker_latent.schema import write_csv
    rows=[]
    for i in range(8):
        x=np.full((9,60),i+1,np.float32)
        source=tmp_path/f'{i}.npz'
        np.savez(source,x=x,schema_id=schema['schema_id'],layout=schema['feature_layout'])
        rows.append(dict(sample_id=f'r{i}',study_id='study',subject_id=f's{i}',polarity='positive',
                         encoded_path=str(source),label=str(i%2),split='train' if i<4 else 'val' if i<6 else 'test'))
    write_csv(tmp_path/'manifest.csv',rows)
    prepare(tmp_path/'manifest.csv',schema,tmp_path/'prepared')
    cfg=dict(model=dict(dim=16,heads=2,latent_tokens=2,pathway_layers=0,latent_layers=0,dropout=0),
             epochs=1,batch_size=2,lr=.001,num_workers=0,device='cpu',precision='fp32')
    checkpoint=train(tmp_path/'prepared',cfg,tmp_path/'run')
    encoder=LatentEncoder(checkpoint,device='cpu')
    result=encoder.encode_file(tmp_path/'7.npz','positive')
    assert result['latents'].shape==(2,16)
    assert np.isfinite(result['latents']).all()
