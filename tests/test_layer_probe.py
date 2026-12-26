import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import synthetic_data
from masslinker_latent.data import fit_normalizer
from masslinker_latent.model import ModelConfig, PathwayLatentModel
from masslinker_latent.probe_diagnostics import (aggregate, fit_linear, grouped_folds, paired_difference,
                                               paired_mse_summary, source_key, validate_records)


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_source_identity_and_grouped_folds():
    rows = [dict(sample_id=f'{study}{i}{pol}', study_id=study, subject_id=str(i),
                 polarity=pol, label=str(i % 2), split='train')
            for study in ('a', 'b') for i in range(6) for pol in ('positive', 'negative')]
    assert source_key(rows[0]) != source_key(rows[12])
    folds = grouped_folds(rows, {'0': 0, '1': 1}, n_splits=3)
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(rows)))
    for tr, va in folds:
        assert not ({source_key(rows[i]) for i in tr} & {source_key(rows[i]) for i in va})
    rows[1]['split'] = 'val'
    with pytest.raises(ValueError, match='crosses splits'):
        validate_records(rows)


def test_paired_ci_requires_same_sources_and_preserves_identical_results():
    a = {str(i): {'truth': i % 2, 'prediction': i % 2} for i in range(8)}
    same = paired_difference(a, a, 2, repeats=50)
    assert same['ci95'] == [0., 0.]
    b = {str(i): {'truth': i % 2, 'prediction': 1-i % 2} for i in range(8)}
    assert paired_difference(a, b, 2, repeats=50)['ci95'] == [-1., -1.]
    with pytest.raises(ValueError, match='same sources'):
        paired_difference(a, {k: v for k, v in b.items() if k != '0'}, 2)
    source_stats = {'["a", "s"]': np.array([[2., 2.], [4., 2.], [6., 2.]]),
                    '["b", "s"]': np.array([[2., 2.], [4., 2.], [6., 2.]])}
    result = paired_mse_summary(source_stats, repeats=50)
    assert result['n_sources'] == 2
    assert result['B_donor']['difference_ci95'] == [1., 1.]


def test_probe_scaling_and_source_aggregation():
    rows = [dict(sample_id=str(i), study_id='a', subject_id=str(i//2), split='train', label=str(i//4))
            for i in range(8)]
    x = np.arange(24, dtype=float).reshape(8, 3)
    scaler, clf = fit_linear(x, rows, {'0': 0, '1': 1}, .1)
    np.testing.assert_allclose(scaler.mean_, x.mean(0))
    mean_before = scaler.mean_.copy()
    scaler.transform(np.full((3, 3), 1e9))
    np.testing.assert_array_equal(scaler.mean_, mean_before)
    src = aggregate(rows, np.tile([.2, .8], (8, 1)), {'0': 0, '1': 1})
    assert len(src) == 4 and all(v['n_records'] == 2 for v in src.values())


def test_real_activation_hooks_and_readonly_encoder(schema):
    m = script('probe_layers')
    model = PathwayLatentModel(schema, ModelConfig(dim=16, heads=2, latent_tokens=2,
                                                 pathway_layers=1, latent_layers=1, dropout=.1)).eval()
    x = torch.randn(2, 8, 60)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[:, -1] = False
    pol = torch.zeros(2, dtype=torch.long)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    features = m.layer_values(model, x, valid, pol)
    direct = model(x, valid, pol, reconstruct=False)
    np.testing.assert_allclose(features['latent_flat'], direct['latents'].detach().flatten(1).numpy())
    np.testing.assert_allclose(features['pooled'], direct['pooled'].detach().numpy())
    assert features['projected'].shape == (2, 8*16)
    assert not features['projected'][:, -16:].any()
    assert not model.local._forward_hooks
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_layer_probe_complete_pipeline_never_reads_test_cache(tmp_path, schema):
    m = script('probe_layers')
    root = tmp_path/'data'
    info = synthetic_data(root, schema)
    mc = ModelConfig(dim=8, heads=2, latent_tokens=2, pathway_layers=0, latent_layers=0, dropout=0)
    model = PathwayLatentModel(schema, mc)
    ckpt = tmp_path/'model.pt'
    torch.save(dict(stage='pretrain', schema=schema, schema_id=schema['schema_id'],
                    dataset_id=info['dataset_id'], normalizer=fit_normalizer(root, info),
                    model_config=model.architecture(), model=model.state_dict()), ckpt)
    for r in info['records']:
        if r['split'] == 'test':
            (root/r['cache']).unlink()  # test contents must never be read
    config = dict(device='cpu', precision='fp32', folds=2, c_grid=[.01, .1], bootstrap=20,
                  batch_size=4, cpu_threads=2, max_iter=3000)
    result = m.run(root, ckpt, tmp_path/'out', config)
    assert set(result['layers']) == set(m.LAYERS)
    assert all(x['val']['n_sources'] == 4 for x in result['layers'].values())
    assert 'pooled_minus_latent_flat' in result['paired']
    assert (tmp_path/'out/folds.csv').exists()
    with pytest.raises(FileExistsError):
        m.run(root, ckpt, tmp_path/'out', config)


def test_context_replacement_uses_production_function():
    m = script('context_ablation')
    x, donor = np.ones((4, 3)), np.full((4, 3), 9.)
    result, mask = m.replace_visible(x, donor, np.array([1, 1, 1, 0], bool),
                                    np.array([1, 1, 0, 1], bool), np.array([0, 1, 0, 0], bool))
    assert mask.tolist() == [True, False, False, False]
    np.testing.assert_array_equal(result[1:], x[1:])
    np.testing.assert_array_equal(result[0], donor[0])


def test_context_cli_fixed_masks_and_paired_source_outputs(tmp_path, schema, monkeypatch):
    m = script('context_ablation')
    root = tmp_path/'data'
    info = synthetic_data(root, schema)
    model = PathwayLatentModel(schema, ModelConfig(dim=8, heads=2, latent_tokens=2,
                                                 pathway_layers=0, latent_layers=0, dropout=0))
    ckpt = tmp_path/'model.pt'
    torch.save(dict(schema=schema, schema_id=schema['schema_id'], dataset_id=info['dataset_id'],
                    normalizer=fit_normalizer(root, info), model_config=model.architecture(),
                    model=model.state_dict()), ckpt)
    monkeypatch.setattr(m, 'MASK_SEEDS', (0,))
    monkeypatch.setattr(m, 'DONOR_SEEDS', (0, 1))
    masks = []
    original = m.sample_mask
    def capture(*a, **kw):
        mask = original(*a, **kw)
        masks.append(mask.clone())
        return mask
    monkeypatch.setattr(m, 'sample_mask', capture)
    out = tmp_path/'context.json'
    monkeypatch.setattr(sys, 'argv', ['context', '--data', str(root), '--checkpoints', str(ckpt)+'=tiny',
                                    '--output', str(out), '--device', 'cpu', '--bootstrap', '20'])
    m.main()
    assert len(masks) == 8
    for a, b in zip(masks[:4], masks[4:]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    result = json.loads(out.read_text(encoding='utf-8'))
    assert result['version'] == 2 and len(result['donor_assignments']) == 8
    assert result['models']['tiny']['coverage'] == 1
    for s in result['models']['tiny']['paired_by_stratum'].values():
        assert s['n_sources'] == 4
        assert 'difference_ci95' in s['B_donor']
    with pytest.raises(FileExistsError):
        m.main()
