import json

import pytest
import torch

from conftest import synthetic_data
from masslinker_latent.train import load_checkpoint, train

CFG = dict(model=dict(dim=32, heads=4, latent_tokens=4, pathway_layers=1, latent_layers=0, dropout=0),
           epochs=2, batch_size=4, grad_accum=1, lr=.003, warmup_epochs=0, num_workers=0,
           precision='fp32', device='cpu', cpu_threads=2, seed=4)


def _make(root_a, root_b, schema):
    synthetic_data(root_a, schema, n=24)
    # 数据集 B: 不同记录(不同 dataset_id), 同 schema
    synthetic_data(root_b, schema, n=20)


def test_transfer_probe_cross_dataset(tmp_path, schema):
    a, b = tmp_path/'A', tmp_path/'B'
    _make(a, b, schema)
    best_a = train(a, CFG, tmp_path/'preA')
    enc = load_checkpoint(best_a)

    probe = tmp_path/'probeB'
    best_b = train(b, {**CFG, 'epochs': 2}, probe, stage='probe', init_transfer=best_a)
    run = json.loads((probe/'run.json').read_text())
    assert run['transfer']['pretrain_dataset_id'] == enc['dataset_id']
    assert run['transfer']['downstream_dataset_id'] != enc['dataset_id']
    assert run['transfer']['normalizer_origin'] == 'pretrain'
    # 基模型冻结: 仅线性头可训练
    assert run['trainable_parameters'] < run['parameters']
    # 归一化器沿用预训练(不在下游重拟合)
    got = load_checkpoint(best_b)
    for i in ('mean', 'std'):
        torch.testing.assert_close(got['normalizer'][i], enc['normalizer'][i], rtol=0, atol=0)
    # 模型权重在探针训练中保持冻结
    for key in enc['model']:
        torch.testing.assert_close(enc['model'][key], got['model'][key], rtol=0, atol=0)


def test_plain_init_still_rejects_cross_dataset(tmp_path, schema):
    a, b = tmp_path/'A', tmp_path/'B'
    _make(a, b, schema)
    best_a = train(a, CFG, tmp_path/'preA')
    with pytest.raises(ValueError, match='dataset'):
        train(b, CFG, tmp_path/'probeB', stage='probe', init=best_a)


def test_transfer_rejects_schema_mismatch(tmp_path, schema):
    import copy
    from masslinker_latent.schema import fingerprint
    a = tmp_path/'A'
    synthetic_data(a, schema, n=20)
    best_a = train(a, CFG, tmp_path/'preA')
    # 不同 schema 的数据集 C(合法构建, 仅 schema 不同)
    other = copy.deepcopy(schema)
    other['groups'] = other['groups'][:4]
    other['rows'] = [r for r in other['rows'] if r['group'] < 4]
    other['pathway_groups'] = [[0], [1], [2], [3]]
    other['schema_id'] = fingerprint(other)
    c = tmp_path/'C'
    synthetic_data(c, other, n=12)
    with pytest.raises(ValueError, match='schema'):
        train(c, CFG, tmp_path/'probeC', stage='probe', init_transfer=best_a)


def test_max_updates_budget_and_equal_presentation(tmp_path, schema):
    a, b = tmp_path/'A', tmp_path/'B'
    _make(a, b, schema)
    budget = {**CFG, 'max_updates': 5, 'epoch_steps': 2}
    budget.pop('epochs')
    best_a = train(a, budget, tmp_path/'preA')
    ck = load_checkpoint(best_a)
    assert ck['global_updates'] == 5
    hist = [json.loads(l) for l in open(tmp_path/'preA/history.jsonl')]
    assert hist[-1]['budget_done'] is True
    assert hist[-1]['global_updates'] == 5
    # 不同数据规模, 相同预算 → 相同样本呈现次数(更新数×batch×accum)
    best_b = train(b, budget, tmp_path/'preB')
    ck_b = load_checkpoint(best_b)
    assert ck_b['global_updates'] == 5
    assert ck_b['samples_seen'] == ck['samples_seen']


def test_resume_past_budget_rejected(tmp_path, schema):
    a = tmp_path/'A'
    synthetic_data(a, schema, n=24)
    budget = {**CFG, 'max_updates': 4, 'epoch_steps': 2}
    budget.pop('epochs')
    out = tmp_path/'preA'
    train(a, budget, out)
    with pytest.raises(ValueError, match='budget'):
        train(a, budget, out, resume=out/'last.pt')
