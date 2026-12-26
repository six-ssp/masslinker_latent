import importlib

import pytest
import torch

from conftest import synthetic_data
from masslinker_latent.language import (
    CLS, MASK, PAD, UNK, LanguageConfig, MaskedLanguageModel, PairedDataset,
    Vocabulary, language_loss, load_metadata, mask_text)
from masslinker_latent.language_train import train_language
from masslinker_latent.model import ModelConfig
from masslinker_latent.schema import write_csv
from masslinker_latent.train import export_latents, load_checkpoint, train


def setup_run(tmp_path, schema):
    root = tmp_path/'data'
    info = synthetic_data(root, schema)
    rows = [{"sample_id": r["sample_id"], "description": "human serum 谱图 " +
             ("validationonly" if r["split"] == "val" else "sample"),
             "label": r["label"]} for r in info["records"]]
    path = tmp_path/'metadata.csv'
    write_csv(path, rows)
    cfg = dict(model=dict(dim=16, heads=2, latent_tokens=2, pathway_layers=0,
                          latent_layers=0, dropout=.1),
               language=dict(max_length=12, layers=1, mask_ratio=.5, loss_weight=.5),
               text_fields=['description'], metadata_reviewed=True,
               epochs=2, batch_size=5, grad_accum=3, lr=.002, warmup_epochs=0,
               num_workers=0, device='cpu', precision='fp32', cpu_threads=2, seed=42)
    return root, info, path, rows, cfg


def test_pairing_train_vocab_and_source_isolation(tmp_path, schema):
    root, info, path, rows, cfg = setup_run(tmp_path, schema)
    texts, audit = load_metadata(path, info, ['description'])
    vocab = Vocabulary.fit(texts[r['sample_id']] for r in info['records'] if r['split'] == 'train')
    assert 'validationonly' not in vocab.ids
    assert 'human' in vocab.ids and '谱' in vocab.ids
    assert 'r20' not in texts  # test text is not consumed
    with pytest.raises(ValueError, match='label'):
        load_metadata(path, info, ['label'])
    write_csv(path, rows + [rows[0]])
    with pytest.raises(ValueError, match='duplicate'):
        load_metadata(path, info, ['description'])
    write_csv(path, rows[1:])
    with pytest.raises(ValueError, match='missing'):
        load_metadata(path, info, ['description'])
    write_csv(path, rows)
    info['records'][16]['subject_id'] = info['records'][0]['subject_id']
    with pytest.raises(ValueError, match='multiple splits'):
        load_metadata(path, info, ['description'])


def test_masking_empty_text_and_unknowns():
    ids = torch.tensor([[CLS, 4, 5, UNK, PAD], [CLS, PAD, PAD, PAD, PAD]])
    masked, targets = mask_text(ids, 1)
    assert masked.tolist() == [[CLS, MASK, MASK, UNK, PAD], [CLS, PAD, PAD, PAD, PAD]]
    assert targets.tolist() == [[-100, 4, 5, -100, -100], [-100]*5]
    logits = torch.randn(2, 5, 6, requires_grad=True)
    loss, _, n = language_loss(logits, targets)
    assert n == 2 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad[targets == -100].count_nonzero() == 0
    empty_loss, _, n = language_loss(logits, torch.full_like(ids, -100))
    assert n == 0 and empty_loss == 0


def test_hidden_signal_and_token_values_cannot_leak(schema):
    torch.manual_seed(1)
    cfg = ModelConfig(dim=16, heads=2, latent_tokens=2, pathway_layers=1, latent_layers=1, dropout=0)
    model = MaskedLanguageModel(schema, cfg, LanguageConfig(max_length=8), 10).eval()
    x = torch.randn(2, 8, 60)
    valid = torch.ones(2, 8, dtype=torch.bool)
    smask = torch.zeros_like(valid)
    smask[:, :3] = True
    ids = torch.tensor([[CLS, 4, 5, 6, PAD], [CLS, 6, 7, 4, PAD]])
    mi, labels = mask_text(ids, 1)
    changed_ids = ids.clone()
    changed_ids[labels != -100] = 8
    mi2, _ = mask_text(changed_ids, 1)
    torch.testing.assert_close(mi, mi2)
    y = x.clone()
    y[smask] = 999
    a = model(x, valid, torch.zeros(2, dtype=torch.long), mi, smask)
    b = model(y, valid, torch.zeros(2, dtype=torch.long), mi2, smask)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    assert a['conditioned_latents'].shape == (2, 2, 16)
    language_loss(a['text_logits'], labels)[0].backward()
    # MLM gradients reach both language embeddings and the original signal encoder.
    assert model.word.weight.grad.abs().sum() > 0
    assert model.backbone.input_net[0].weight.grad.abs().sum() > 0
    assert model.backbone.latent_query.grad.abs().sum() > 0
    direct = model.backbone(x, valid, torch.zeros(2, dtype=torch.long), smask)
    torch.testing.assert_close(direct['latents'], a['latents'])
    torch.testing.assert_close(direct['reconstruction'], a['reconstruction'])


def test_language_train_resume_probe_export_and_text_change(tmp_path, schema, monkeypatch):
    root, info, path, rows, cfg = setup_run(tmp_path, schema)
    cfg['epochs'] = 3
    train_language(root, path, cfg, tmp_path/'full')
    module = importlib.import_module('masslinker_latent.language_train')
    original = module.validate_language
    calls = 0
    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('interrupted')
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'validate_language', interrupt)
    with pytest.raises(RuntimeError, match='interrupted'):
        train_language(root, path, cfg, tmp_path/'resumed')
    monkeypatch.setattr(module, 'validate_language', original)
    train_language(root, path, cfg, tmp_path/'resumed', resume=tmp_path/'resumed/last.pt')
    a = load_checkpoint(tmp_path/'full/last.pt')
    b = load_checkpoint(tmp_path/'resumed/last.pt')
    assert 'validationonly' not in a['vocabulary']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    encoder = tmp_path/'full/best.encoder.pt'
    export_latents(root, encoder, tmp_path/'export', split='val', device='cpu')
    probe_cfg = {**cfg, 'epochs': 1}
    probe = train(root, probe_cfg, tmp_path/'probe', stage='probe', init=encoder)
    before, after = load_checkpoint(encoder), load_checkpoint(probe)
    for key in before['model']:
        torch.testing.assert_close(before['model'][key], after['model'][key], rtol=0, atol=0)
    # Signal-only checkpoints can initialize the joint branch without re-encoding.
    train_language(root, path, {**cfg, 'epochs': 1}, tmp_path/'initialized', init=encoder)
    with pytest.raises(FileExistsError):
        train_language(root, path, cfg, tmp_path/'full')
    rows[0]['description'] += ' changed'
    write_csv(path, rows)
    with pytest.raises(ValueError, match='paired text'):
        train_language(root, path, cfg, tmp_path/'resumed', resume=tmp_path/'resumed/last.pt')


def test_unreviewed_metadata_and_empty_validation_fail(tmp_path, schema):
    root, info, path, rows, cfg = setup_run(tmp_path, schema)
    with pytest.raises(ValueError, match='Review metadata'):
        train_language(root, path, {**cfg, 'metadata_reviewed': False}, tmp_path/'run')
    for row in rows[16:20]:
        row['description'] = 'unseentoken'
    write_csv(path, rows)
    with pytest.raises(ValueError, match='no known text targets'):
        train_language(root, path, cfg, tmp_path/'empty')


def test_masked_words_can_be_learned_from_signal_only(schema):
    # Identical text inputs and polarity: the only clue to the masked word is x.
    torch.manual_seed(19)
    mc = ModelConfig(dim=16, heads=2, latent_tokens=2, pathway_layers=0, latent_layers=0, dropout=0)
    model = MaskedLanguageModel(schema, mc, LanguageConfig(max_length=4, layers=1), 6)
    x = torch.ones(4, 8, 60)
    x[::2] *= -1
    valid = torch.ones(4, 8, dtype=torch.bool)
    pol = torch.zeros(4, dtype=torch.long)
    ids = torch.tensor([[CLS, MASK]]*4)
    targets = torch.tensor([[-100, 4], [-100, 5]]*2)
    smask = torch.zeros_like(valid)
    smask[:, :2] = True
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    losses = []
    for _ in range(45):
        out = model(x, valid, pol, ids, smask)
        loss, _, _ = language_loss(out['text_logits'], targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]*.2
    model.eval()
    normal = model(x, valid, pol, ids, smask)['text_logits'][:, 1].argmax(-1)
    swapped = model(x.flip(0), valid, pol, ids, smask)['text_logits'][:, 1].argmax(-1)
    assert normal.tolist() == [4, 5, 4, 5]
    assert swapped.tolist() == [5, 4, 5, 4]
