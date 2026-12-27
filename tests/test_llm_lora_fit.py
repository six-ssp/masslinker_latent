"""Synthetic CPU checks for completion-only Q/V LoRA and atomic restart."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from masslinker_latent.llm import lora_fit as fit


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.layers = nn.ModuleList()
        for _ in range(13):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            for name in ("q_proj", "v_proj", "k_proj"):
                setattr(layer.self_attn, name, nn.Linear(8, 8, bias=False))
            self.layers.append(layer)

    def forward(self, input_ids, use_cache, return_dict):
        assert not use_cache and return_dict
        x = self.embed(input_ids)
        for layer in self.layers:
            a = layer.self_attn
            x = x + .1 * (a.q_proj(x) + a.v_proj(x) + a.k_proj(x))
        return SimpleNamespace(last_hidden_state=x)


def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        model = nn.Module()
        model.model = TinyDecoder()
        model.lm_head = nn.Linear(8, 32, bias=False)
        return model


def nop(*args, **kwargs):
    pass


ROWS = [([1, 2], [3, 4, 5]), ([6], [7, 5])]


def test_right_padding_and_shift():
    ids, rows, labels = fit._batch(ROWS, "cpu")
    assert ids.tolist() == [[1, 2, 3, 4, 5], [6, 7, 5, 0, 0]]
    assert rows.tolist() == [1, 2, 3, 5, 6]
    assert labels.tolist() == [3, 4, 5, 7, 5]


def test_only_last_qv_projections():
    model = tiny()
    adapters, params = fit._install(model, 3)
    assert len(adapters) == 24 and len(params) == 48
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params.values()}
    for layer in model.model.layers[:1]:
        assert isinstance(layer.self_attn.q_proj, nn.Linear)
    assert all(isinstance(layer.self_attn.k_proj, nn.Linear) for layer in model.model.layers)
    with pytest.raises(ValueError):
        fit._install(model, 4)


def test_merge():
    mod = fit._Residual(nn.Linear(8, 6, bias=False), torch.Generator().manual_seed(2))
    with torch.no_grad():
        mod.b.fill_(.01)
        x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        before = mod(x)
        torch.testing.assert_close(before, mod.merge()(x))


def test_chunked_grad_matches_full_logits(monkeypatch):
    monkeypatch.setattr(fit, "CHUNK", 2)
    m1 = tiny()
    _, p1 = fit._install(m1, 2)
    m2 = deepcopy(m1)
    loss = fit._backward(m1, ROWS, 5, "cpu")
    ids, rows, labels = fit._batch(ROWS, "cpu")
    logits = m2.lm_head(m2.model(ids, False, True).last_hidden_state)
    direct = F.cross_entropy(logits.flatten(0, 1)[rows], labels)
    direct.backward()
    torch.testing.assert_close(loss / 5., direct.detach())
    assert any(p.grad.abs().sum() > 0 for p in p1.values())
    for a, b in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


def test_restart_matches_fresh_and_folds_do_not_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "SAVE_EVERY", 1)
    examples = ROWS * 4 + [ROWS[0]]
    a, b = tmp_path / "first", tmp_path / "restart"
    a.mkdir()
    b.mkdir()
    calls = []
    expected = fit.fit(tiny(), examples, 1, a, lambda event, **x: calls.append((event, x)))
    assert calls[-1][1]["completion_tokens"] == 23
    assert not any(p.requires_grad for p in expected.parameters())
    assert not torch.equal(expected.model.layers[-1].self_attn.q_proj.weight,
                           tiny().model.layers[-1].self_attn.q_proj.weight)
    assert torch.equal(expected.model.layers[0].self_attn.q_proj.weight,
                       tiny().model.layers[0].self_attn.q_proj.weight)

    def interrupt(event, **info):
        if event == "lora_step" and info["step"] == 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        fit.fit(tiny(), examples, 1, b, interrupt)
    for attempt in range(2):
        actual = fit.fit(tiny(), examples, 1, b, nop)
        for k, v in expected.state_dict().items():
            assert torch.equal(v, actual.state_dict()[k])
    with pytest.raises(ValueError):
        fit.fit(tiny(), examples, 2, b, nop)
    with pytest.raises(ValueError):
        fit.fit(tiny(), ROWS, 1, b, nop)


@pytest.mark.parametrize("examples", [[], [([], [3])], [([3], [])], [([3], [32])], [([3], [-100])]])
def test_bad_examples(examples, tmp_path):
    with pytest.raises(ValueError):
        fit.fit(tiny(), examples, 1, tmp_path, nop)


def test_two_passes_replay_and_load_tensors_only(tmp_path):
    from masslinker_latent.llm.release_adapter import export_adapter, merge_adapter

    calls = []
    examples = ROWS * 4 + [ROWS[0]]

    def interrupt(event, **values):
        if event == "lora_step" and values["step"] == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        fit.fit(tiny(), examples, 1, tmp_path, interrupt, epochs=2)
    with pytest.raises(ValueError):
        fit.fit(tiny(), examples, 1, tmp_path, nop, epochs=1)
    model = fit.fit(tiny(), examples, 1, tmp_path, lambda e, **v: calls.append((e, v)), epochs=2)
    assert calls[0][1]["resume_step"] == 2
    assert calls[-1][1]["completion_tokens"] == 46
    assert calls[-1][1]["steps"] == 4
    state = torch.load(tmp_path/"lora_resume.pt", weights_only=True)
    args = dict(base_hash="base", recipe_hash="recipe", protocol_hash="grammar")
    loc = tmp_path / "synthetic"
    h = export_adapter(loc, state["params"], **args)
    loaded = merge_adapter(tiny(), loc, h, **args)
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    with pytest.raises(ValueError):
        merge_adapter(tiny(), loc, h, **dict(args, protocol_hash="wrong"))
    loc.chmod(0o700)
    artifact = loc / "adapter.safetensors"
    artifact.chmod(0o600)
    artifact.write_bytes(artifact.read_bytes()[:-1])
    with pytest.raises(ValueError):
        merge_adapter(tiny(), loc, h, **args)
