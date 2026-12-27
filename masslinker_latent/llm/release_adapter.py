"""Portable Q/V adapter. Only the 48 FP32 tensors are distributed locally.

The trusted caller pins the manifest and verifies the base model and protocol
before loading into a clean Qwen3 model. Never load an optimizer in deployment.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .lora_fit import ALPHA, LAST, RANK, _install


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def export_adapter(folder, params, *, base_hash, recipe_hash, protocol_hash):
    """Export parameters from an already verified end-of-training checkpoint."""
    p = Path(folder)
    p.mkdir(mode=0o700, parents=True, exist_ok=False)
    tensors = {key: v.detach().cpu().contiguous() for key, v in params.items()}
    if len(tensors) != LAST * 4 or any(
            t.dtype != torch.float32 or t.ndim != 2 or not torch.isfinite(t).all()
            for t in tensors.values()):
        raise ValueError("incomplete or nonfinite adapter")
    weights = p / "adapter.safetensors"
    save_file(tensors, str(weights))
    manifest = p / "manifest.json"
    metadata = dict(format="qwen3-last-qv-v1", rank=RANK, alpha=ALPHA, layers=LAST,
                    base_sha256=base_hash, protocol_sha256=protocol_hash,
                    recipe_sha256=recipe_hash, weights_sha256=digest(weights))
    manifest.write_text(json.dumps(metadata, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    for path in (weights, manifest):
        os.chmod(path, 0o400)
    os.chmod(p, 0o500)
    return digest(manifest)


@torch.no_grad()
def merge_adapter(model, folder, manifest_hash, *, base_hash, protocol_hash, recipe_hash):
    """Reject the wrong manifest or tensor bytes before installing anything."""
    p = Path(folder)
    manifest, weights = p / "manifest.json", p / "adapter.safetensors"
    if digest(manifest) != manifest_hash:
        raise ValueError("untrusted manifest")
    if json.loads(manifest.read_bytes()) != dict(
            format="qwen3-last-qv-v1", rank=RANK, alpha=ALPHA, layers=LAST,
            base_sha256=base_hash, protocol_sha256=protocol_hash,
            recipe_sha256=recipe_hash, weights_sha256=digest(weights)):
        raise ValueError("receipt mismatch")
    data = load_file(str(weights), device="cpu")
    expected = {}
    layers = model.model.layers
    for i in range(len(layers)-LAST, len(layers)):
        for name in ("q_proj", "v_proj"):
            proj = getattr(layers[i].self_attn, name)
            expected[f"{i}.{name}.a"] = (RANK, proj.in_features)
            expected[f"{i}.{name}.b"] = (proj.out_features, RANK)
    if set(data) != set(expected) or any(
            t.dtype != torch.float32 or tuple(t.shape) != expected[k] or not torch.isfinite(t).all()
            for k, t in data.items()):
        raise ValueError("invalid adapter tensors")
    adapters, params = _install(model, 0)
    for name, t in params.items():
        t.copy_(data[name])
    for attn, name, module in adapters:
        setattr(attn, name, module.merge())
    return model.requires_grad_(False).eval()
