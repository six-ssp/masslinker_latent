"""Frozen forward comparison with learned versus exactly uniform gate logits."""
import torch


@torch.inference_mode()
def compare_uniform_gate(model, values, visible, polarity):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen evaluation model required')
    prediction, latent, diagnostics = model(values, visible, polarity)
    handle = model.gate.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
    try:
        uniform_prediction, uniform_latent, uniform_diagnostics = model(values, visible, polarity)
    finally:
        handle.remove()
    for tensor in [prediction, latent, diagnostics['routing'], uniform_prediction, uniform_latent]:
        if not torch.isfinite(tensor).all():
            raise FloatingPointError('Nonfinite routing diagnostic')
    uniform = uniform_diagnostics['routing']
    torch.testing.assert_close(uniform, torch.full_like(uniform, 1 / uniform.shape[-1]), rtol=0, atol=0)
    def observed_error(pred):
        error = (pred.float() - values).square().mean(-1).masked_fill(~visible, 0)
        return error.sum(1) / visible.sum(1)
    metrics = torch.stack([observed_error(prediction), observed_error(uniform_prediction),
        (latent.float() - uniform_latent.float()).square().flatten(1).mean(1),
        latent.float().square().flatten(1).mean(1)], dim=1)
    return diagnostics['routing'].cpu().numpy().copy(), metrics.cpu().numpy().copy()
