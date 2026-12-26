"""Fixed-budget pathway-context factorial pretraining with exact optimizer-boundary recovery."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import time

import numpy as np
import torch

from . import train as native
from .model import sample_mask
from .context_variants import ContextVariantConfig, ContextVariantEncoder
from .pathway_residual import residual_reconstruction_loss

atomic_checkpoint = native.atomic_checkpoint


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rng_state(shuffle, device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                shuffle=shuffle.get_state(), cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])


def restore_rng(state, shuffle, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    shuffle.set_state(state['shuffle'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda'])


@torch.no_grad()
def validate(model, x, polarity, device, amp, config):
    # Validation must not perturb the next training dropout/mask draw.
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        model.eval()
        generator = torch.Generator(device=device).manual_seed(config['seed'] + 1000)
        totals = np.zeros(8)
        for start in range(0, len(x), config['batch_size']):
            batch = x[start:start+config['batch_size']].to(device)
            pol = polarity[start:start+len(batch)].to(device)
            valid = torch.ones(batch.shape[:2], dtype=torch.bool, device=device)
            masked = sample_mask(valid, config['mask_ratio'], generator=generator)
            with amp():
                pred = model(batch, valid, pol, masked)['reconstruction']
                complete_output = model(batch, valid, pol)
                complete = complete_output['context_reconstruction']
                retained = complete_output['latents'].flatten(1)[:, :model.local_width].reshape_as(batch)
            hidden = masked[..., None] & model.component_active[None]
            visible = (~masked)[..., None] & model.component_active[None]
            active = model.component_active[None].expand_as(batch)
            delta = (pred.float() - batch.float()) / model.component_scale
            drift = (complete.float() - batch.float()) / model.component_scale
            local_delta = (retained.float() - batch.float()) / model.component_scale
            totals += [float(delta[hidden].square().sum()), int(hidden.sum()),
                       float(delta[visible].square().sum()), int(visible.sum()),
                       float(drift[active].square().sum()), float((batch.float()/model.component_scale)[hidden].square().sum()),
                       float(local_delta[active].square().sum()), int(active.sum())]
        result = dict(masked_mse=totals[0]/totals[1], visible_mse=totals[2]/totals[3],
                      full_input_context_reconstruction_mse=totals[4]/(totals[1]+totals[3]),
                      local_latent_drift_mse=totals[6]/totals[7], zero_masked_mse=totals[5]/totals[1], records=len(x))
        if not all(np.isfinite(v) for v in result.values()):
            raise ValueError('Nonfinite validation metrics')
        return result


@native.protected_training
def train(root, config, output, resume=None):
    root, output = Path(root), Path(output)
    cfg = dict(seed=42, epochs=8, batch_size=32, lr=3e-4, weight_decay=.01,
               mask_ratio=.3, visible_weight=1., grad_clip=1., device='cpu', precision='fp32',
               cpu_threads=1, checkpoint_every_updates=16, checkpoint_every_seconds=300.)
    unknown = set(config) - set(cfg)
    if unknown:
        raise ValueError(f'Unknown training options: {sorted(unknown)}')
    cfg.update(config)
    if min(cfg['epochs'], cfg['batch_size'], cfg['checkpoint_every_updates'], cfg['cpu_threads']) < 1 or not 0 < cfg['mask_ratio'] < 1:
        raise ValueError('Invalid training budget or mask ratio')
    if cfg['lr'] <= 0 or cfg['grad_clip'] <= 0 or cfg['visible_weight'] < 0 or cfg['precision'] not in ('fp32', 'bf16'):
        raise ValueError('Invalid optimizer/loss/precision configuration')
    if not resume and any(p.name != '.training.lock' for p in output.iterdir()):
        raise FileExistsError('Choose a fresh output or explicitly resume a checkpoint')
    preparation = json.loads((root/'results.json').read_text())
    if preparation['status'] != 'prepared_and_cpu_preflight_passed':
        raise ValueError('Completed CPU preflight required')
    required = ['train_components.npy', 'val_components.npy', 'component_normalization.npz', 'records.json', 'initial_encoder.pt']
    input_pins = {name: digest(root/name) for name in required}
    if any(input_pins[k] != preparation['output_sha256'][k] for k in required):
        raise ValueError('Prepared training inputs changed')
    source_pins = {str(p): digest(p) for p in [Path(__file__), Path(native.__file__), Path(__file__).with_name('context_variants.py'), Path(__file__).with_name('pathway_context.py'), Path(__file__).with_name('pathway_residual.py'), Path(__file__).with_name('model.py')]}
    initial = native.load_checkpoint(root/'initial_encoder.pt')
    if initial['format'] != 'context_variant_v1' or initial['classes'] != {}:
        raise ValueError('Expected a pure pathway-context initial encoder')
    if digest(initial['frontend']) != initial['frontend_sha256']:
        raise ValueError('Frozen frontend changed')
    torch.set_num_threads(cfg['cpu_threads'])
    native.seed_everything(cfg['seed'])
    device, amp, scaler, precision = native.device_and_amp(cfg)
    runtime = dict(device=str(device), precision=precision)
    with np.load(root/'component_normalization.npz', allow_pickle=False) as z:
        active, scale = z['active'].copy(), z['scale'].copy()
    model = ContextVariantEncoder(initial['schema'], ContextVariantConfig(**initial['model_config']), active, scale).to(device)
    model.load_state_dict(initial['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    rows = json.loads((root/'records.json').read_text())
    source = lambda r: (r['study_id'], r['subject_id'])
    if set(map(source, rows['train'])) & set(map(source, rows['val'])) or any(r.get('label') for part in rows.values() for r in part):
        raise ValueError('Unlabeled source-disjoint records required')
    x = {s: torch.from_numpy(np.load(root/f'{s}_components.npy', allow_pickle=False)) for s in ('train', 'val')}
    polarity = {s: torch.tensor([int(r['polarity'] == 'positive') for r in rows[s]]) for s in x}
    for s, values in x.items():
        if values.shape != (len(rows[s]), model.n_signals, model.config.components) or not torch.isfinite(values).all():
            raise ValueError('Invalid prepared local features')
    shuffle = torch.Generator().manual_seed(cfg['seed'])
    epoch, order, cursor, updates, samples, loss_sum, examples = 0, None, 0, 0, 0, 0., 0
    history = []
    if resume:
        saved = native.load_checkpoint(resume)
        if (saved['format'] != 'context_variant_training_v1' or saved['config'] != cfg or saved['runtime'] != runtime
                or saved['input_sha256'] != input_pins or saved['source_sha256'] != source_pins
                or saved['frontend_sha256'] != initial['frontend_sha256']):
            raise ValueError('Resume requires identical inputs, code, configuration and precision')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        epoch, order, cursor = saved['epoch'], saved['order'], saved['cursor']
        updates, samples = saved['global_updates'], saved['samples_seen']
        loss_sum, examples, history = saved['loss_sum'], saved['examples'], saved['history']
        restore_rng(saved['rng'], shuffle, device)
    def snapshot():
        return dict(format='context_variant_training_v1', stage='pretrain', classes={},
                    schema=initial['schema'], model_config=initial['model_config'],
                    frontend=initial['frontend'], frontend_sha256=initial['frontend_sha256'],
                    config=cfg, runtime=runtime, input_sha256=input_pins, source_sha256=source_pins,
                    model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    epoch=epoch, order=order, cursor=cursor, global_updates=updates, samples_seen=samples,
                    loss_sum=loss_sum, examples=examples, history=history, rng=rng_state(shuffle, device))
    def save_last():
        atomic_checkpoint(snapshot(), output/'last.pt', keep_previous=True)
    (output/'run.json').write_text(json.dumps(dict(config=cfg, runtime=runtime, input_sha256=input_pins,
        source_sha256=source_pins, automatic_restart=False, checkpoint='Atomic fsync + previous copy; optimizer-boundary cursor and all RNG states retained.',
        selection='Fixed last checkpoint; no clinical-label checkpoint selection'), indent=2)+'\n')
    def history_file():
        temp = output/'history.jsonl.tmp'
        temp.write_text(''.join(json.dumps(row)+'\n' for row in history))
        temp.replace(output/'history.jsonl')
    history_file()
    if not resume:
        save_last()
    last_save = time.monotonic()
    while epoch < cfg['epochs']:
        model.train()
        if order is None:
            order = torch.randperm(len(x['train']), generator=shuffle)
        while cursor < len(order):
            ids = order[cursor:cursor+cfg['batch_size']]
            batch = x['train'][ids].to(device)
            pol = polarity['train'][ids].to(device)
            valid = torch.ones(batch.shape[:2], dtype=torch.bool, device=device)
            masked = sample_mask(valid, cfg['mask_ratio'])
            optimizer.zero_grad(set_to_none=True)
            with amp():
                prediction = model(batch, valid, pol, masked)['reconstruction']
                metrics = residual_reconstruction_loss(prediction, batch, valid, masked, model.component_active, model.component_scale, cfg['visible_weight'])
            if not torch.isfinite(metrics['loss']):
                raise ValueError('Nonfinite training loss')
            scaler.scale(metrics['loss']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            updates += 1
            cursor += len(ids)
            samples += len(ids)
            loss_sum += float(metrics['loss'].detach()) * len(ids)
            examples += len(ids)
            if updates == 1 or updates % cfg['checkpoint_every_updates'] == 0 or cursor == len(order) or native._stop_signal or time.monotonic()-last_save >= cfg['checkpoint_every_seconds']:
                save_last()
                last_save = time.monotonic()
            if native._stop_signal:
                raise native.TrainingInterrupted('Stopped at a safe update without automatic restart')
        val = validate(model, x['val'], polarity['val'], device, amp, cfg)
        history.append(dict(epoch=epoch+1, train_loss=loss_sum/examples, val=val, global_updates=updates, samples_seen=samples))
        epoch += 1
        order, cursor, loss_sum, examples = None, 0, 0., 0
        save_last()
        history_file()
        print(json.dumps(history[-1]), flush=True)
        if native._stop_signal:
            raise native.TrainingInterrupted('Stopped after validation without automatic restart')
    (output/'completion.json').write_text(json.dumps(dict(status='completed', epochs=epoch, global_updates=updates, samples_seen=samples, checkpoint_sha256=digest(output/'last.pt')))+'\n')
    return snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    train(args.data, json.loads(Path(args.config).read_text()), args.output, args.resume)


if __name__ == '__main__':
    main()
