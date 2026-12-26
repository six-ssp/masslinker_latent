#!/usr/bin/env python3
"""Extract actual frozen-model activations and compare linear readouts on val only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masslinker_latent.data import EncodedDataset
from masslinker_latent.array_io import open_memmap_array
from masslinker_latent.model import ModelConfig, PathwayLatentModel
from masslinker_latent.probe_diagnostics import (aggregate, grouped_folds, paired_difference,
                                               select_linear, summarize_sources, validate_records, source_key)
from masslinker_latent.schema import fingerprint, save_json, write_csv
from masslinker_latent.train import device_and_amp, load_checkpoint, load_info

LAYERS = ('raw', 'projected', 'local_pathways', 'pathways', 'latent_flat', 'pooled')


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def layer_values(model, x, valid, polarity, layers=LAYERS):
    """Hooks inspect the same real forward pass; no duplicate encoder implementation."""
    if model.training:
        raise ValueError('Layer extraction requires eval mode')
    values, handles = {}, []
    def capture(name, flatten_local=False):
        def hook(module, args, output):
            if flatten_local:
                output = output.reshape(len(x), len(model.pathway_query), model.config.dim)
            values[name] = output
        return hook
    modules = {'projected': (model.input_net, False), 'local_pathways': (model.local, True),
               'pathways': (model.pathway_blocks[-1], False) if len(model.pathway_blocks)
               else (model.local, True)}
    try:
        for name in layers:
            if name in modules:
                module, local = modules[name]
                handles.append(module.register_forward_hook(capture(name, local)))
        out = model(x, valid, polarity, reconstruct=False)
        values.update(raw=x, latent_flat=out['latents'], pooled=out['pooled'])
        if 'projected' in values:
            # input_net output before identity/polarity; missing signals remain zero.
            values['projected'] = values['projected'].masked_fill(~valid[..., None], 0)
        return {k: values[k].flatten(1).float().cpu().numpy() for k in layers}
    finally:
        for h in handles:
            h.remove()


def run(data, checkpoint, output, config):
    with threadpool_limits(limits=config.get('cpu_threads', 4)):
        return _run(data, checkpoint, output, config)


def _run(data, checkpoint, output, config):
    cfg = dict(config)
    layers = cfg.get('layers', list(LAYERS))
    if len(set(layers)) != len(layers) or any(k not in LAYERS for k in layers) or not layers:
        raise ValueError('Unknown or duplicate layers')
    root, outdir = Path(data), Path(output)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError('Choose a new output directory; existing results are never overwritten')
    info, ckpt = load_info(root), load_checkpoint(checkpoint)
    if ckpt['schema_id'] != info['schema']['schema_id']:
        raise ValueError('Checkpoint schema mismatch')
    if ckpt.get('stage') != 'pretrain':
        raise ValueError('Use a frozen signal-only pretrain checkpoint (or best.encoder.pt)')
    if ckpt['dataset_id'] != info['dataset_id'] and not cfg.get('allow_transfer', False):
        raise ValueError('Cross-dataset extraction requires allow_transfer=true')
    validate_records(info['records'])
    studies = {r['study_id'] for r in info['records'] if r['split'] in ('train', 'val') and r.get('label')}
    if len(studies) != 1:
        raise ValueError('Run one reviewed disease cohort at a time')
    classes = {v: i for i, v in enumerate(sorted({r['label'] for r in info['records']
                                               if r['split'] == 'train' and r.get('label')}))}
    if len(classes) != 2:
        raise ValueError('Two reviewed training classes required')
    ds = {s: EncodedDataset(root, info, s, ckpt['normalizer'], classes, labeled_only=True)
          for s in ('train', 'val')}
    if any(r['label'] not in classes for r in ds['val'].records):
        raise ValueError('Validation class absent from training')
    folds = grouped_folds(ds['train'].records, classes, cfg.get('folds', 3), cfg.get('cv_seed', 42))
    torch.set_num_threads(cfg.get('cpu_threads', 4))
    device, amp, _, precision = device_and_amp(cfg)
    model = PathwayLatentModel(ckpt['schema'], ModelConfig(**ckpt['model_config'])).to(device).eval()
    model.load_state_dict(ckpt['model'])
    model.requires_grad_(False)
    outdir.mkdir(parents=True)
    metadata = {'config': cfg, 'dataset_id': info['dataset_id'], 'checkpoint_dataset_id': ckpt['dataset_id'],
                'checkpoint_sha256': file_sha(checkpoint), 'checkpoint_epoch': ckpt.get('epoch'),
                'schema_id': ckpt['schema_id'], 'classes': classes, 'precision': precision,
                'feature_normalization': 'checkpoint normalizer preserved; new probe scaling fit inside each train fold',
                'status': 'extracting', 'scope': 'exploratory val; frozen representation may have seen inner-fold inputs during pretraining and outer val for checkpoint selection'}
    save_json(outdir/'run.json', metadata)
    fold_rows = [{'sample_id': r['sample_id'], 'source': source_key(r),
                  'heldout_fold': next(j for j, (_, va) in enumerate(folds) if i in va)}
                 for i, r in enumerate(ds['train'].records)]
    write_csv(outdir/'folds.csv', fold_rows)
    caches, dimensions, total_bytes = {}, {}, 0
    for split, dataset in ds.items():
        maps, offset = {}, 0
        for b in DataLoader(dataset, batch_size=cfg.get('batch_size', 4), shuffle=False):
            with amp():
                features = layer_values(model, b['x'].to(device), b['valid'].to(device), b['polarity'].to(device), layers)
            if not maps:
                if not dimensions:
                    dimensions = {k: x.shape[1] for k, x in features.items()}
                    total_bytes = sum(len(d) for d in ds.values())*sum(dimensions.values())*4
                    if total_bytes > cfg.get('max_cache_gib', 16)*1024**3:
                        raise ValueError(f'Feature cache needs {total_bytes/1024**3:.2f} GiB, above max_cache_gib; change budget explicitly')
                    save_json(outdir/'feature_sizes.json', {'dimensions': dimensions, 'cache_bytes': total_bytes,
                              'note': 'CPU fitting needs additional RAM for scaled matrices and solver copies'})
                maps = {k: open_memmap_array(outdir/f'{split}_{k}.npy', mode='w+', dtype='float32',
                                                     shape=(len(dataset), x.shape[1])) for k, x in features.items()}
            n = len(b['x'])
            for k, x in features.items():
                if not np.isfinite(x).all():
                    raise ValueError(f'Non-finite features: {split}/{k}')
                maps[k][offset:offset+n] = x
            offset += n
        for m in maps.values():
            m.flush()
        caches[split] = maps
    results, sources = {}, {}
    for layer in layers:
        scaler, clf, selection = select_linear(caches['train'][layer], ds['train'].records, classes, folds,
                                               cfg.get('c_grid', [.01, .1, 1., 10.]), cfg.get('max_iter', 3000), cfg.get('tol', 1e-4))
        prob = clf.predict_proba(scaler.transform(caches['val'][layer]))
        src = aggregate(ds['val'].records, prob, classes)
        m = summarize_sources(src, len(classes), cfg.get('bootstrap', 2000), cfg.get('bootstrap_seed', 42))
        results[layer] = {'dimension': dimensions[layer], **selection, 'val': m}
        sources[layer] = src
        save_json(outdir/f'{layer}_sources.json', src)
        inv = {i: label for label, i in classes.items()}
        rows = [{'sample_id': r['sample_id'], 'true_label': r['label'],
                 **{f'probability_{inv[i]}': float(p[i]) for i in range(len(classes))}}
                for r, p in zip(ds['val'].records, prob)]
        write_csv(outdir/f'{layer}_predictions_val.csv', rows)
        np.savez(outdir/f'{layer}_linear_head.npz', mean=scaler.mean_, scale=scaler.scale_,
                 coef=clf.coef_, intercept=clf.intercept_, classes=np.array(sorted(classes, key=classes.get)))
        save_json(outdir/'results.partial.json', results)
        print(f'{layer}: dim={dimensions[layer]}, C={selection["selected_C"]}, val bal={m["balanced_accuracy"]:.3f}', flush=True)
    paired = {}
    pairs = list(zip(layers, layers[1:]))
    if 'raw' in layers:
        pairs += [('raw', k) for k in layers if k != 'raw']
    for a, b in dict.fromkeys(pairs):
        paired[f'{b}_minus_{a}'] = paired_difference(sources[a], sources[b], len(classes),
                                                      cfg.get('bootstrap', 2000), cfg.get('bootstrap_seed', 42))
    result = {'layers': results, 'paired': paired, 'dataset_id': info['dataset_id'],
              'val_source_sha': fingerprint(sorted(next(iter(sources.values())))),
              'interpretation': 'Differences measure linear readability under this protocol, not proof of irreversible information loss. CI excludes training/selection uncertainty.'}
    save_json(outdir/'results.json', result)
    metadata['status'] = 'completed'
    save_json(outdir/'run.json', metadata)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    run(args.data, args.checkpoint, args.output, json.loads(Path(args.config).read_text(encoding='utf-8-sig')))


if __name__ == '__main__':
    main()
