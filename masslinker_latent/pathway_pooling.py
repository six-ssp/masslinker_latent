"""Direct pathway aggregation before feature projection, with alias-safe masks.

These are averages of normalized RBF parameters, not fitted pathway curves.
Row-weighted pooling equals expanding all original mapping rows and grouping by
pathway. Unique-window pooling gives each measured window one vote per pathway.
"""
import torch

from .model import ModelConfig, PathwayLatentModel


def pathway_counts(schema, mode='mapping_rows'):
    if mode not in ('mapping_rows', 'unique_windows'):
        raise ValueError('Pooling mode must be mapping_rows or unique_windows')
    counts = torch.zeros(len(schema['pathways']), len(schema['groups']), dtype=torch.float32)
    by_pathway = {name: i for i, name in enumerate(schema['pathways'])}
    for row in schema['rows']:
        counts[by_pathway[row['pathway']], row['group']] += 1
    if mode == 'unique_windows':
        counts.clamp_(max=1)
    if not (counts.sum(1) > 0).all():
        raise ValueError('Empty pathway cannot be pooled')
    return counts


def pathway_statistics(x, valid, counts, masked=None):
    if (x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != torch.bool
            or counts.ndim != 2 or counts.shape[1] != x.shape[1]):
        raise ValueError('Invalid signal/pathway pooling shapes')
    if masked is None:
        masked = torch.zeros_like(valid)
    if masked.shape != valid.shape or masked.dtype != torch.bool:
        raise ValueError('Invalid pooling mask')
    visible = valid & ~masked
    # Remove hidden values before every operation. All pathway aliases share
    # this underlying window mask, including repeated candidate mappings.
    values = x.masked_fill(~visible[..., None], 0)
    numerator = torch.einsum('pg,bgf->bpf', counts.to(values), values)
    denominator = visible.to(values.dtype)@counts.to(values).T
    return numerator/denominator.clamp_min(1)[..., None], denominator > 0


class PathwayPooledModel(PathwayLatentModel):
    """[256,60] pooled features -> projection -> pathway blocks -> latent.

The decoder and its window-level targets are unchanged, enabling comparison
with the original window -> learned local attention -> pathway architecture.
The unused local block remains frozen for checkpoint transparency. The new
buffer makes the original generic model reject this alternative checkpoint
rather than silently load it with different forward semantics.
"""
    def __init__(self, schema, config=None, mode='mapping_rows'):
        super().__init__(schema, config)
        self.pooling_mode = mode
        self.register_buffer('pathway_pooling_counts', pathway_counts(schema, mode))
        self.local.requires_grad_(False)

    def encode_pathways(self, x, valid, polarity, masked=None):
        if x.shape[1:] != (self.n_signals, self.feature_dim):
            raise ValueError('Signal layout differs from pooled model schema')
        stats, observed = pathway_statistics(x, valid, self.pathway_pooling_counts, masked)
        path = self.input_net(stats)
        path = torch.where(observed[..., None], path, self.mask_token)
        path = path+self.pathway_query[None]+self.polarity(polarity)[:, None]
        for layer in self.pathway_blocks:
            path = layer(path, path)
        return path


def make_encoder(schema, config, variant):
    if variant == 'window_attention':
        return PathwayLatentModel(schema, config)
    modes = dict(pathway_mapping_rows='mapping_rows', pathway_unique_windows='unique_windows')
    if variant not in modes:
        raise ValueError('Unknown pathway comparison encoder variant')
    return PathwayPooledModel(schema, config, mode=modes[variant])


def load_encoder(checkpoint, device='cpu'):
    """Explicit loader for alternative checkpoints; no silent architecture guess."""
    from .train import load_checkpoint
    c = load_checkpoint(checkpoint)
    variant = c.get('encoder_variant', c.get('train_config', {}).get('encoder_variant'))
    model = make_encoder(c['schema'], ModelConfig(**c['model_config']), variant).to(device).eval()
    model.load_state_dict(c['model'])
    model.requires_grad_(False)
    return model, c
