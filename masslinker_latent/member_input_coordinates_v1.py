"""Input-coordinate ablation only; retain the original normalized targets.

Given training-normalized visible values (x-mean)/scale, add mean/scale
before learned pathway pooling to expose x/scale. Missing/hidden members
remain zero. No clinical labels, latent bypass, or model fitting here.
"""
import torch


def coordinate_offset(normalizer):
    mean = torch.as_tensor(normalizer['mean'], dtype=torch.float32)
    scale = torch.as_tensor(normalizer['scale'], dtype=torch.float32)
    if (mean.ndim != 3 or mean.shape[0] != 2 or mean.shape[-1] != 2
            or scale.shape != mean.shape or not torch.isfinite(mean).all()
            or not torch.isfinite(scale).all() or not (scale > 0).all()):
        raise ValueError('Finite two-polarity, two-feature training normalizer required')
    offset = mean / scale
    if not torch.isfinite(offset).all():
        raise ValueError('Nonfinite coordinate offset')
    return offset.clone()


def input_coordinates(values, visible, polarities, offset, *, mode):
    if mode not in ('centered', 'uncentered'):
        raise ValueError('Declared centered/uncentered input mode required')
    if (values.ndim != 3 or visible.shape != values.shape[:2] or visible.dtype != torch.bool
            or offset.shape != (2, *values.shape[1:])
            or polarities.shape != (len(values),) or polarities.dtype != torch.long
            or any(x.device != values.device for x in (visible, polarities, offset))):
        raise ValueError('Aligned values, visibility, polarity and fixed offset required')
    if ((polarities < 0) | (polarities > 1)).any():
        raise ValueError('Polarity indices must be zero or one')
    clean = values.masked_fill(~visible[..., None], 0)
    if not torch.isfinite(clean).all() or not torch.isfinite(offset).all():
        raise ValueError('Finite visible inputs and fixed offsets required')
    if mode == 'centered':
        return clean
    return (clean + offset[polarities]).masked_fill(~visible[..., None], 0)
