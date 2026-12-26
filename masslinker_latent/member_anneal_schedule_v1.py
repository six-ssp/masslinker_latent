"""Fixed-budget continuation with a predeclared, step-indexed learning rate."""
import math
from pathlib import Path


def continuation_lr(config, step):
    start, end = config['continuation_start'], config['updates']
    high, low = config['lr'], config['minimum_lr']
    if not (isinstance(start,int) and isinstance(end,int) and end-start >= 2):
        raise ValueError('Continuation needs at least two updates')
    if not (math.isfinite(high) and math.isfinite(low) and 0 < low <= high):
        raise ValueError('Finite positive ordered learning rates required')
    if not start < step <= end:
        raise ValueError('Learning rate step outside the continuation budget')
    if config['learning_rate_mode'] == 'constant':
        return high
    if config['learning_rate_mode'] != 'cosine':
        raise ValueError('Only predeclared constant/cosine schedules supported')
    fraction = (step-start-1)/(end-start-1)
    return low+(high-low)*(1+math.cos(math.pi*fraction))/2


def validate_parent(saved, config, input_pin, runtime, digest):
    parent = config['parent_checkpoint']
    if digest(parent['path']) != parent['sha256']:
        raise ValueError('Parent checkpoint changed')
    if saved['format'] != 'member_pathway_training_v1' or saved['inputs'] != input_pin:
        raise ValueError('Parent format or input identity differs')
    if saved['step'] != config['continuation_start'] or saved['step'] != saved['config']['updates']:
        raise ValueError('Parent must be the fixed completed checkpoint')
    for key,value in saved['config'].items():
        if key != 'updates' and config.get(key) != value:
            raise ValueError('Continuation changes original configuration: '+key)
    if saved['step'] >= config['updates']:
        raise ValueError('Positive continuation budget required')
    for key in ['torch','numpy','device']:
        if saved['runtime'][key] != runtime[key]:
            raise ValueError('Parent runtime library/device type changed: '+key)
    for path,expected in saved['sources'].items():
        if not Path(path).is_file() or digest(path) != expected:
            raise ValueError('Parent implementation pin changed: '+path)
    if any(group['lr'] != config['lr'] for group in saved['optimizer']['param_groups']):
        raise ValueError('Parent learning rate differs from continuation start')
    continuation_lr(config, saved['step']+1)
