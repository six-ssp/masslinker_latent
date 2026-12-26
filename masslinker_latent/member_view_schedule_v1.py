"""Explicit parent branch allowing only declared packing/validation changes."""
import math

from .member_anneal_schedule_v1 import validate_parent


def validate_view_parent(saved, config, input_pin, runtime, digest):
    allowed = ('accumulation', 'validate_every', 'validation_batch')
    changes = {key: {'from': saved['config'][key], 'to': config[key]}
               for key in allowed if saved['config'].get(key) != config.get(key)}
    if config.get('parent_configuration_changes') != changes:
        raise ValueError('Packing/validation changes must be declared exactly')
    if config.get('view_weight') not in (0., 1.):
        raise ValueError('Explicit control/candidate weight required')
    temperature = config.get('view_temperature', 0.)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive view temperature required')
    if any(type(config[key]) is not int or config[key] < 1 for key in allowed):
        raise ValueError('Positive packing/validation counts required')
    comparable = dict(config)
    for key in allowed:
        if key in saved['config']:
            comparable[key] = saved['config'][key]
    validate_parent(saved, comparable, input_pin, runtime, digest)
