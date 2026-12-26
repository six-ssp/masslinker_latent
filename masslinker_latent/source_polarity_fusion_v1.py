"""Label-independent within-source polarity fusion; preserve nested source partitions."""
from collections import OrderedDict
import numpy as np
from .probe_diagnostics import source_key, validate_records
from .nested_strong_baselines_v1 import validate_partition


def layout(rows):
    validate_records(rows)
    groups = OrderedDict()
    for i, row in enumerate(rows):
        if row.get('polarity') not in ('negative', 'positive'):
            raise ValueError('Explicit reviewed polarity required')
        groups.setdefault(source_key(row), []).append(i)
    modes = [p for p in ('negative', 'positive') if any(r['polarity'] == p for r in rows)]
    fused = []
    for key, ids in groups.items():
        first = rows[ids[0]]
        if len({rows[i]['label'] for i in ids}) != 1:
            raise ValueError('Conflicting labels within source')
        fused.append(dict(sample_id=key, study_id=first['study_id'], subject_id=first['subject_id'],
                          label=first['label'], split=first['split'], acquisition_indices=ids,
                          source_sha256s=sorted({rows[i]['source_sha256'] for i in ids if rows[i].get('source_sha256')}),
                          source_group_basis=first.get('source_group_basis', 'inherited_reviewed_source_key')))
    return modes, list(groups.values()), fused


def fuse(values, rows, modes, groups):
    values = np.asarray(values)
    if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError('Finite, aligned acquisition features required')
    width = values.shape[1]
    out = np.zeros((len(groups), width * len(modes) + len(modes)), np.float32)
    for j, ids in enumerate(groups):
        for k, mode in enumerate(modes):
            selected = [i for i in ids if rows[i]['polarity'] == mode]
            if selected:
                out[j, k*width:(k+1)*width] = values[selected].mean(axis=0, dtype=np.float64)
                out[j, width*len(modes)+k] = 1
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite fused features')
    return out


def fused_folds(rows, groups, folds):
    """Rebase inner indices to the *fused outer training order*, not global order."""
    mapping = {i: j for j, ids in enumerate(groups) for i in ids}
    if set(mapping) != set(range(len(rows))):
        raise ValueError('Groups must cover all acquisition rows')
    output = []
    for fold in folds:
        a, b = fold['train_indices'], fold['heldout_indices']
        validate_partition(rows, a, b)
        fa, fb = sorted({mapping[i] for i in a}), sorted({mapping[i] for i in b})
        if set(fa) & set(fb):
            raise ValueError('Source crosses outer folds')
        relative = {g: j for j, g in enumerate(fa)}
        inner = []
        for part in fold['inner_folds']:
            validate_partition([rows[i] for i in a], part['train_indices'], part['heldout_indices'])
            ia = sorted({relative[mapping[a[i]]] for i in part['train_indices']})
            ib = sorted({relative[mapping[a[i]]] for i in part['heldout_indices']})
            if set(ia) & set(ib) or set(ia) | set(ib) != set(range(len(fa))):
                raise ValueError('Invalid fused inner partition')
            inner.append(dict(train_indices=ia, heldout_indices=ib))
        output.append({**{k:v for k,v in fold.items() if k not in ('train_indices','heldout_indices','inner_folds')},
                       'train_indices': fa, 'heldout_indices': fb, 'inner_folds': inner})
    return output
