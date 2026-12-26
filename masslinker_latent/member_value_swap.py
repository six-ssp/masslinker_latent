"""Deterministic source-separated donors and masked value swaps for diagnostics.

This helper uses no clinical labels, changes no source arrays, and is not wired
into training. It defines eligible donor pairs, not independent participants.
"""
from collections import defaultdict
from collections.abc import Mapping
import numpy as np


def deterministic_donors(rows):
    """Return (donor_indices, eligible), aligned with the original row order.

    Within each (study_id, polarity) bucket, source groups retain their first
    appearance order. Each group uses the next group cyclically; its kth row
    takes the next group's kth row modulo that group's size. Thus repeated
    acquisitions from one source can never donate to the same source. A bucket
    with one source group retains self indices and is marked ineligible.

    Only study_id, polarity, and source_group are accessed. All three must be
    nonempty strings. Eligibility does not claim verified patient separation.
    """
    rows = list(rows)
    donors = np.arange(len(rows), dtype=np.int64)
    eligible = np.zeros(len(rows), dtype=np.bool_)
    buckets = defaultdict(dict)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError('Each row requires study_id, polarity, and source_group')
        values = []
        for key in ('study_id', 'polarity', 'source_group'):
            if key not in row or not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f'Nonempty source key required: {key}')
            values.append(row[key])
        study, polarity, group = values
        buckets[(study, polarity)].setdefault(group, []).append(index)
    for groups in buckets.values():
        members = list(groups.values())
        if len(members) < 2:
            continue
        for position, receivers in enumerate(members):
            alternatives = members[(position + 1) % len(members)]
            for within_group, receiver in enumerate(receivers):
                donors[receiver] = alternatives[within_group % len(alternatives)]
                eligible[receiver] = True
    return donors, eligible


def swap_visible_values(receiver, donor, visible, donor_valid, eligible):
    """Return (swapped_copy, changed_mask) for aligned B x members x 2 arrays.

    Both features are replaced together only where visible & donor_valid &
    eligible[:, None]. changed_mask marks a member only if at least one feature
    actually differs numerically; same-value assignments are not perturbations.
    Nonfinite values at unused/hidden positions are left untouched. The receiver
    and donor values at selected replacement positions must both be finite.

    Equal real-numeric dtypes are required to avoid silently rounding or changing
    untouched values during assignment. All masks must be explicitly Boolean.
    """
    receiver = np.asarray(receiver)
    donor = np.asarray(donor)
    visible = np.asarray(visible)
    donor_valid = np.asarray(donor_valid)
    eligible = np.asarray(eligible)
    if receiver.ndim != 3 or receiver.shape[-1] != 2 or donor.shape != receiver.shape:
        raise ValueError('Aligned B x members x 2 receiver and donor arrays required')
    if (receiver.dtype != donor.dtype or not np.issubdtype(receiver.dtype, np.number)
            or np.issubdtype(receiver.dtype, np.complexfloating)):
        raise ValueError('Receiver and donor require the same real-numeric dtype')
    shape = receiver.shape[:2]
    if (visible.shape != shape or donor_valid.shape != shape or eligible.shape != (shape[0],)
            or any(mask.dtype != np.bool_ for mask in (visible, donor_valid, eligible))):
        raise ValueError('Boolean visible/donor_valid B x members masks and eligible B mask required')
    selected = visible & donor_valid & eligible[:, None]
    current, replacement = receiver[selected], donor[selected]
    if not np.isfinite(current).all() or not np.isfinite(replacement).all():
        raise ValueError('Selected visible receiver and donor values must be finite')
    result = receiver.copy()
    result[selected] = replacement
    changed = np.zeros(shape, dtype=np.bool_)
    changed[selected] = np.any(current != replacement, axis=-1)
    return result, changed
