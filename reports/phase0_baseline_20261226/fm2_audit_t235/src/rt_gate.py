"""Replay the source-frozen gate after reversing RT on the held Wenzhou spectra."""
import os
import sys

import numpy as np
import torch

from . import rt


def subset(directory, ids, field):
    digest = rt.read(directory/'manifest.json')['outputs']['clinical.npz']
    with np.load(rt.old.pin(directory/'clinical.npz', digest), allow_pickle=False) as f:
        pos = {h: i for i, h in enumerate(f['ids'])}
        return f[field][[pos[h] for h in ids]]


@torch.inference_mode()
def predict():
    sys.path.insert(0, str(rt.R/'path_ident_20261226'))
    import panel_i
    sys.path.insert(0, str(rt.R/'reference_pair_20261226'))
    import refnet
    from reports.path_fusion_20261226.reader import predict as reader
    roster, data, active = rt.load()
    q = roster.groups[1]
    ids = roster.ids[q]
    x, fit = data[q], active[q]
    full, valid = rt.reverse(x, 'all_C'), rt.reverse(x, 'valid_C')
    # All downstream WCB reads are subsets of these indices. The two
    # interventions coincide exactly before the gate even sees the spectrum.
    np.testing.assert_array_equal(full[fit], valid[fit])
    weak = (subset(rt.R/'curve_transfer_20261226/profile', ids, 'hits')[:, :, 0] > 0) & ~fit
    prior = subset(rt.R/'reference_pair_20261226/vectors', ids, 'student')
    # The E channel is the original scan-only block, with scan counts unchanged.
    scan = subset(rt.R/'path_ident_20261226/coded', ids, 'E')
    masks = []
    for k in range(5):
        train, held, n = roster.folds[k, 1, 2]
        np.testing.assert_array_equal(q, held)
        assert not np.intersect1d(q, train).size
        masks.append(active[train[:n]].any(0))
    name = 'bin_ablation_v1/gate/margins.npz'
    with np.load(rt.old.pin(rt.BASE/name, rt.old.HISTORICAL[name]), allow_pickle=False) as bank:
        base = np.stack([bank[f'{k}_{rt.SITE}_2'] for k in range(5)])
    predictions = {}
    audit = {}
    for mode, raw in [('original', x), ('valid_C', valid)]:
        packed = np.zeros((len(q), 1828, 5))
        desc = []
        for i in range(len(q)):
            w = np.flatnonzero(fit[i])
            v, loc, ok = panel_i.pathpool.measurements(w, raw[i, w])
            assert ok.all()
            packed[i, w] = v
            desc.append(np.stack([panel_i.summaries(w, v, loc, mask) for mask in masks]))
        emb = refnet.vectors(packed, fit, weak, prior, variants=('student',))['student']
        if mode == 'original':
            peak = float(abs(emb[:, :, :232]-prior[:, :, :232]).max())
            assert peak < 2.e-6, peak
            audit.update(member_replay_max=peak)
        emb[:, :, 240:248] = .04*scan
        desc = np.stack(desc)
        track = []
        for k in range(5):
            # Identical source mask and half-reference policy as the released reader.
            emb[:, :, 232:240] = .04*panel_i.route_panel(desc[:, k])[:, 3].numpy()
            values = [reader.predict(row, k, rt.SITE)['margin'] for row in emb]
            track.append(values)
            print(mode, k, 'scored', flush=True)
        result = np.stack(track)
        if mode == 'original':
            peak = float(abs(result-base).max())
            assert peak < 2.e-5 and np.array_equal(result >= 0, base >= 0), peak
            audit.update(max_replay_error=peak)
        predictions['gate_'+mode] = result
    predictions['gate_all_C'] = predictions['gate_valid_C']
    audit.update(active_identical=True)
    rt.seal('gate', predictions, audit)


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    os.umask(0o077)
    rt.OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    torch.set_num_threads(1)
    predict()
