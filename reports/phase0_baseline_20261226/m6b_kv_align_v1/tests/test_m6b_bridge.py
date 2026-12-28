"""Test readout endpoints on unrelated synthetic arrays."""
import numpy as np
from sklearn.linear_model import Ridge
from reports.phase0_baseline_20261226.m6b_kv_align_v1.src.readout_gap import bridge


def test_weighted_and_standard_endpoints():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(14, 20))
    ref = raw - rng.normal(size=raw.shape)
    held = rng.normal(size=(7, 20))
    y = np.arange(14) % 2
    w = rng.uniform(.2, 1., 14)
    w /= w.sum()
    scores = bridge(raw, ref, held, y, w)
    def unit(x):
        return x/np.linalg.norm(x, axis=1, keepdims=True)
    x = unit(raw-w@raw)
    head = Ridge().fit(x, 2*y-1, sample_weight=w*len(w))
    np.testing.assert_allclose(head.predict(unit(held)), scores['m1'], atol=1e-10)
    z = lambda x: (x-ref.mean(0))/ref.std(0)
    np.testing.assert_allclose(Ridge().fit(z(ref), 2*y-1).predict(z(held)), scores['probe'])
    changed = bridge(raw, ref, held*100, y, w)
    np.testing.assert_allclose(changed['m1'], scores['m1'])
    assert not np.allclose(changed['probe'], scores['probe'])
