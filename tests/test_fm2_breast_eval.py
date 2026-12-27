"""Synthetic tests only. No masses, labels or predictions from the archives."""
from dataclasses import replace
import unittest

import numpy as np

from masslinker_latent.fm.evaluation import frozen_scores, source_cut
from masslinker_latent.fm.evaluation.fm2_breast_eval import (
    STUDIES, make_study, predict_fold, reference_panels, resample,
)
from masslinker_latent.fm.evaluation.spectrum_controls import encode


class TestBreast(unittest.TestCase):
    def test_panels(self):
        ids = np.array([f"s{k}" for k in range(15)])
        p = reference_panels(ids, 0)
        self.assertEqual(p.shape, (20, 15, 10))
        self.assertFalse((ids[p] == ids[None, :, None]).any())
        self.assertTrue((np.diff(np.sort(p, axis=2), axis=2) > 0).all())
        rev = ids[::-1]
        np.testing.assert_array_equal(rev[reference_panels(rev, 0)][:, ::-1], ids[p])
        for bad in (ids[:10], np.repeat(ids[0], 15)):
            with self.assertRaises(ValueError):
                reference_panels(bad, 0)

    def test_design(self):
        rng = np.random.default_rng(99)
        area = np.zeros((12, 8192))
        area[:, 40:67] = rng.integers(0, 5, size=(12, 27))
        keys = np.array([f"key{k}" for k in range(len(area))])
        g = make_study(STUDIES[0], keys, area)
        expected = encode(area, rng.random(area.shape))[:, ::2]
        np.testing.assert_array_equal(g.real, expected)
        for z in g.swaps:
            np.testing.assert_array_equal(z[:, ::2] != 0., g.real[:, ::2] != 0.)
        self.assertTrue(all(0 < n <= g.movable for n in g.changed))
        with self.assertRaises(ValueError):
            make_study(STUDIES[0], keys, np.zeros_like(area))

    def test_folds(self):
        rng = np.random.default_rng(123)
        groups = []
        for i, name in enumerate(STUDIES):
            x = np.zeros((12, 8192))
            x[:, :20] = rng.random((12, 20)) + i
            g = make_study(name, np.array([f"k{i}_{j}" for j in range(12)]), x)
            # Narrow the fixture to its active bins to speed up the cross-fit.
            groups.append(replace(g, real=g.real[:, :256], swaps=tuple(z[:, :256] for z in g.swaps)))
        sources, target = groups[:3], groups[3]
        labels = {s.name: np.arange(12) % 2 for s in sources}
        pred, cuts = predict_fold(sources, labels, target)
        self.assertEqual(len(pred), 49)
        self.assertEqual(len(cuts), 4)
        with self.assertRaises(ValueError):
            predict_fold(sources, {**labels, target.name: np.zeros(12)}, target)
        with self.assertRaises(ValueError):
            predict_fold(sources, labels, replace(target, ids=sources[0].ids))

        def independent(fit, query):
            x = np.vstack([g.real for g in fit])
            y = np.concatenate([labels[g.name] for g in fit])
            return frozen_scores(
                x[:, :, None], query.real[:, :, None], y,
                np.repeat([g.name for g in fit], 12), len(y),
                train_groups=np.concatenate([g.ids for g in fit]), query_groups=query.ids,
            )
        inner = [(independent([s for s in sources if s.name != hold.name], hold), labels[hold.name])
                 for hold in sources]
        np.testing.assert_allclose(pred["real_single"], independent(sources, target) - source_cut(inner),
                                   atol=1.e-10, rtol=0.)
        other, other_cuts = predict_fold(sources, labels, replace(target, real=target.real * 4.))
        self.assertEqual(cuts, other_cuts)
        np.testing.assert_array_equal(pred["test0_ref5"], other["test0_ref5"])
        # Changing a row outside the first query and its fixed panel cannot
        # change its fixed-budget prediction, even if used by other draws.
        used = set(reference_panels(target.ids, 3)[0, 0])
        untouched, = set(range(1, len(target.ids))) - used
        perturb = target.real.copy()
        perturb[untouched] += 100.
        third, _ = predict_fold(sources, labels, replace(target, real=perturb))
        for k in ("panel0_ref5", "panel0_ref10", "single"):
            self.assertEqual(pred["real_" + k][0], third["real_" + k][0])

    def test_days_ties_and_resampling(self):
        y = np.array([1, 1, 0, 0])
        margin = np.array([1., 0., 0., -1.])
        x = resample(y, {"a": margin, "b": margin}, 1, days=np.array([0, 1, 1, 0]), draws=15)
        np.testing.assert_array_equal(x["a"], x["b"])
        np.testing.assert_array_equal(x["a"][0], [.875, .75, .75, .75, .75, 1.])
        with self.assertRaises(ValueError):
            resample(y, {}, 1, days=np.arange(4), draws=4)

    def test_budget(self):
        y = np.array([1, 1, 0, 0])
        good = np.array([1., 1., -1., -1.])
        panels = np.column_stack([good]*10 + [-2*good]*10)
        z = resample(y, {"ref": panels, "combined": panels.mean(1)}, 0, draws=5)
        np.testing.assert_array_equal(z["ref"][0, :2], [.5, .5])
        np.testing.assert_array_equal(z["combined"][0, :2], [0., 0.])


if __name__ == "__main__":
    unittest.main()
