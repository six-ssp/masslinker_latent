"""Synthetic controls for the Spanish known-reference CPU experiment."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from masslinker_latent.fm.evaluation import source_cut
from masslinker_latent.fm.evaluation.readout_v2 import source_fit
from masslinker_latent.fm2 import eval_spain as sp


class SyntheticSpanishReference(unittest.TestCase):
    def test_roster_order_and_panel_isolation(self):
        names = ["synthetic-" + str(i) for i in range(18)]
        ix = sp.refs(names)
        self.assertEqual(ix.shape, (20, 18, 10))
        np.testing.assert_array_equal(sp.refs(names[::-1]), 17 - ix[:, ::-1])
        self.assertFalse((ix == np.arange(18)[None, :, None]).any())
        self.assertTrue((np.diff(np.sort(ix, axis=-1), axis=-1) > 0).all())
        with self.assertRaises(ValueError):
            sp.refs(names + [names[0]])

    def test_same_bin_rotations(self):
        x = np.zeros((13, 8192))
        x[:, :230] = np.random.default_rng(42).random((13, 230))
        x[:5, 67:71] = 0.
        x[3, 490] = 1.
        altered = sp.swap(x, 0)
        np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(altered, axis=0))
        np.testing.assert_array_equal(x > 0, altered > 0)
        self.assertTrue(np.all(x[:, :60] != altered[:, :60]))
        self.assertEqual(altered[3, 490], 1.)

    def test_fold_local_source_fit_matches_primal(self):
        rng = np.random.default_rng(4)
        sites = np.repeat(sp.SITES, 12)
        n = len(sites)
        y = np.tile([0, 1], n//2)
        roster = {"main": list(range(16)), "second": list(range(12))}
        blocks = tuple(rng.normal(size=(n+28, d)) for d in (125, 23))
        x = tuple(b[:n] for b in blocks)
        for perturb in (False, True):
            train = tuple(rng.normal(size=b.shape) for b in x) if perturb else x
            grams = tuple(sp.gram(new, b if perturb else b[n:])
                          for new, b in zip(train, blocks, strict=True))
            result, cal = sp.fit_readout(grams, y, sites, roster, training_swap=perturb)
            inner = []
            for held in sp.SITES[:3]:
                idx = sites != held
                head = source_fit(tuple(b[idx] for b in train), y[idx], sites[idx], 24, 1.)
                inner.append((head.predict(tuple(b[~idx] for b in x)), y[~idx]))
            cut = source_cut(inner)
            scale = np.concatenate([v for v, _ in inner]).std()
            self.assertEqual(cal["cut"], cut)
            self.assertAlmostEqual(cal["sd"], scale)
            head = source_fit(train, y, sites, 36, 1.)
            i = n
            for panel, names in roster.items():
                target = tuple(b[i:i+len(names)] for b in blocks)
                for budget, tag in sp.BUDGET.items():
                    expected = head.qc_scores(target, target, sp.refs(names)[:, :, :budget]).mean(0) \
                        if budget else head.predict(target)
                    np.testing.assert_allclose(result[panel][tag], (expected-cut)/scale, atol=1.e-11)
                i += len(names)

    def test_bad_role_and_degenerate(self):
        sites = np.repeat(sp.SITES, 12)
        y = np.tile([0, 1], 30)
        roles = dict(a=list(range(13)))
        kernel = (np.zeros((73, 73)),)
        with self.assertRaisesRegex(ValueError, "source role order"):
            sp.fit_readout(kernel, y, sites[::-1], roles)
        with self.assertRaisesRegex(ValueError, "collapsed"):
            sp.fit_readout(kernel, y, sites, roles)

    def test_stratified_pairs_and_repeated_perturbations(self):
        y = np.tile([0, 1], 14)
        clean = 2*y-1.
        table = {}
        for tag in sp.BUDGET.values():
            for name in ("fm", "fm_raw", "fm_gate", "a0"):
                table[name+"_"+tag] = clean
            for name in ("epoch0", "raw"):
                table[name+"_"+tag] = np.zeros_like(clean)
            for index, direction in enumerate((1, -1, -1)):
                table[f"train{index}_"+tag] = clean*direction
                table[f"pred{index}_"+tag] = -clean
        stats = sp.summarize(y, table)
        for row in stats.values():
            self.assertAlmostEqual(row["metrics"]["train"]["auc"], 1/3)
            self.assertEqual(row["pairs"]["fm-pred"]["ci"]["auc"], [1., 1.])
            self.assertEqual(row["pairs"]["fm-raw"]["ci"]["auc"], [.5, .5])
            self.assertEqual(row["pairs"]["fm_gate-a0"]["ci"]["auc"], [0., 0.])
            self.assertEqual(row["pairs"]["fm-epoch0"]["valid_draws"]["acc"], 5000)
        self.assertIn("95%", sp.fragment({"demo": stats}, 0.))

    def test_checkpoint_digest_before_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"run").mkdir()
            (d/"run"/"frozen.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                sp.verify_exports(d/"spain", "0"*64)
