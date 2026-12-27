import unittest

import numpy as np
import torch

from masslinker_latent.fm.evaluation.untargeted import BIN_WIDTH, N_BINS, accumulate, features
from masslinker_latent.fm.members.profiles import scale_profiles


class TestUntargetedMS1(unittest.TestCase):
    def test_streaming_mass_bins_and_distinct_scan_counts(self):
        upper = np.nextafter(4096., 0.)

        def stream():
            yield 100., [], []
            yield 101., [upper, .5, .49999, 0., .5], [4., 3., 1., 2., 6.]
            yield 101., [0., 3.], [3., -4.]
            yield 103., [.5, 0., 7.], [3., 2., 0.]
            yield 104., [], []

        out = accumulate(stream())
        self.assertEqual(BIN_WIDTH, .5)
        self.assertEqual(out["scans"], 5)
        self.assertEqual(out["tic"], 24.)
        self.assertEqual(out["area"].shape, (8192,))
        self.assertEqual(out["area"].sum(), out["tic"])
        which = np.array([0, 1, 8191])
        np.testing.assert_array_equal(np.flatnonzero(out["area"]), which)
        np.testing.assert_array_equal(out["area"][which], [8., 12., 4.])
        np.testing.assert_array_equal(out["count"][which], [3, 2, 1])
        np.testing.assert_allclose(out["center"][which], [.375, .375, .25])
        self.assertFalse(out["center"][out["area"] == 0].any())

    def test_matches_explicit_weighted_sums_and_time_origin_invariance(self):
        rng = np.random.default_rng(826)
        scans = [(t, rng.uniform(0, 4096, 2048), rng.normal(size=2048)) for t in range(17)]
        expected = np.zeros((len(scans), N_BINS))
        for i, (_, mz, y) in enumerate(scans):
            np.add.at(expected[i], np.floor(mz / .5).astype(int), np.maximum(0., y))
        sums = expected.sum(axis=0)
        weighted = np.arange(17) @ expected
        centroid = weighted / np.where(sums > 0, sums, 1.) / 16
        pkt = accumulate((1.e10 + 3*t, mz, y) for t, mz, y in scans)
        np.testing.assert_allclose(pkt["area"], sums)
        np.testing.assert_array_equal(pkt["count"], (expected > 0.).sum(0))
        np.testing.assert_allclose(pkt["center"], centroid, rtol=1.e-12, atol=1.e-12)

    def test_blank_scans_and_invalid_inputs(self):
        blank = accumulate([(2., [4096., -1.], [0., -4.])])
        self.assertEqual(blank["scans"], 1)
        self.assertEqual(blank["tic"], 0.)
        for name in ("count", "area", "center"):
            self.assertFalse(blank[name].any())
        for bad in ([], [(1., [0.], [1.])], [(2., [], []), (1., [], [])],
                    [(0., [0.], [1.]), (0., [], [])], [(0., [0.], [])],
                    [(np.inf, [], [])], [(1., [np.nan], [0.])],
                    [(1., [0.], [np.nan])], [(-1., [], [])], [(0., [1.], [np.inf])],
                    [(1., [[3.]], [4.])], [(0., [1.], [1.e308]), (1., [1.], [1.e308])]):
            with self.subTest(scans=bad), self.assertRaises(ValueError):
                accumulate(bad)
        for mz in (-.01, 4096., 4096.5):
            with self.assertRaisesRegex(ValueError, "outside"):
                accumulate([(0., [], []), (1., [mz], [1.])])

    def test_first_two_columns_match_legacy_and_no_fit_across_rows(self):
        rng = np.random.default_rng(8)
        area = np.exp(rng.normal(size=(35, N_BINS)))
        area[rng.random(area.shape) < .8] = 0.
        area[:2] = 0.
        area[1, 5] = 1.
        center = rng.uniform(size=area.shape)
        keep = area > 0.
        raw = np.zeros((*area.shape, 5), np.float32)
        raw[..., 0] = np.log1p(area)
        raw[..., 1] = center
        reference = scale_profiles(torch.from_numpy(raw), torch.from_numpy(keep)).numpy()
        y = features(area, center)
        self.assertEqual(y.shape, (35, 8192, 4))
        self.assertEqual(y.dtype, np.float32)
        self.assertFalse(y[~keep].any())
        self.assertFalse(y[:2].any())
        np.testing.assert_allclose(y[..., :2], reference[..., :2], rtol=0., atol=1.e-7)
        for i in (0, 1, 7, 30, 33):
            single = features(area[i:i+1], center[i:i+1])
            np.testing.assert_array_equal(y[i], single[0])
        np.testing.assert_array_equal(features(area[::-1], center[::-1]), y[::-1])

    def test_local_radius_excludes_self_missing_and_other_edge(self):
        area = np.zeros((1, N_BINS))
        center = np.zeros_like(area)
        area[0, [0, 10, 11, 20, 21, -1]] = np.expm1([1., 2., 3., 4., 6., 8.])
        center[0, [0, 10, 11, 20, 21, -1]] = [.2, .3, .1, .9, .2, .7]
        out = features(area, center)
        expected = np.tanh([(1. - 2.) / 2., (.2 - .3) / .14])
        np.testing.assert_allclose(out[0, 0, 2:], expected, atol=2.e-7)
        expected = np.tanh([(2. - (1. + 3. + 4.) / 3.) / 2., (.3 - (.2 + .1 + .9) / 3.) / .14])
        np.testing.assert_allclose(out[0, 10, 2:], expected, atol=2.e-7)
        self.assertFalse(out[0, -1, 2:].any())

    def test_feature_input_contract(self):
        x = np.zeros((2, N_BINS))
        self.assertEqual(features(x[:0], x[:0]).shape, (0, N_BINS, 4))
        for a, t in ((x[0], x[0]), (x[:, :-1], x[:, :-1]), (x, x[:1]),
                     (x - 1., x), (x, x + 1.01), (x, x + np.nan),
                     (x, x - .1), (x + np.inf, x)):
            with self.assertRaises(ValueError):
                features(a, t)
