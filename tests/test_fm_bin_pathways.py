import unittest

import numpy as np

from masslinker_latent.fm.evaluation.bin_pathways import BinPathways, fixed_permutation
from masslinker_latent.fm.evaluation.untargeted import N_BINS


def dictionary():
    # Protonation maps the first two windows to bin 202. The third maps
    # to 203. The fourth would land in 221 if the proton were rounded to 1.
    return {
        "groups": [{"window": bounds} for bounds in
                   [[100., 100.1], [100.2, 100.3], [100.6, 100.7], [109.994, 109.998]]],
        "pathways": [f"p{i}" for i in range(256)],
        "pathway_groups": [[0, 1, 2, 0], [1], [0], [1]] + [[3] for _ in range(252)],
    }


def batch(n=1, dtype=np.float32):
    return np.zeros((n, N_BINS, 4), dtype=dtype), np.zeros((n, N_BINS), bool)


class TestBinPathways(unittest.TestCase):
    def test_decimal_string_windows_in_published_schema(self):
        data = dictionary()
        for group in data["groups"]:
            group["window"] = list(map(str, group["window"]))
        model = BinPathways.from_schema(data)
        np.testing.assert_array_equal(model.window_bins, [202, 202, 203, 222])
        for value in ("NaN", "inf", "text", ""):
            data["groups"][0]["window"][1] = value
            with self.assertRaises(ValueError):
                BinPathways.from_schema(data)
    def test_bin_deduplication_and_inverse_root_degree(self):
        model = BinPathways.from_schema(dictionary())
        np.testing.assert_array_equal(model.window_bins, [202, 202, 203, 222])
        self.assertEqual(model.membership[0].sum(), 2)
        np.testing.assert_array_equal(model.degree[[202, 203, 222]], [4, 1, 252])
        x, valid = batch()
        valid[0, [202, 203]] = True
        x[0, 202], x[0, 203] = [1, 4, -2, 3], [4, 1, 1, 6]
        y, support = model(x, valid)
        np.testing.assert_allclose(y[0, 0], [3, 2, 0, 5], atol=1.e-7)
        np.testing.assert_array_equal(y[0, 1], x[0, 202])
        self.assertTrue(support[0, :4].all())
        self.assertFalse(support[0, 4:].any())
        self.assertFalse(y[0, 4:].any())

    def test_observed_zero_missing_and_empty_batch(self):
        model = BinPathways.from_schema(dictionary())
        x, valid = batch(3, np.float64)
        valid[0, 202:204] = True
        valid[1, 203] = True
        x[:2, 203] = 6.
        x[~valid] = np.nan
        y, support = model(x, valid)
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(support.dtype, np.bool_)
        np.testing.assert_allclose(y[:2, 0, 0], [4., 6.])
        self.assertTrue(support[0, 1])
        self.assertFalse(y[0, 1].any())
        self.assertFalse(support[1, 1])
        self.assertFalse(y[~support].any())
        self.assertFalse(support[2].any())
        y, support = model(*batch(0))
        self.assertEqual(y.shape, (0, 256, 4))
        self.assertEqual(support.shape, (0, 256))

    def test_seeded_local_permutation_and_mapping_direction(self):
        order = fixed_permutation(14)
        np.testing.assert_array_equal(order, fixed_permutation(14))
        self.assertFalse(np.array_equal(order, fixed_permutation(15)))
        original = np.arange(N_BINS)
        np.testing.assert_array_equal(np.sort(order), original)
        np.testing.assert_array_equal(order // 20, original // 20)
        self.assertFalse((order == original).any())
        for start in range(0, N_BINS, 20):
            block = order[start:start + 20]
            shifts = (block - original[start:start + 20]) % len(block)
            self.assertTrue((shifts == shifts[0]).all())
        self.assertEqual(len(block), 12)
        model = BinPathways.from_schema(dictionary())
        x, valid = batch()
        valid[0, [202, 203]] = True
        x[0, 202] = 1
        x[0, 203] = 4
        shifted, obs = batch()
        shifted[:, order] = x
        obs[:, order] = valid
        for a, b in zip(model(x, valid), model(shifted, obs, order)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(model.degree[[202, 203]], [4, 1])

    def test_pathway_order_window_order_and_independent_rows(self):
        sch = dictionary()
        model = BinPathways.from_schema(sch)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(35, N_BINS, 4)).astype(np.float32)
        m = rng.random(x.shape[:2]) < .5
        y, support = model(x, m)
        perm = rng.permutation(256)
        sch["pathways"] = [sch["pathways"][j] for j in perm]
        sch["groups"].reverse()
        sch["pathway_groups"] = [[3 - w for w in reversed(sch["pathway_groups"][j])]
                                 for j in perm]
        other = BinPathways.from_schema(sch)
        self.assertEqual(other.pathways, tuple(sch["pathways"]))
        for a, b in zip((y, support), other(x, m)):
            np.testing.assert_array_equal(a[:, perm], b)
        for k in (0, 32, 34):
            for a, b in zip((y, support), model(x[k:k+1], m[k:k+1])):
                np.testing.assert_array_equal(a[k], b[0])

    def test_invalid_inputs(self):
        model = BinPathways.from_schema(dictionary())
        for bad in ([-2., -1.], [0., np.nan], [1., 1.], [4095., 4096.]):
            sch = dictionary()
            sch["groups"][0]["window"] = bad
            with self.assertRaises(ValueError):
                BinPathways.from_schema(sch)
        for bad in ([], [4], [-1], [True]):
            sch = dictionary()
            sch["pathway_groups"][0] = bad
            with self.assertRaises(ValueError):
                BinPathways.from_schema(sch)
        x, valid = batch()
        for bad in (np.zeros(N_BINS, int), np.arange(N_BINS - 1), np.arange(N_BINS) + 1,
                    np.arange(N_BINS) - 1, np.arange(N_BINS, dtype=float)):
            with self.assertRaises(ValueError):
                model(x, valid, bad)
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                fixed_permutation(seed)
        for a, b in ((x[:, :-1], valid), (x.astype(int), valid), (x, valid.astype(int)),
                     (x, valid[:, :-1])):
            with self.assertRaises(ValueError):
                model(a, b)
        valid[0, 202] = True
        x[0, 202, 0] = np.inf
        with self.assertRaises(ValueError):
            model(x, valid)


if __name__ == "__main__":
    unittest.main()
