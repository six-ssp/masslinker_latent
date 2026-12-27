import unittest

import numpy as np

from masslinker_latent.fm.evaluation.support_weighting import SupportWeighting


def dictionary():
    # The first window occurs in three pathways. The other windows are unique.
    graph = np.eye(256, dtype=bool)
    graph[1:3, 0] = True
    return graph


def schema(graph):
    return {
        "groups": [{} for _ in range(graph.shape[1])],
        "pathways": [f"p{i}" for i in range(256)],
        "pathway_groups": [np.flatnonzero(row).tolist() for row in graph],
    }


class TestSupportWeighting(unittest.TestCase):
    def test_formula_and_support_including_legitimate_zero(self):
        graph = dictionary()
        model = SupportWeighting.from_schema(schema(graph))
        np.testing.assert_array_equal(model.kernel, SupportWeighting(graph).kernel)
        np.testing.assert_array_equal(np.diag(model.kernel), np.ones(256))
        np.testing.assert_allclose(model.kernel[:3, :3], [
            [1., .1, .1], [.1, 1., .01], [.1, .01, 1.],
        ])
        np.testing.assert_allclose(model.degree[:3], [1.2, 1.11, 1.11])
        x = np.zeros((1, 256, 9))
        x[0, 0, :8] = np.arange(8) - 4
        x[0, :3, 8] = [.5, .25, .75]
        z = model(x)
        factor = np.sqrt(.5 / (1 + .1 * .25 + .1 * .75))
        np.testing.assert_allclose(z["adaptive"][0, 0], x[0, 0, :8] * factor)
        np.testing.assert_allclose(z["degree"][0, 0], x[0, 0, :8] / np.sqrt(1.2))
        self.assertFalse(z["adaptive"][0, 1:].any())
        # Changing a supported neighbor's contrasts cannot change the first row.
        x[0, 1, 0] = -1.
        np.testing.assert_array_equal(model(x)["adaptive"][0, 0], z["adaptive"][0, 0])

    def test_permutation_equivariance_and_independent_spectra(self):
        rng = np.random.default_rng(912)
        g = dictionary() | (rng.random((256, 256)) < .04)
        model = SupportWeighting(g)
        rows, cols = rng.permutation(256), rng.permutation(256)
        other = SupportWeighting(g[rows][:, cols])
        np.testing.assert_allclose(model.kernel[np.ix_(rows, rows)], other.kernel)
        x = rng.normal(size=(4, 256, 9))
        x[..., 8] = rng.random((4, 256))
        old = x.copy()
        z, single, perm = model(x), model(x[2:3]), other(x[:, rows])
        np.testing.assert_array_equal(x, old)
        self.assertEqual(set(z), {"flat", "degree", "adaptive"})
        expected = x[..., 8] / (1 + x[..., 8] @ (model.kernel - np.eye(256)))
        np.testing.assert_allclose(model.scales(x[..., 8]), np.sqrt(expected))
        for key in z:
            np.testing.assert_array_equal(single[key], z[key][2:3])
            np.testing.assert_allclose(perm[key], z[key][:, rows], rtol=1e-13, atol=1e-14)

    def test_missing_full_duplicate_paths_and_precision(self):
        graph = np.eye(256, 255, dtype=bool)
        graph[-1, 0] = True
        model = SupportWeighting(graph)
        self.assertEqual(model.degree[0], 2.)
        self.assertEqual(model.kernel[-1, 0], 1.)
        for dtype in (np.float32, np.float64):
            x = np.ones((3, 256, 9), dtype=dtype)
            x[1] = 0
            x[2, -1] = 0
            z = model(x)
            np.testing.assert_array_equal(z["flat"], x[..., :8])
            np.testing.assert_allclose(z["adaptive"][0], z["degree"][0])
            self.assertAlmostEqual(float(z["adaptive"][0, 0, 0]), 2 ** -.5)
            self.assertEqual(z["adaptive"][2, 0, 0], 1.)
            for k, v in z.items():
                self.assertEqual(v.shape, (3, 256, 8))
                self.assertEqual(v.dtype, dtype)
                self.assertFalse(v[1].any())
                self.assertEqual(model(x[:0])[k].shape, (0, 256, 8))

    def test_invalid_inputs(self):
        graph = dictionary()
        for bad in (graph[:255], graph.astype(int), np.zeros_like(graph),
                    np.column_stack((graph, np.zeros(256, bool)))):
            with self.assertRaises(ValueError):
                SupportWeighting(bad)
        for bad in ([0, 0], [-1], [256], [True], []):
            data = schema(graph)
            data["pathway_groups"][0] = bad
            with self.assertRaises(ValueError):
                SupportWeighting.from_schema(data)
        model = SupportWeighting(graph)
        x = np.ones((1, 256, 9))
        for bad in (x[0], x[:, :1], x[..., :8], x.astype(int)):
            with self.assertRaises(ValueError):
                model(bad)
        for col, value in [(8, np.nan), (8, -1.), (8, 1.01), (8, 0.), (1, np.inf)]:
            bad = x.copy()
            bad[0, 0, col] = value
            with self.assertRaises(ValueError):
                model(bad)
        with self.assertRaises(ValueError):
            model.scales(x)


if __name__ == "__main__":
    unittest.main()
