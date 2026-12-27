import unittest

import numpy as np
import torch

from masslinker_latent.fm.evaluation.physical import PhysicalFeatures
from masslinker_latent.fm.members.profiles import scale_profiles


def dictionary(n):
    graph = np.zeros((256, n), dtype=bool)
    graph[np.arange(256), np.arange(256) % n] = True
    mz = 100 + np.arange(n)
    return graph, np.column_stack((mz - .01, mz + .01))


class TestPhysicalFeatures(unittest.TestCase):
    def test_visible_zero_and_no_eligible_reference(self):
        graph, bounds = dictionary(4)
        graph[0, 1] = True
        transform = PhysicalFeatures(graph, bounds)
        x = np.zeros((3, 4, 2))
        x[:, 1] = [2., .14]
        keep = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=bool)
        output = transform(x, keep)
        local = output["P_A_256"]
        np.testing.assert_array_equal(local[0, 0], [0., 0.])
        # Window 0 appears in 64 different pathways. Both measured zeros count.
        np.testing.assert_allclose(local[0, 4], -np.tanh(1.) / 8.)
        np.testing.assert_allclose(local[0, 1], np.tanh(1.) / np.sqrt(65))
        for key, values in output.items():
            self.assertTrue(np.isfinite(values).all())
            self.assertFalse(values[1:].any(), key)
        x[~keep] = np.nan
        for key, values in transform(x, keep).items():
            np.testing.assert_array_equal(values, output[key])

    def test_only_two_channels_and_exact_same_window_features(self):
        graph, bounds = dictionary(64)
        transform = PhysicalFeatures(graph, bounds)
        rng = np.random.default_rng(22)
        x = rng.random((7, 64, 5), dtype=np.float32)
        keep = rng.random((7, 64)) < .6
        expected = scale_profiles(torch.from_numpy(x), torch.from_numpy(keep)).numpy()[..., :2]
        batches = transform(x, keep)
        np.testing.assert_array_equal(batches["W_A"], expected)
        x[..., 2:] = np.nan
        for data in (x, x[..., :2]):
            for name, y in transform(data, keep).items():
                np.testing.assert_array_equal(y, batches[name])
                self.assertEqual(y.dtype, x.dtype)
        for i in range(len(x)):
            for name, y in transform(x[i:i+1], keep[i:i+1]).items():
                np.testing.assert_allclose(y[0], batches[name][i], atol=1.e-7, rtol=0.)

    def test_dictionary_only_inverse_root_and_axis_permutations(self):
        graph, bounds = dictionary(40)
        graph[::3, :5] = True
        rng = np.random.default_rng(55)
        rows, cols = rng.permutation(256), rng.permutation(40)
        transform = PhysicalFeatures(graph, bounds)
        permuted = PhysicalFeatures(graph[rows][:, cols], bounds[cols])
        mat = graph / np.sqrt(graph.sum(0)) / graph.sum(1, keepdims=True)
        basis = transform.inverse_root
        projection = basis @ mat @ mat.T @ basis
        self.assertEqual(transform.rank, 40)
        self.assertEqual(permuted.rank, transform.rank)
        np.testing.assert_allclose(basis, basis.T, atol=1.e-13)
        np.testing.assert_allclose(projection @ projection, projection, atol=1.e-11)
        np.testing.assert_allclose(projection @ mat, mat, atol=1.e-11)
        np.testing.assert_allclose(permuted.inverse_root, basis[rows][:, rows], atol=1.e-10)
        x = rng.random((4, 40, 2))
        keep = rng.random((4, 40)) < .85
        first = transform(x, keep)
        second = permuted(x[:, cols], keep[:, cols])
        for k in first:
            expected = first[k][:, cols if k == "W_A" else rows]
            np.testing.assert_allclose(second[k], expected, atol=1.e-10, rtol=0.)

    def test_tied_neighbors_and_cap_before_exclusion(self):
        # Windows 1..34 have identical centroids but distinct bounds, all
        # disjoint from window 0. A cap of 33 keeps 0 and 32 others.
        graph, bounds = dictionary(35)
        widths = np.arange(1, 35) * .001
        bounds[1:] = np.column_stack((101. - widths, 101. + widths))
        graph[0, 3:] = True
        x = np.zeros((1, 35, 2))
        x[0, 0, 0] = 1.
        x[0, 29:, 0] = 2.
        keep = np.ones((1, 35), bool)
        transform = PhysicalFeatures(graph, bounds)
        result = transform(x, keep)["P_A_256"]
        self.assertFalse(result[0, 0].any())
        self.assertLess(result[0, 35, 0], 0.)
        shuffled = PhysicalFeatures(graph[:, ::-1], bounds[::-1])
        other = shuffled(x[:, ::-1], keep[:, ::-1])["P_A_256"]
        np.testing.assert_array_equal(result, other)
        keep[0, -1] = False
        self.assertGreater(transform(x, keep)["P_A_256"][0, 0, 0], 0.)

    def test_overlap_components_and_radius(self):
        graph, _ = dictionary(4)
        bounds = [[100, 101], [100.5, 102], [101.5, 103], [103, 104]]
        transform = PhysicalFeatures(graph, bounds)
        x = np.zeros((2, 4, 2))
        x[:, 0] = [2., .5]
        x[:, 2] = [1., .5]
        x[:, 3] = [1., 1.]
        mask = np.array([[1, 0, 1, 0], [1, 0, 0, 1]], dtype=bool)
        self.assertFalse(transform(x, mask)["P_A_256"].any())

    def test_schema_and_input_validation(self):
        graph, bounds = dictionary(4)
        schema = dict(pathways=[f"hsa{i:05d}" for i in range(256)],
                      groups=[dict(window=row) for row in bounds],
                      pathway_groups=[np.flatnonzero(row).tolist() for row in graph])
        transform = PhysicalFeatures.from_schema(schema)
        x = np.zeros((2, 4, 2))
        keep = np.ones((2, 4), bool)
        self.assertEqual(transform(x[:0], keep[:0])["P_A_ortho"].shape, (0, 256, 2))
        with self.assertRaises(ValueError):
            transform(x, keep.astype(int))
        with self.assertRaises(ValueError):
            transform(x + np.inf, keep)
        with self.assertRaises(ValueError):
            transform(x + 2., keep)
        schema["pathway_groups"][0].append(0)
        with self.assertRaises(ValueError):
            PhysicalFeatures.from_schema(schema)
        with self.assertRaises(ValueError):
            PhysicalFeatures(graph, np.tile([1., 2.], (4, 1)))
