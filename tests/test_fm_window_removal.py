import unittest

import numpy as np

from masslinker_latent.fm.alignment.windows import pathway_view, profiles


class PhysicalWindowTest(unittest.TestCase):
    def setUp(self):
        self.w = np.arange(5)
        self.rbf = np.zeros((5, 60))
        self.rbf[:, 0] = [1, 5, 3, 4, 9]
        self.rbf[:, 20] = 800
        self.rbf[:, 40] = 42
        self.mz = np.array([200., 201., 202., 204., 206.])
        self.clusters = self.w.copy()
        self.graph = np.zeros((5, 256), bool)
        self.graph[[0, 1], 0] = True
        self.graph[[0, 2], 1] = True
        self.graph[3, 2:] = True
        self.graph[:, 3] = self.graph[:, 0]
        self.hidden = np.zeros(256, bool)
        self.hidden[[0, 3]] = True

    def view(self, hidden, w=None):
        w = self.w if w is None else w
        return pathway_view(w, self.rbf[w], self.graph, self.mz, self.clusters, hidden)

    def test_no_indirect_evidence_from_removed_members(self):
        x, c = self.view(self.hidden)
        self.assertFalse(x[self.hidden].any())
        self.assertFalse(c[self.hidden].any())
        self.assertEqual(c[1], .5)
        self.assertGreater(x[1, 8], 0.)
        self.assertGreater(x[2, 8], 0.)
        reference = self.view(np.zeros(256, bool), self.w[2:])
        # Mutate a shared member and a possible reference independently.
        for i in (0, 1):
            self.rbf[i, 0] = 1e7
            other = self.view(self.hidden)
            for pred, ref in zip(other, reference):
                np.testing.assert_array_equal(pred, ref)
        # Zeroing the target after aggregating leaves a different view.
        unmasked, _ = self.view(np.zeros(256, bool))
        self.assertFalse(np.allclose(unmasked[1], x[1]))
        self.assertFalse(np.allclose(unmasked[2], x[2]))

    def test_no_valid_references_does_not_fake_a_measurement(self):
        self.clusters[:] = 0
        x, c = self.view(self.hidden)
        self.assertTrue(c.any())
        self.assertFalse(x.any())
        for which in (self.w[:0], self.w[:2]):
            x, c = self.view(self.hidden, which)
            self.assertFalse(x.any())
            self.assertFalse(c.any())

    def test_coverage_ignores_zero_positive_area(self):
        self.rbf[2, 0] = -1
        values, ok = profiles(self.rbf)
        self.assertFalse(ok[2])
        self.assertFalse(values[2].any())
        x, c = self.view(self.hidden)
        self.assertFalse(x[1].any())
        self.assertEqual(c[1], 0.)

    def test_bad_geometry_and_invalid_weights(self):
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.view(self.hidden, np.array([2, 2]))
        with self.assertRaisesRegex(ValueError, "mask"):
            self.view(self.hidden.astype(float))
        self.rbf[2, 40] = 0.
        with self.assertRaisesRegex(ValueError, "width"):
            self.view(self.hidden)
        self.rbf[2, 0] = 0.
        self.view(self.hidden)
        self.graph[:, 5] = False
        with self.assertRaisesRegex(ValueError, "member set"):
            self.view(self.hidden)
