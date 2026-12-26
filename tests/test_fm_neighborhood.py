import json
import unittest
from pathlib import Path

import numpy as np
import torch

from masslinker_latent.fm.alignment.windows import pathway_view, profiles
from masslinker_latent.fm.members import PathwayMembers
from masslinker_latent.fm.members.neighborhood import LocalContrasts


def graph_for(n):
    graph = torch.zeros((256, n), dtype=torch.bool)
    graph[torch.arange(256), torch.arange(256) % n] = True
    return graph


def bounds_for(mz):
    return np.column_stack((np.asarray(mz) - .002, np.asarray(mz) + .002))


def synthetic_rbf(n, rng):
    wcb = np.zeros((n, 60))
    wcb[:, :2] = rng.uniform([1., -.5], [8., 2.], (n, 2))
    wcb[:, 20:22] = rng.uniform(200, 1600, (n, 2))
    wcb[:, 40:42] = rng.uniform(5, 80, (n, 2))
    return wcb


class LocalContrastsTest(unittest.TestCase):
    def compare(self, mod, x, keep, expected=None):
        actual = mod(x, keep)
        self.assertEqual(actual.dtype, x.dtype)
        self.assertEqual(actual.shape, (len(x), 256, 8))
        self.assertTrue(torch.isfinite(actual).all())
        # Exercise the accelerator arithmetic on CPU without allocating a CUDA context.
        other = mod._torch(x.masked_fill(~keep[..., None], 0).double(), keep)
        tolerance = 1.e-7 if x.dtype == torch.float32 else 2.e-12
        torch.testing.assert_close(actual.double(), other, atol=tolerance, rtol=0.)
        if expected is not None:
            np.testing.assert_array_equal(actual.float().numpy(), expected)
        return actual

    def test_public_layout_and_synthetic_spectra_match_original_view(self):
        schema = json.loads((Path(__file__).resolve().parents[1] / "assets/schema.json").read_bytes())
        local = LocalContrasts.from_schema(schema)
        self.assertEqual(tuple(local.graph.shape), (1828, 256))
        self.assertEqual(len(local.windows), 4198)
        self.assertFalse(list(local.parameters()))
        paths = PathwayMembers(schema["pathways"], local.graph.T)
        bounds = np.array([g["window"] for g in schema["groups"]], float)
        centers = bounds.mean(1)
        rng = np.random.default_rng(227490)
        profiles_list, masks, refs = [], [], []
        for count in [0, 1, 58, 150, 630]:
            wcb = synthetic_rbf(len(centers), rng)
            chosen = np.sort(rng.choice(len(centers), count, replace=False))
            wcb[chosen[::11], 0:2] = -1.
            vals, support = profiles(wcb[chosen])
            full = np.full((len(centers), 5), np.nan)
            full[chosen] = vals
            present = np.zeros(len(centers), bool)
            present[chosen] = support
            hidden = np.zeros(256, bool)
            hidden[rng.choice(256, 5, replace=False)] = True
            keep = paths.visible(torch.from_numpy(present[None]), torch.from_numpy(hidden[None]))[0]
            full[~keep.numpy()] = np.nan
            target, _ = pathway_view(chosen, wcb[chosen], local.graph.numpy(),
                                     centers, local.cluster.numpy(), hidden)
            self.assertFalse(target[hidden].any())
            profiles_list.append(full)
            masks.append(keep)
            refs.append(target[:, :8])
        x = torch.from_numpy(np.stack(profiles_list))
        keep = torch.stack(masks)
        z = self.compare(local, x, keep, np.stack(refs))
        self.assertGreater(int(torch.count_nonzero(z)), 30)
        self.compare(local, x.float(), keep)
        # A hidden amount, RT or width cannot enter even indirectly through a reference.
        changed = x.masked_fill(~keep[..., None], 123456.)
        torch.testing.assert_close(z, local(changed, keep), rtol=0., atol=0.)
        for i in range(len(x)):
            torch.testing.assert_close(z[i:i+1], local(x[i:i+1], keep[i:i+1]), rtol=0., atol=0.)

    def test_cluster_transitivity_and_exclusion_of_path_members(self):
        # Endpoints touching exactly do not overlap. First three form a chain.
        bounds = np.array([[100., 101.], [100.5, 102.], [101.5, 103.], [103., 104.], [104., 105.]])
        graph = graph_for(5)
        graph[0, 3] = True
        mod = LocalContrasts(graph, bounds)
        self.assertEqual(len(set(mod.cluster[:3].tolist())), 1)
        self.assertEqual(len(set(mod.cluster.tolist())), 3)
        x = torch.zeros(1, 5, 5)
        x[0, :, 0] = torch.tensor([5., 1., 2., 3., 4.])
        keep = torch.tensor([[True, False, True, False, False]])
        self.assertFalse(self.compare(mod, x, keep).any())
        keep = torch.tensor([[True, False, False, True, False]])
        y = self.compare(mod, x, keep)
        self.assertFalse(y[0, 0].any())   # Both measured windows are members of pathway 0.
        self.assertEqual(y[0, 5, 0], 1.)  # Duplicate window 0 in a different pathway.
        x[0, 3, 1] = .6                  # Exceed RT radius even though the masses are close.
        self.assertFalse(self.compare(mod, x, keep).any())

    def test_cap_is_before_exclusion_and_mask_before_search(self):
        bounds = np.vstack([np.tile([100., 101.], (33, 1)), [102., 103.]])
        mod = LocalContrasts(graph_for(34), bounds)
        x = torch.zeros(2, 34, 5, dtype=torch.float64)
        x[:, :33, 0] = 2.
        x[:, 33, 0] = 1.
        keep = torch.ones((2, 34), dtype=torch.bool)
        keep[1, 1] = False
        y = self.compare(mod, x, keep)
        self.assertEqual(y[0, 0, 0], 0.)
        self.assertEqual(y[1, 0, 0], 1.)

    def test_six_neighbors_and_global_order_on_equal_distance(self):
        mod = LocalContrasts(graph_for(8), bounds_for([100.] + [101.] * 7))
        x = torch.zeros(1, 8, 5)
        x[0, 0, 0] = 2.
        x[0, 1:7, 0] = 1.
        x[0, 7, 0] = 3.
        keep = torch.ones(1, 8, dtype=torch.bool)
        self.assertEqual(self.compare(mod, x, keep)[0, 0, 0], 1.)
        keep[0, 2] = False
        self.assertAlmostEqual(self.compare(mod, x, keep)[0, 0, 0].item(), 4/6, places=6)

    def test_rounding_can_change_sign_after_caching(self):
        mod = LocalContrasts(graph_for(2), bounds_for([203., 204.]))
        keep = torch.ones((1, 2), dtype=torch.bool)
        x = torch.zeros((1, 2, 5), dtype=torch.float64)
        x[0, :, 0] = torch.tensor([1., 1.+1e-9], dtype=torch.float64)
        self.assertEqual(self.compare(mod, x, keep)[0, 0, 0], -1.)
        self.assertEqual(self.compare(mod, x.float(), keep)[0, 0, 0], 0.)

    def test_validation(self):
        graph = graph_for(2)
        bounds = bounds_for([199., 200.])
        with self.assertRaises(ValueError):
            LocalContrasts(graph.float(), bounds)
        with self.assertRaises(ValueError):
            LocalContrasts(graph, bounds[:, ::-1])
        mod = LocalContrasts(graph, bounds)
        x = torch.zeros(1, 2, 5)
        keep = torch.ones(1, 2, dtype=torch.bool)
        self.assertEqual(mod(x[:0], keep[:0]).shape, (0, 256, 8))
        with self.assertRaises(ValueError):
            mod(x, keep.float())
        with self.assertRaises(ValueError):
            mod(x[:, :, :4], keep)
        with self.assertRaises(ValueError):
            mod(x.masked_fill(keep[..., None], torch.nan), keep)
        with self.assertRaises(ValueError):
            mod.float()(x, keep)
