"""CPU-only structural tests. No cohort files, model parameters or RAG input."""
import unittest
import tempfile
from common_a import METHODS, Path, hashlib, np, population, save
from controls import references, swap_front


def synthetic_keys(name, n):
    return [hashlib.sha256(f"mock:{name}:{i}".encode()).hexdigest() for i in range(n)]


class ProtocolTests(unittest.TestCase):
    def test_reference_draws_are_template_locked(self):
        keys = synthetic_keys("A", 24)
        ix = references(keys)
        post = references(keys, n_followup=3)
        rng = np.random.default_rng([962261, 0, 0])
        for a, b in zip(ix, post, strict=True):
            p = np.argsort(keys)[rng.permutation(24)]
            for i, row in enumerate(a):
                np.testing.assert_array_equal(row, p[p != i][:10])
            for row in b:
                np.testing.assert_array_equal(row, p[:10])
        self.assertEqual(ix.shape, (20, 24, 10))
        self.assertEqual(post.shape, (20, 3, 10))
        with self.assertRaises(AssertionError):
            references(keys[:-1] + [keys[0]])

    def test_membership_is_independent_and_outcomes_are_rejected(self):
        roster = {name:dict(baseline=synthetic_keys(name, 20),
                            followup=synthetic_keys(name + "_later", 2)) for name in METHODS}
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            save(d / "ok", roster)
            fixed, keys = population(d / "ok")
            self.assertEqual(len(keys), 66)
            for block in fixed.values():
                for arr in block.values():
                    self.assertEqual(arr, sorted(arr))
            roster["HILIC"]["label"] = 0
            save(d / "extra", roster)
            with self.assertRaises(AssertionError):
                population(d / "extra")
            del roster["HILIC"]["label"]
            roster["POLAR"]["followup"][0] = roster["APOLAR"]["baseline"][0]
            save(d / "duplicated", roster)
            with self.assertRaises(AssertionError):
                population(d / "duplicated")

    def test_permutation_preserves_every_occupied_coordinate(self):
        rows = []
        for j in range(8):
            x = np.zeros((1828, 60), np.float32)
            x[[1, 11, 22+j]] = j + 1
            area = np.zeros(8192)
            area[[0, 3, 33+j]] = 2*j+1
            rows.append(dict(x=x, high=x[:, :20].any(1), area=area))
        variants = []
        for seed in range(3):
            fake, counts = swap_front(rows, seed)
            self.assertEqual(counts["window_changed"], 16)
            self.assertEqual(counts["bin_changed"], 16)
            for old, new in zip(rows, fake, strict=True):
                for key in ("area", "x"):
                    np.testing.assert_array_equal(old[key] > 0, new[key] > 0)
            for key in ("area", "x"):
                np.testing.assert_array_equal(np.sort([r[key] for r in rows], axis=0),
                                              np.sort([r[key] for r in fake], axis=0))
            variants.append(tuple(row["area"][0] for row in fake))
        self.assertGreater(len(set(variants)), 1)


if __name__ == "__main__":
    unittest.main()
