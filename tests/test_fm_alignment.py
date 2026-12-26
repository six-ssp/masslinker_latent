import unittest

import torch
from masslinker_latent.fm.alignment import token_invariance


class TokenTest(unittest.TestCase):
    def test_only_supported_values_and_no_eligible_negative(self):
        torch.manual_seed(814)
        x = torch.randn(6, 20, 8, requires_grad=True)
        y = torch.randn_like(x)
        observed = torch.rand(6, 20) > .2
        assay = torch.tensor([0, 0, 0, 1, 1, 1])
        sources = torch.arange(6)
        def loss(one, two, group=sources):
            return token_invariance(one, two, observed, observed, group, assay, assay)
        ref = loss(x, y)
        torch.testing.assert_close(ref, loss(x.masked_fill(~observed[..., None], 120), y))
        torch.testing.assert_close(ref, loss(y, x))
        self.assertTrue(ref.isfinite())
        self.assertEqual(loss(x, y, assay).item(), 0.0)
        ref.backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertEqual(x.grad[~observed].abs().sum().item(), 0.0)

    def test_match_beats_mismatch(self):
        e = torch.eye(8)[:, None].expand(8, 3, 8)
        a = torch.zeros(8, dtype=torch.long)
        good = torch.ones(8, 3, dtype=torch.bool)
        args = (good, good, torch.arange(8), a, a)
        self.assertLess(token_invariance(e, e, *args), token_invariance(e, e.roll(1, 0), *args))
        good[:, 1:] = False
        self.assertEqual(token_invariance(e, e, *args).item(), 0)
