import unittest

import torch

from masslinker_latent.fm.alignment.train import TokenPretraining, token_step
from masslinker_latent.fm.alignment.restoration import restoration_step


class RestorationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(92)
        self.net = TokenPretraining([f"hsa{i:05d}" for i in range(256)], 16, 1)
        self.idx = torch.arange(256)
        n = 8
        x = torch.rand(n, 256, 9)
        x[..., 8] = 1
        a = x.clone()
        a[:, :50] = 0.
        target = torch.zeros_like(x)
        target[1::2, :, :8] = 2.
        target[..., 8] = 1.
        self.bank = dict(x=x, aug=a, c=x[..., 8], c2=a[..., 8], z=target,
                         train=torch.ones(n, dtype=torch.bool), y=torch.ones(n, 6),
                         source=torch.arange(n) // 2, excl=torch.arange(n) // 2,
                         assay=torch.arange(n) % 2)
        self.u = torch.arange(0, n, 2)

    def step(self, op=restoration_step):
        return op(self.net, self.bank, self.u, self.u + 1, self.idx, 13)

    def test_shared_forward_and_weights(self):
        calls = []
        with self.net.register_forward_hook(lambda m, a, o: calls.append(o[0])):
            loss, log = self.step()
        self.assertEqual(len(calls), 1)
        anchor = log["deviation"]
        restore = (calls[0][4:] - 2).square().mean()
        torch.testing.assert_close(restore, log["restoration"])
        ref = (anchor + restore) / 2 + .15 * log["invariance"] + .06 * log["physiology"]
        torch.testing.assert_close(loss, ref)
        calls[0].retain_grad()
        loss.backward()
        g = calls[0].grad[4:]
        self.assertGreater(float(g[:, :50].abs().sum()), 0)
        self.assertGreater(float(g[:, 50:].abs().sum()), 0)
        self.assertFalse(self.net._forward_hooks)

    def test_unsupported_targets_have_no_effect(self):
        self.bank["z"][1::2, :10, 8] = 0
        before, _ = self.step()
        self.bank["z"][1::2, :10, :8] = 19
        after, _ = self.step()
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.bank["x"][1, 25, :] = 0
        with self.assertRaises(ValueError):
            self.step()

    def test_original_validation_and_exception_cleanup(self):
        self.net.eval()
        with self.assertRaises(ValueError):
            self.step()
        self.assertFalse(self.net._forward_hooks)
        self.bank["train"].fill_(False)
        ref, old = self.step(token_step)
        out, measured = self.step()
        torch.testing.assert_close(ref, out, rtol=0, atol=0)
        for k in old:
            torch.testing.assert_close(old[k], measured[k], rtol=0, atol=0)

    def test_split_and_group_checks_happen_before_prediction(self):
        for key in ("source", "excl", "assay", "train"):
            old = self.bank[key][1].clone()
            self.bank[key][1] = False if key == "train" else 6
            with self.assertRaises(ValueError):
                self.step()
            self.bank[key][1] = old
            self.assertFalse(self.net._forward_hooks)
