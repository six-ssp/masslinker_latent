import unittest

import torch

from masslinker_latent.fm.alignment.train import TokenPretraining, token_step
from masslinker_latent.fm.members import PathwayMembers
from masslinker_latent.fm.members.supervision import WindowDecoder, native_step


class NativeWindowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        names = [f"hsa{i:05d}" for i in range(256)]
        graph = torch.eye(256, dtype=torch.bool)
        graph[2, 0] = True
        self.members = PathwayMembers(names, graph)
        self.net = TokenPretraining(names, 16, 1)
        self.head = WindowDecoder(self.members, width=16, channels=3)
        x = torch.rand(8, 256, 9)
        self.bank = dict(x=x, aug=x.clone(), c=x[..., 8], c2=x[..., 8], z=x.clone(),
                         source=torch.arange(8)//2, excl=torch.arange(8)//2,
                         train=torch.arange(8)<6, y=torch.ones(8, 6),
                         assay=torch.arange(8)%2)
        self.truth = torch.zeros(6, 256, 2)
        self.ok = torch.zeros(6, 256, dtype=torch.bool)
        self.u = torch.tensor([0, 2, 4])
        self.v = self.u + 1
        self.reps = torch.arange(256)

    def call(self):
        return native_step(self.net, self.head, self.bank, self.u, self.v, self.reps,
                           99, self.truth, self.ok)

    def test_window_only_uses_member_paths(self):
        h = torch.randn(3, 256, 16, requires_grad=True)
        out = self.head(h)
        z = self.head.project((h[:, 0] + h[:, 2]) / 2)
        torch.testing.assert_close(out[:, 0], z @ self.head.filter[0] + self.head.bias[0])
        out[:, 0].sum().backward()
        self.assertEqual(torch.where(h.grad.abs().sum((0, 2)) > 0)[0].tolist(), [0, 2])

    def test_missing_target_batch(self):
        a, _ = self.call()
        b, _ = token_step(self.net, self.bank, self.u, self.v, self.reps, 99)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.backward()
        self.assertTrue(all(t.grad is None for t in self.head.parameters()))

    def test_partner_targets_and_relative_weights(self):
        self.ok[1, 3] = True
        self.truth[1, 3] = 2.
        self.truth[0, 3] = 5.
        self.ok[0, 3] = True
        output = []
        with self.head.register_forward_hook(lambda m, a, z: output.append(z)):
            loss, log = self.call()
        self.assertEqual(output[0].shape, (1, 256, 2))
        restore = (output[0][0, 3] - 2).square().mean()
        torch.testing.assert_close(log["native"], restore)
        expected = .75 * log["deviation"] + .25 * restore + .15 * log["invariance"] + .06 * log["physiology"]
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(self.net.encoder.shared.weight.grad.abs().sum() > 0)
        self.assertTrue(self.head.filter.grad[3].abs().sum() > 0)
        self.assertFalse(self.head.filter.grad[4].any())

    def test_reject_wrong_row_wrong_split_and_invalid_target(self):
        self.ok[1, 3] = True
        self.truth[1, 9] = 8
        with self.assertRaises(ValueError):
            self.call()
        self.truth.zero_()
        self.v[0] = 7
        with self.assertRaises(ValueError):
            self.call()
        self.v[0] = 1
        self.net.eval()
        with self.assertRaises(ValueError):
            self.call()
        self.net.train()
        self.bank["excl"][0] = 22
        with self.assertRaises(ValueError):
            self.call()
        self.assertFalse(self.net._forward_hooks)
        self.bank["excl"][0] = 0
        self.net.encoder.hsa = self.net.encoder.hsa[::-1]
        with self.assertRaises(ValueError):
            self.call()
