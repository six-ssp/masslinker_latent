import itertools
import unittest

import torch

from masslinker_latent.fm.flow import ConditionalFlow, couple_noise, velocity_loss


class FlowTest(unittest.TestCase):
    def test_coupling_does_not_move_endpoint_or_cross_strata(self):
        torch.manual_seed(11)
        noise = torch.randn(6, 3, 4)
        target = torch.randn_like(noise)
        ref = target.clone()
        group = torch.tensor([0, 0, 0, 1, 1, 2])
        out = couple_noise(noise, target, group)
        for k in group.unique():
            i = torch.where(group == k)[0]
            distance = ((out[i] - target[i]) ** 2).sum()
            best = min(((noise[list(p)] - target[i]) ** 2).sum() for p in itertools.permutations(i.tolist()))
            torch.testing.assert_close(best, distance)
        self.assertTrue(torch.equal(ref, target))

    def test_identity_and_training(self):
        torch.manual_seed(12)
        field = ConditionalFlow(16, 8)
        x, z = torch.randn(2, 3, 256, 16)
        c, support = torch.rand(2, 3, 256)
        a = torch.tensor([0, 0, 1])
        y = field.restore(x, support, c, a)
        self.assertTrue(torch.equal(x, y))
        value = velocity_loss(field, x, z, support, c, a, 1-a, 0.05*torch.randn_like(x), torch.rand(3))
        value.backward()
        self.assertGreater(field.velocity[-1].weight.grad.abs().sum(), 0)
        torch.optim.SGD(field.parameters(), lr=.01).step()
        full = field.restore(x, support, c, a)
        small = field.restore(x[:1], support[:1], c[:1], a[:1])
        self.assertFalse(torch.equal(x, full))
        torch.testing.assert_close(small, full[:1])
