import unittest
import torch

from masslinker_latent.fm.members import PathwayMembers


class MemberTests(unittest.TestCase):
    def setUp(self):
        self.ids = tuple(f"hsa{i:05d}" for i in range(256))
        self.map = torch.eye(256, dtype=torch.bool)
        self.map[:, 0] = True
        self.map[3, 2] = True
        self.pack = PathwayMembers(self.ids, self.map)
        self.present = torch.ones(3, 256, dtype=torch.bool)
        self.present[0, 1] = False
        self.x = torch.randn(3, 256, 2, dtype=torch.float64)
        self.x[1, 1] = 0.

    def test_gram_and_inverse(self):
        x = self.x.clone()
        x[0, 1] = torch.nan
        expected = x.masked_fill(~self.present[..., None], 0)
        z, flags = self.pack(x, self.present)
        self.assertEqual(z.shape, (3, 256, 3, 2))
        self.assertFalse(flags[0, 1, 1])
        self.assertTrue(flags[1, 1, 1])
        self.assertFalse(z[~flags].any())
        flat, raw = z.flatten(1), expected.flatten(1)
        torch.testing.assert_close(flat @ flat.T, raw @ raw.T)
        torch.testing.assert_close(self.pack.adjoint(z), expected)

    def test_overlap_and_hidden_gradients(self):
        hide = torch.zeros(3, 256, dtype=torch.bool)
        hide[0, 2] = True
        hide[2, :] = True
        x = self.x.requires_grad_()
        z, flags = self.pack(x, self.present, hide)
        self.assertFalse(flags[0, :, 0].any())
        self.assertFalse(flags[0, 3, 1])
        self.assertTrue(flags[0, 3, 2])
        self.assertFalse(flags[2].any())
        z.square().sum().backward()
        expected = 2 * x.detach()
        expected[0, :3] = 0
        expected[2] = 0
        torch.testing.assert_close(x.grad, expected)

    def test_loading_a_different_member_map_fails(self):
        state = self.pack.state_dict()
        same = PathwayMembers(self.ids, self.map.clone())
        same.load_state_dict(state)
        with self.assertRaises(ValueError):
            PathwayMembers(self.ids[::-1], self.map).load_state_dict(state)
        with self.assertRaises(ValueError):
            PathwayMembers(self.ids, self.map.flip(1)).load_state_dict(state)

    def test_order_and_guards(self):
        order = torch.arange(255, -1, -1)
        alt = PathwayMembers(self.ids[::-1], self.map[order])
        z, flags = self.pack(self.x, self.present)
        rotated, valid = alt(self.x, self.present)
        torch.testing.assert_close(z[:, order], rotated)
        self.assertTrue(torch.equal(flags[:, order], valid))
        with self.assertRaises(ValueError):
            PathwayMembers(self.ids, self.map.float())
        with self.assertRaises(ValueError):
            PathwayMembers([self.ids[0]] * 256, self.map)
        with self.assertRaises(ValueError):
            PathwayMembers(self.ids, self.map[1:].new_zeros(self.map.shape))
        with self.assertRaises(ValueError):
            self.pack(self.x, self.present.float())
        with self.assertRaises(ValueError):
            self.pack(self.x, self.present, self.present[:, :10])
        with self.assertRaises(ValueError):
            self.pack(self.x[:, :2], self.present)
        self.x[0, 0] = torch.inf
        with self.assertRaises(ValueError):
            self.pack(self.x, self.present)
