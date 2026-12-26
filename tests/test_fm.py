from unittest import TestCase
import torch
from masslinker_latent.fm import (
    MassLinkerFM, Pretraining, dev_mim, invariance, physiology, shared_mask,
)
from masslinker_latent.fm.batches import check_split, paired_batches, pretrain_step


class TestPathwayFM(TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.ids = [f"hsa{i:05d}" for i in range(256)]
        self.fm = MassLinkerFM(self.ids, width=16, layers=2).eval()
        self.x = torch.rand(3, 256, 9)
        self.c = torch.rand(3, 256)
        self.p = torch.tensor([1, 0, 1])

    def test_masked_input_is_hidden(self):
        mask = shared_mask(self.x[..., 8], torch.arange(256))
        y = self.fm(self.x, self.c, self.p, mask)
        self.x[mask] = 500
        self.c[mask] = 1
        torch.testing.assert_close(y, self.fm(self.x, self.c, self.p, mask))
        self.assertEqual(tuple(y.shape), (3, 256, 16))

    def test_empty_and_placeholder(self):
        self.x[..., 8] = 0
        a, hit = self.fm.memory(self.x, self.c, self.p)
        self.assertFalse(hit.any())
        self.assertTrue(a.isfinite().all())
        torch.testing.assert_close(a, self.fm(self.x * 0, self.c, self.p))

    def test_order_and_batch(self):
        a = self.fm(self.x, self.c, self.p)
        torch.testing.assert_close(a[:1], self.fm(self.x[:1], self.c[:1], self.p[:1]))
        with self.assertRaises(ValueError):
            MassLinkerFM(self.ids[::-1], width=16, layers=2).load_state_dict(self.fm.state_dict())
        with self.assertRaises(ValueError):
            MassLinkerFM([self.ids[0]] * 256)

    def test_aliased_rows_are_masked_together(self):
        rep = torch.arange(256)
        rep[11] = 3
        mask = shared_mask(torch.ones(100, 256), rep)
        self.assertTrue(torch.equal(mask[:, 3], mask[:, 11]))
        self.assertLess(abs(float(mask.float().mean()) - .25), .02)
        self.assertFalse(shared_mask(torch.zeros(2, 256), rep).any())

    def test_heads_and_missing(self):
        m = Pretraining(self.ids, width=16, layers=2)
        a, b, c = m(self.x, self.c, self.p, None)
        self.assertEqual(tuple(a.shape), (3, 256, 8))
        self.assertEqual(tuple(b.shape), (3, 64))
        w = torch.ones_like(c)
        w[:, 1] = 0
        y = torch.zeros_like(c)
        y[:, 1] = torch.nan
        parts = physiology(c, y, w)
        self.assertEqual(parts[1].item(), 0)
        self.assertTrue(torch.isfinite(parts).all())
        parts.sum().backward()
        for par in m.heads["sex"].parameters():
            self.assertEqual(par.grad.abs().sum().item(), 0)
        self.assertGreater(float(m.encoder.experts.grad.abs().sum()), 0)
        self.assertEqual(float(dev_mim(a.detach(), a.detach() + 1, self.c * 0)), 0)

    def test_no_false_negatives(self):
        x = torch.eye(3, requires_grad=True)
        assay = torch.tensor([0, 0, 2])
        self.assertEqual(float(invariance(x, x, torch.tensor([1, 1, 2]), assay, assay).detach()), 0)
        ids = torch.arange(3)
        correct = invariance(x, x, ids, assay, assay)
        swapped = invariance(x, x[[1, 0, 2]], ids, assay, assay)
        self.assertGreater(float((swapped - correct).detach()), 1)
        swapped.backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertFalse(x.grad[-1].any())

    def test_training_split_and_positive_pair_guard(self):
        train = torch.arange(12) < 8
        b = {
            "x": torch.rand(12, 256, 9), "aug": torch.rand(12, 256, 9),
            "c": torch.rand(12, 256), "c2": torch.rand(12, 256),
            "y": torch.zeros(12, 6), "z": torch.rand(12, 256, 9),
            "source": torch.arange(12) // 2, "excl": torch.arange(12) // 2,
            "assay": (~train).long() * 2 + torch.arange(12) % 2, "train": train,
        }
        index = torch.arange(256)
        check_split(b, index)
        model = Pretraining(self.ids, width=16, layers=1)
        anchors = []
        for u, v in paired_batches(b, True, 1, 4):
            anchors.extend(u.tolist())
            self.assertTrue(torch.equal(b["source"][u], b["source"][v]))
            loss, terms = pretrain_step(model, b, u, v, index, 48)
            loss.backward()
            self.assertTrue(loss.isfinite())
            self.assertEqual(terms["physiology"].item(), 0)
        self.assertEqual(sorted(anchors), list(range(8)))
        u = torch.tensor([8, 10])
        with self.assertRaisesRegex(ValueError, "validation"):
            pretrain_step(model, b, u, u, index, 12)
        with self.assertRaisesRegex(ValueError, "positive pair"):
            pretrain_step(model, b, u, u.flip(0), index, 12)
        b["assay"][9] = 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_split(b, index)
