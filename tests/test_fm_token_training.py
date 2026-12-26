import unittest
from dataclasses import replace

import torch

from masslinker_latent.fm.alignment.train import (
    RecomputedAnchors, TokenPretraining, learning_rate, run_epoch, token_step,
)
from masslinker_latent.fm.batches import Objective
from masslinker_latent.fm.objectives import shared_mask


class TokenTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(916)
        n = 16
        train = torch.arange(n) < 8
        self.rep = torch.arange(256)
        self.rep[7] = 6
        self.bank = {
            "x": torch.rand(n, 256, 9)[:, self.rep], "aug": torch.rand(n, 256, 9)[:, self.rep],
            "c": torch.rand(n, 256)[:, self.rep], "c2": torch.rand(n, 256)[:, self.rep],
            "z": torch.rand(n, 256, 9), "y": torch.zeros(n, 6), "train": train,
            "source": torch.arange(n) // 2, "excl": torch.arange(n) // 2,
            "assay": (~train).long() * 2 + torch.arange(n) % 2,
        }
        self.model = TokenPretraining([f"hsa{i:05d}" for i in range(256)], 16, 1)
        self.u = torch.arange(0, 8, 2)

    def test_validation_constant_and_training_updates(self):
        a = run_epoch(self.model, self.bank, self.rep, 1)
        b = run_epoch(self.model, self.bank, self.rep, 10)
        self.assertEqual(a, b)
        self.assertEqual(a["n"], 8)
        self.assertEqual(a["physiology"], 0.)
        self.assertAlmostEqual(a["total"], a["deviation"] + .15 * a["invariance"], places=6)
        opt = torch.optim.AdamW(self.model.parameters(), weight_decay=.02)
        before = self.model.encoder.experts.detach().clone()
        results = run_epoch(self.model, self.bank, self.rep, 1, optimizer=opt, batch=4)
        self.assertEqual(results["n"], 8)
        self.assertFalse(torch.equal(before, self.model.encoder.experts))
        self.assertEqual(opt.param_groups[0]["lr"], learning_rate(1, 1, 2))
        self.assertTrue(all(p.grad is None for p in self.model.project.parameters()))

    def test_ineligible_tokens_do_not_contribute(self):
        for side in ("x", "aug"):
            self.bank[side][..., 8] = 0
        loss, metrics = token_step(self.model, self.bank, self.u, self.u + 1, self.rep, 7)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(metrics["cross"].item(), 1.)
        self.assertEqual(metrics["masked_targets"].item(), 0.)
        loss.backward()
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in self.model.parameters()))

    def test_all_anchors_hidden(self):
        loss, metrics = token_step(
            self.model, self.bank, self.u, self.u + 1, self.rep, 7, Objective(mask=1.),
        )
        self.assertEqual(metrics["invariance"].item(), 0.)
        self.assertEqual(metrics["masked_targets"].item(), 1.)
        self.assertGreater(loss.item(), 0.)

    def test_recomputed_anchor_uses_original_targets(self):
        u = self.u
        left, cov = self.bank["x"][u], self.bank["c"][u]
        hide = shared_mask(left[..., 8], self.rep, generator=torch.Generator().manual_seed(96))
        left[hide] = 0
        cov[hide] = 0
        view = RecomputedAnchors(u, hide, left, cov)

        def step(data):
            return token_step(self.model, self.bank, u, u + 1, self.rep, 96, anchors=data)

        # With no changes to other paths, the encoder already hides these entries.
        ref, _ = step(None)
        value, terms = step(view)
        torch.testing.assert_close(value, ref, atol=0, rtol=0)
        self.assertGreater(terms["masked_targets"].item(), 0.)
        empty = replace(view, x=left * 0, coverage=cov * 0)
        value, other = step(empty)
        self.assertEqual(other["invariance"].item(), 0.)
        self.assertEqual(other["masked_targets"], terms["masked_targets"])
        self.assertTrue(value.isfinite())
        self.assertFalse(torch.equal(terms["deviation"], other["deviation"]))

    def test_recomputed_guard(self):
        u = self.u
        orig = self.bank["c"][u]
        hide = torch.zeros_like(orig, dtype=torch.bool)
        hide[:, 0] = True
        view = RecomputedAnchors(u, hide, torch.zeros_like(self.bank["x"][u]), orig * 0)
        wrong = orig * 0
        wrong[:, 6] = orig[:, 6]
        for invalid in (
            replace(view, rows=u.flip(0)), replace(view, mask=~hide),
            replace(view, coverage=orig), replace(view, coverage=wrong),
            replace(view, coverage=(orig + 1).masked_fill(hide, 0)),
            replace(view, x=view.x + torch.nan), replace(view, x=view.x[..., :-1]),
            replace(view, x=view.x.double()), replace(view, x=view.x + hide[..., None]),
            replace(view, x=view.x + (~hide)[..., None]),
        ):
            with self.assertRaises(ValueError):
                invalid.checked(u, hide, self.rep, orig)

    def test_split_and_pair_guards(self):
        def step(v):
            token_step(self.model, self.bank, self.u, v, self.rep, 7)
        for invalid in (self.u + 8, self.u - 1, self.u.roll(1), self.u[:0]):
            with self.assertRaises(ValueError):
                step(invalid)
        for key, message in (("excl", "excl"), ("assay", "study")):
            self.bank[key][1] += 10
            with self.assertRaisesRegex(ValueError, message):
                step(self.u + 1)
            self.bank[key][1] -= 10
        self.model.eval()
        with self.assertRaisesRegex(ValueError, "partition"):
            step(self.u)
        self.bank["source"][8] = 0
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_epoch(self.model, self.bank, self.rep, 1)

    def test_schedule_boundaries(self):
        self.assertAlmostEqual(learning_rate(1, 0, 742), .000024)
        self.assertAlmostEqual(learning_rate(2, 0, 742), .00004)
        self.assertAlmostEqual(learning_rate(10, 741, 742), .00002)
        for args in [(11, 0, 1), (0, 0, 1), (1, 1, 1), (1, -1, 1)]:
            with self.assertRaises(ValueError):
                learning_rate(*args)
