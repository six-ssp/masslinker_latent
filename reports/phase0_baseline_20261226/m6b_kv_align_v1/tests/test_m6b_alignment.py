"""No weights, real examples or online model access."""
import unittest

import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from reports.phase0_baseline_20261226.m6b_kv_align_v1.src import align, fit, generate


class Alignment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(88)
        torch.set_num_threads(1)

    def test_estimated_embedding_scale(self):
        w = torch.randn(2300, 4)
        self.assertAlmostEqual(align.embedding_rms(w), w.double().square().mean().sqrt().item(), 6)
        with self.assertRaises(ValueError):
            align.TinyProjector(0.)

    def test_freeze_rms_and_zeros(self):
        p = align.TinyProjector(.063)
        self.assertEqual(sum(w.numel() for w in p.parameters()), 477296)
        x = torch.randn(3, 8, 128, requires_grad=True)
        out = fit.prefix(p, x, [0, 1, -1])
        self.assertFalse(out[2].any())
        torch.testing.assert_close(out[:2].square().mean(-1).sqrt(), torch.full((2, 8), .063))
        out.mean().backward()
        self.assertIsNone(x.grad)
        self.assertTrue(all(w.grad.abs().sum() > 0 for w in p.parameters()))
        self.assertEqual(fit.prefix(None, x, [1, 0]).shape, (2, 0, 4096))

    def test_permutation_and_slot_order(self):
        p = align.TinyProjector(.014, 34)
        x = torch.randn(2, 8, 128)
        u = fit.prefix(p, x, [1, 0])
        v = fit.prefix(p, x.flip(1), [0, 1])
        torch.testing.assert_close(u.flip((0, 1)), v)
        with self.assertRaises(ValueError):
            fit.prefix(p, x[:, :6], [1, 0])

    def test_lora_merged_and_frozen(self):
        base = nn.Linear(17, 9)
        adapter = align.Adapter(base, torch.Generator().manual_seed(4))
        self.assertEqual(adapter.a.shape, (8, 17))
        self.assertFalse(base.weight.requires_grad)
        x = torch.randn(3, 4, 17)
        hooks = [(None, 'q_proj', adapter)]
        align.phase(hooks, False)
        self.assertFalse(any(w.requires_grad for w in adapter.parameters()))
        torch.testing.assert_close(adapter(x), base(x))
        align.phase(hooks, True)
        adapter(x).mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertTrue(adapter.b.grad.norm() > 0)
        with torch.no_grad():
            adapter.b.copy_(torch.randn_like(adapter.b))
        ref = adapter.eval()(x)
        torch.testing.assert_close(adapter.merge()(x), ref, rtol=1e-5, atol=1e-5)

    def test_warmup_and_exact_matching_of_b(self):
        for k in range(1, 11):
            self.assertEqual(fit.recipe('lung1', k, 5), (False, .001))
        self.assertTrue(fit.recipe('lung2', 11, 5)[0])
        for k in range(1, 11):
            self.assertEqual(fit.recipe('kv', k, 5), fit.recipe('text', k, 5))

    def test_logprob_and_gradients(self):
        cfg = Qwen3Config(vocab_size=32000, hidden_size=24, intermediate_size=32,
                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=12, use_sliding_window=False)
        model = Qwen3ForCausalLM(cfg).requires_grad_(False).eval()
        ids = torch.tensor([2, 6, 9])
        pre = torch.randn(4, 8, 24, requires_grad=True)
        last, logits = align.binary(model, pre, ids)
        ln = model.lm_head(last).log_softmax(-1)[:, list(align.CLASSES)]
        torch.testing.assert_close(ln[:, 0]-ln[:, 1], logits[:, 0]-logits[:, 1],
                                   atol=2e-6, rtol=1e-5)
        logits.sum().backward()
        self.assertTrue(pre.grad.norm() > 0)

    def test_pad_boundaries(self):
        self.assertEqual(align.pad([4, 2], 4), [4, 2, 2, 2])
        for values in ([], [1, 2, 3]):
            with self.assertRaises(ValueError):
                align.pad(values, 2)
        for soft in (0, 8):
            p, lens = generate.right_pad([[4, 3], [8]], soft)
            self.assertEqual(lens, [2+soft, 1+soft])
            self.assertTrue(all(len(r)+soft == generate.WIDTH for r in p))
        with self.assertRaises(ValueError):
            generate.right_pad([[9]*generate.WIDTH], 8)

    def test_right_padding_cannot_see_future_text(self):
        cfg = Qwen3Config(vocab_size=110, hidden_size=24, intermediate_size=32,
                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=12, use_sliding_window=False)
        model = Qwen3ForCausalLM(cfg).requires_grad_(False).eval()
        engine = generate.Fixed(model, 4, generate.CAPACITY, 4)
        prompts = [[1, 4, 7, 9], [1], [4, 2], [9, 2, 3]]
        for soft in (0, 8):
            engine.prefix = torch.randn(4, soft, 24)
            output = engine.generate(prompts, max_new_tokens=3)
            for j, (generated, _) in enumerate(output):
                for k, token in enumerate(generated):
                    x = model.model.embed_tokens(torch.tensor([prompts[j]+generated[:k]]))
                    x = torch.cat([engine.prefix[j:j+1], x], 1)
                    expected = model(inputs_embeds=x, use_cache=False).logits[0, -1].argmax()
                    self.assertEqual(token, int(expected))
