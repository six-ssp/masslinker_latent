"""No customer spectra, downloaded checkpoint or CUDA required."""
import json
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.decode import PrefixDecoder
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.model import (
    MetabolicKVProjector, completion_loss, DropLoRA)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.pilot import (
    neutral, standardize, batches)


class TestM6Projector(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_zones_gradient_and_zero(self):
        m = MetabolicKVProjector(32)
        x = torch.randn(2,512,128, requires_grad=True)
        empty = torch.tensor([False,True])
        y = m(x,empty)
        self.assertEqual(y.shape, (2,32,32))
        self.assertFalse(y[1].any())
        other = x.detach().clone()
        other[:,256:] = torch.randn_like(other[:,256:])
        z = m(other,empty)
        torch.testing.assert_close(y[:,:16],z[:,:16])
        self.assertFalse(torch.equal(y[:,16:],z[:,16:]))
        self.assertTrue(torch.all(m.alpha==.1))
        y.square().sum().backward()
        self.assertIsNone(x.grad)
        for layer in (m.pathways,m.bands):
            self.assertGreater(layer.queries.grad.norm().item(),0)
        with self.assertRaises(ValueError):
            m(x[:,:256])

    def test_fold_only(self):
        x = torch.randn(6,512,128)
        u = standardize(x,[1,3,4])
        x[0].fill_(-1000)
        x[5].fill_(1000)
        v = standardize(x,[1,3,4])
        torch.testing.assert_close(u[1:5],v[1:5])
        self.assertTrue(v.abs().max()<=8)
        torch.testing.assert_close(v[[1,3,4]].mean(0),torch.zeros_like(v[0]),atol=1.e-4,rtol=0)

    def test_prompt_space(self):
        query = json.dumps(neutral('serum','negative')).lower()
        for term in ('cancer','study','patient','hsa','diagnosis','joint','elevated','baseline'):
            self.assertNotIn(term,query)
        with self.assertRaises(ValueError):
            neutral('serum','arbitrary label')

    def test_balanced_steps(self):
        order = batches(list(range(33)),2,1234)
        self.assertEqual(order,batches(list(range(33)),2,1234))
        self.assertEqual(len(order),10)
        for i in (0,5):
            self.assertEqual(sorted(sum(order[i:i+5],[])),list(range(33)))

    def test_merge(self):
        base = torch.nn.Linear(32,24,bias=False).requires_grad_(False)
        mod = DropLoRA(base,torch.Generator().manual_seed(5)).eval()
        with torch.no_grad():
            mod.b.normal_()
        x = torch.randn(4,32)
        expected = mod(x)
        torch.testing.assert_close(mod.merge()(x),expected,rtol=1e-5,atol=1e-5)

    def small(self):
        cfg = Qwen3Config(vocab_size=90, hidden_size=32, num_hidden_layers=2,
                          intermediate_size=48, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, use_sliding_window=False)
        cfg._attn_implementation = 'sdpa'
        return Qwen3ForCausalLM(cfg).requires_grad_(False).eval()

    def test_decode_vs_native(self):
        model = self.small()
        prompts = [[12,79],[18,17,19,2]]
        prefix = torch.randn(2,32,32)
        engine = PrefixDecoder(model,3,64,prefill=2)
        with torch.no_grad():
            for pfx in (prefix,None):
                rows, odds = engine.run(prompts,pfx,4,(5,8))
                for i,p in enumerate(prompts):
                    generated = []
                    for j in range(4):
                        text = model.model.embed_tokens(torch.tensor([p+generated]))
                        x = text if pfx is None else torch.cat([pfx[i:i+1],text],1)
                        logits = model(inputs_embeds=x,use_cache=False).logits[0,-1]
                        if j==0:
                            lp = logits.log_softmax(-1)
                            self.assertAlmostEqual(odds[i],(lp[5]-lp[8]).item(),places=5)
                        generated.append(int(logits.argmax()))
                    self.assertEqual(rows[i][0],generated)

    def test_prefix_loss_matches_native(self):
        model = self.small()
        pfx = torch.randn(2,32,32,requires_grad=True)
        examples = [(0,[1,2,3],[17,44]),(1,[3,6],[42,10,4])]
        loss = completion_loss(model,pfx,examples,3.,9.)
        target = 0.
        expected = pfx.detach().clone().requires_grad_()
        for i,p,t in examples:
            x = torch.cat([expected[i:i+1],model.model.embed_tokens(torch.tensor([p+t]))],1)
            logits = model(inputs_embeds=x,use_cache=False).logits[0,-len(t)-1:-1]
            per = torch.nn.functional.cross_entropy(logits,torch.tensor(t),reduction='none')
            target += per.sum()+2*per[0]
        (target/9).backward()
        torch.testing.assert_close(loss,target)
        torch.testing.assert_close(pfx.grad,expected.grad)
        self.assertFalse(any(p.grad is not None for p in model.parameters()))
