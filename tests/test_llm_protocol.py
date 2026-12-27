"""Synthetic protocol and cached greedy checks. The test models use random weights."""
import copy
import unittest

from masslinker_latent.llm.protocol import (
    ARMS, DEFER, messages, permutation, present, select, sft_target, splits)
from masslinker_latent.llm.response_audit import audit_response


def sample(z):
    return dict(qc=dict(
        z_g=z, z_b_ref10_mean=z, joint_a0_ref10=z, track_agreement=(
            "concordant_positive" if z >= 0 else "concordant_negative"),
        margin_band="high" if abs(z) >= .5 else "middle" if abs(z) >= .25 else "low",
        gate_source_ood=False, cross_medium_shift=False, low_coverage=False,
        possible_mz_truncation=False, fullspec_source_ood=True),
        pathways=[["hsa00001", "negative"], ["hsa00002", "positive"]],
        bins=[[4., 4.5, "negative"], [5., 5.5, "positive"]],
        literature=[["12", "biofluid_abstract", "Synthetic example.", "hsa00001"],
                    ["13", "biofluid_abstract", "Synthetic context.", "hsa00001"],
                    ["14", "mechanism_background_only", "Synthetic fixture.", "hsa00002"]])


class TestProtocol(unittest.TestCase):
    def test_fixed_rules(self):
        for v in [.501, .25, .24999, -1e-5, -.25, 0., -2.]:
            x = select(sample(v))
            out = audit_response(sft_target(x), x)
            self.assertTrue(out["all_ok"])
            self.assertEqual(out["tier"] == DEFER, abs(v) < .25)
            self.assertEqual(out["call"], int(v > 0) if v else None)
            self.assertEqual([r[0] for r in x["literature"]], ["12", "14"])

    def test_no_side_channel(self):
        a, b = select(sample(.8)), select(sample(-.4))
        b["pathways"] = [["hsa00003", "positive"]]
        original = copy.deepcopy(a)
        self.assertEqual(messages(present(a, b, "full_swap")), messages(b))
        swapped = present(a, b, "attrib_rag_swap")
        self.assertEqual(swapped["qc"], a["qc"])
        self.assertEqual(swapped["pathways"], b["pathways"])
        self.assertEqual(present(a, b, "zeroed_card"), present(b, a, "zeroed_card"))
        self.assertEqual(present(a, b, "numbers_only_no_rag")["qc"], a["qc"])
        for arm in ARMS[3:]:
            with self.assertRaises(ValueError):
                sft_target(present(a, b, arm))
        self.assertEqual(original, a)
        with self.assertRaises(ValueError):
            select(dict(a, outcome=True))

    def test_partitions_and_permutation(self):
        sites = list(range(8))*4
        p = permutation(sites)
        self.assertEqual(p, permutation(sites))
        self.assertEqual(sorted(p), list(range(len(sites))))
        self.assertTrue(all(i != j and sites[i] == sites[j] for i, j in enumerate(p)))
        seen = []
        for fold in range(1, 4):
            train, test = splits(sites, fold)
            train_sites = {sites[i] for i in train}
            self.assertNotIn(7, train_sites)
            self.assertFalse(train_sites.intersection(sites[j] for j in test))
            self.assertEqual(set(test), {p[j] for j in test})
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(sites))))
        with self.assertRaises(ValueError):
            permutation([0, 1, 1])

    def test_audit_binds_all_interventions(self):
        from masslinker_latent.llm.panel import audit_panel
        records = [select(sample(.8)), select(sample(-.3))]
        donors = [1, 0]
        actual = {arm: {j: ("", 0, False) for j in range(2)} for arm in ARMS}
        for arm in ARMS[:3]:
            for j, x in enumerate(records):
                text = sft_target(present(x, records[donors[j]], arm))
                actual[arm][j] = (text, 100, True)
        def run():
            return audit_panel(records, [0, 0], donors, actual, {"99999"})
        stats, parsed, qc = run()
        self.assertEqual(stats["full_swap"]["same_valid_decision"], 2)
        self.assertEqual(stats["attrib_rag_swap"]["same_valid_decision"], 2)
        self.assertEqual(stats["zeroed_card"]["stats"]["parsed"], 0)
        self.assertEqual(stats["zeroed_card"]["stats"]["n"], 2)
        self.assertEqual(qc["zeroed_card"][0]["joint_a0_ref10"], 0.)
        self.assertEqual(parsed["full_swap"][0]["call"], 0)
        donors[:] = [0, 1]
        with self.assertRaises(ValueError):
            run()
        donors[:] = [1, 0]
        del actual["full_swap"][1]
        with self.assertRaises(ValueError):
            run()

    def test_greedy_matches_native(self):
        try:
            import torch
            from transformers import Qwen3ForCausalLM, Qwen3Config
        except ImportError:
            self.skipTest("optional PyTorch/Transformers Qwen3 runtime")
        from masslinker_latent.llm.greedy import GreedyQwen3
        cfg = Qwen3Config(vocab_size=53, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=16, max_position_embeddings=64)
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(cfg).eval()
        prompts = [[2, 16, 21], [9, 33, 24, 9, 18], [30, 37]]
        engine = GreedyQwen3(model, batch_size=4, capacity=24, prefill=2)
        got = engine.generate(prompts, max_new_tokens=8, eos=())
        with torch.no_grad():
            for p, (row, stop) in zip(prompts, got):
                self.assertFalse(stop)
                reference = p.copy()
                for _ in range(8):
                    logits = model(torch.tensor([reference])).logits[0, -1]
                    reference.append(int(logits.argmax()))
                self.assertEqual(row, reference[len(p):])
        self.assertEqual(engine.generate(prompts, max_new_tokens=8, eos=()), got)
        self.assertEqual(engine.generate(prompts[:1], eos=(got[0][0][0],),
                                         max_new_tokens=8), [([], True)])
