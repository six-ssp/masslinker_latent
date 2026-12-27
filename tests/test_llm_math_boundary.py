"""The 32 arithmetic fixtures are complete, fresh and ready for SFT only."""
from collections import Counter
import json
import unittest

from masslinker_latent.llm.math_boundary import synthetic_cards
from masslinker_latent.llm.protocol import DEFER, WARN, compact, messages, select, sft_target
from masslinker_latent.llm.response_audit import STEP2, STEP3, audit_response


class TestMathBoundary(unittest.TestCase):
    def test_reproducible_with_placeholder_ids_only(self):
        cards = synthetic_cards()
        self.assertEqual(len(cards), 32)
        self.assertEqual(len({compact(x) for x in cards}), 32)
        self.assertEqual(compact(cards), compact(synthetic_cards()))
        for x in cards:
            self.assertEqual(select(x), x)
            self.assertEqual(len(x["pathways"]), 5)
            self.assertEqual(len(x["bins"]), 10)
            self.assertEqual(len({b[0] for b in x["bins"]}), 10)
            for path, _ in x["pathways"]:
                self.assertRegex(path, r"^hsa90[0-9]{3}$")
            for pmid, _, text, path in x["literature"]:
                self.assertRegex(pmid, r"^999900[0-9]{2}$")
                self.assertEqual(text, "Synthetic arithmetic placeholder.")
                self.assertIn(path, {p[0] for p in x["pathways"]})
        cards[0]["pathways"].clear()
        self.assertEqual(len(synthetic_cards()[0]["pathways"]), 5)

    def test_arithmetic_and_training_targets(self):
        states = Counter()
        zero_qc = set()
        for x in synthetic_cards():
            q = x["qc"]
            g, b, a = q["z_g"], q["z_b_ref10_mean"], q["joint_a0_ref10"]
            self.assertEqual((g+b)/2, a)
            self.assertTrue(g and b)
            states[q["margin_band"], (a > 0) - (a < 0)] += 1
            reply = sft_target(x)
            self.assertTrue(audit_response(reply, x)["all_ok"])
            answer = json.loads(reply)
            self.assertEqual(answer[STEP3]["bins"], x["bins"][:2])
            self.assertEqual(answer[STEP3]["pathways"], x["pathways"][:2])
            level = answer[STEP2]["research_tier"]
            self.assertEqual(answer[STEP2]["quantitative_leaning"], "positive_leaning" if
                             a > 0 else "negative_leaning" if a < 0 else "abstain")
            if a == 0:
                self.assertEqual(level, DEFER)
                self.assertEqual(q["track_agreement"], "discordant")
                self.assertEqual(g, -b)
                self.assertIn('"joint_a0_ref10":0.0', messages(x)[1]["content"])
                zero_qc.add(tuple(q[k] for k in WARN))
            elif abs(a) >= .5:
                self.assertEqual(level, DEFER)
                self.assertLess(g*b, 0)
                self.assertEqual(q["track_agreement"], "discordant")
            else:
                self.assertTrue(.25 <= abs(a) <= .49)
                self.assertGreater(g*b, 0)
                self.assertEqual(x["literature"], [])
                self.assertEqual(level, "elevated_signal_concordant" if
                                 a > 0 else "low_signal_concordant")
        self.assertEqual(len(zero_qc), 12)
        self.assertEqual(states, {("low", 0): 12, ("high", 1): 5, ("high", -1): 5,
                                  ("middle", 1): 5, ("middle", -1): 5})
