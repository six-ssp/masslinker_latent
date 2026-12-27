"""Synthetic labels only."""
import unittest

from masslinker_latent.llm.clinical_audit import clinical_summary, chance_envelope
from masslinker_latent.llm.response_audit import DEFER


def record(a, accepted=True):
    return dict(call=a, score=float(a) if a is not None else None, accepted=accepted,
                tier="low_signal_concordant" if accepted else DEFER)


Q = dict(track_agreement="concordant_negative", margin_band="high")
EMPTY = dict(track_agreement="discordant", margin_band="low")


class TestClinicalAudit(unittest.TestCase):
    def test_no_filling_malformed(self):
        m = clinical_summary([1, 1], [0, 1], [record(0), record(None, False)], [Q, Q])
        self.assertEqual(m["all"]["acc"], 1.)
        self.assertIsNone(m["all"]["ba"])
        self.assertEqual(m["all"]["correct_fraction"], .5)
        self.assertEqual(m["all"]["calls"], 1)
        self.assertEqual(m["decisions"]["requested_but_not_accepted"], 1)

    def test_all_abstain(self):
        rows = [dict(record(None, False), score=0.)]*4
        m = clinical_summary([1]*4, [0, 1, 0, 0], rows, [EMPTY]*4)
        self.assertIsNone(m["all"]["acc"])
        self.assertEqual(m["all"]["auc"], .5)
        self.assertEqual(m["numeric"]["ba"], .5)
        self.assertEqual(m["numeric"]["acc"], .25)
        self.assertEqual(m["accepted"]["calls"], 0)

    def test_agreement_and_accepted(self):
        rows = [record(0), record(1), record(1), record(0, False)]
        m = clinical_summary([0, 0, 1, 1], [0, 1, 0, 1], rows, [Q, Q, EMPTY, Q])
        self.assertEqual(m["accepted"]["calls"], 3)
        self.assertEqual(m["accepted_eligible"]["calls"], 2)
        self.assertEqual(m["accepted"]["ba_n"], 2)
        self.assertEqual(m["decisions"]["improperly_accepted"], 1)
        self.assertEqual(m["all"]["ba"], .5)
        self.assertEqual(m["all"]["auc"], .5)
        with self.assertRaises(ValueError):
            clinical_summary([1, 1], [0], rows, [Q]*4)

    def test_chance_range_preserves_site_and_ties(self):
        rows = [dict(record(0), score=.2)]*4 + [dict(record(1), score=.9)]*3
        args = ([0]*4+[1]*3, [0, 0, 0, 1, 1, 1, 0], rows)
        ref = chance_envelope(*args, draws=60)
        self.assertEqual(ref, chance_envelope(*args, draws=60))
        self.assertEqual(ref["auc"], [.5]*3)
        self.assertEqual(ref["ba"], [.5]*3)
        self.assertEqual(ref["acc"], [5/7]*3)

    def test_chance_no_calls(self):
        out = chance_envelope([0, 0], [1, 0], [record(None, False)]*2)
        self.assertIsNone(out["ba"])
        self.assertIsNone(out["auc"])
