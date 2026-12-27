"""Synthetic checks for aggregate-only historical summaries."""
import unittest
import numpy as np

from scripts.brief_history import from_totals, matrices, matrix, metrics


class HistoricalSummaries(unittest.TestCase):
    def test_orientation_and_zero(self):
        y = [1, 1, 0, 0, 0, 0]
        result = matrix(y, [0., -.1, -.3, .4, .2, .5])
        self.assertEqual(result, dict(tn=1, fp=3, fn=1, tp=1))
        self.assertEqual(from_totals(2, 4, 2, 4/6, .375), result)

    def test_exact_recovery(self):
        for n in range(2, 10):
            for positive in range(1, n):
                negative = n-positive
                for tp in range(positive+1):
                    for tn in range(negative+1):
                        result = from_totals(positive, negative, tp+tn, (tp+negative-tn)/n,
                                             .5*(tp/positive + tn/negative))
                        self.assertEqual(result, dict(tn=tn, fp=negative-tn, fn=positive-tp, tp=tp))

    def test_refuse_inconsistent(self):
        for data in ((2, 2, 3, .5, .75), (3, 1, 2, .251, .5), (1, 1, 2, .5, .75)):
            with self.assertRaises(ValueError):
                from_totals(*data)
        with self.assertRaises(ValueError):
            matrix([1], [np.nan])

    def test_agreement_not_absolute_margin_alone(self):
        y = np.array([0, 1, 0, 1])
        gate = np.array([-.5, 0., -4., .3])
        bins = np.array([-.5, 1., 1., .3])
        cm = matrices(y, gate, bins, -bins)
        self.assertEqual(cm["agree50"], dict(tn=1, fp=0, fn=0, tp=1))
        self.assertEqual(cm["agree"]["tp"], 2)
        self.assertEqual(cm["all"]["tn"], 2)
        self.assertEqual(cm["full"]["fp"], 1)

    def test_interval_conversion_does_not_rescale(self):
        external = dict(auc=.8, acc=.7, ba=.65, ci={k: [.5, .95] for k in ("auc", "acc", "ba")})
        local = dict(auc=".8", acc=".7", balanced_acc=".65")
        for k in list(local):
            local[k+"_low"], local[k+"_high"] = ".5", ".95"
        self.assertEqual(metrics(local), metrics(external, True))
        self.assertEqual(metrics(local)["ba"], .65)
