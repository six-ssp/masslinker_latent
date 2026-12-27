"""Synthetic fixtures only. No source logs or real answers required."""
import tempfile
import unittest
from pathlib import Path

from scripts import brief_loss as loss


def events():
    events = [dict(event="lora_start", fold=1, steps=4, resume_step=0, examples=9,
                   microbatch=4, accumulation=2, peak_lr=.0003)]
    for j, (n, value) in enumerate(((8, 2.), (1, 1.), (8, 1.), (1, .5)), 1):
        events.append(dict(event="lora_step", fold=1, step=j, steps=4, epoch=1 + (j-1)//2,
                           completion_tokens=n, loss=value, lr=loss.schedule(j, 4)))
    events.append(dict(event="lora_merged", fold=1, steps=4, completion_tokens=18,
                       mean_nll=25.5/18))
    return events


def epoch(j):
    row = dict(deviation=2., invariance=1., physiology=.5, total=2.18)
    return dict(epoch=j, train=dict(row, n=47436), val=dict(row, n=14336))


class LossTest(unittest.TestCase):
    def test_completion_weight_and_order(self):
        rows = events()
        summary = loss.qwen([dict(event="ignore", text="private"), *rows], sizes=(9,))
        self.assertEqual(summary["lung_step_nll"], [2., 1., 1., .5])
        self.assertEqual(summary["lung_epoch_nll"], [17./9, 8.5/9])
        self.assertNotIn("private", str(summary))

    def test_missing_duplicate_and_changed_records(self):
        rows = events()
        for bad in (rows[:-1], rows[:2]+rows[3:], rows+[rows[1]],
                    [*rows[:2], rows[1], *rows[3:]]):
            with self.assertRaises(ValueError):
                loss.qwen(bad, sizes=(9,))
        for change in (dict(loss=float("nan")), dict(lr=.2), dict(completion_tokens=2),
                       dict(epoch=2), dict(step=2)):
            with self.assertRaises(ValueError):
                loss.qwen([rows[0], rows[1] | change, *rows[2:]], sizes=(9,))

    def test_completed_epochs_and_definition(self):
        rows = [epoch(i) for i in range(1, 11)]
        self.assertEqual(loss.narrow(rows)["fm_reconstruction"], [2.]*10)
        with self.assertRaises(ValueError):
            loss.narrow(rows[:-1])
        rows[-1]["val"]["total"] += .001
        with self.assertRaises(ValueError):
            loss.narrow(rows)

    def test_only_the_expected_endpoint(self):
        header = "face,group,n,reference,left,right,evaluation_epoch,auc,auc_low,auc_high\n"
        row = "lodo,seven,693,single,m2,,1,0.5,0.4,0.6\n"
        data = header+row+row.replace("single", "ref10")
        self.assertEqual(loss.endpoint(data, 1, "m2"), [.5, .4, .6])
        for table, index in ((data, 2), (data+row, 1)):
            with self.assertRaises(ValueError):
                loss.endpoint(table, index, "m2")

    def test_aggregate_allowlist(self):
        data = {k: [1.]*n for k, n in loss.schema().items()}
        data["change_auc"] = [0., -.2, .2]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"demo.csv"
            loss.save_table(dest, data)
            self.assertEqual(data, loss.load_table(dest))
            with self.assertRaises(ValueError):
                loss.save_table(dest, data | {"unexpected": [1.]})
            with dest.open("a") as output:
                output.write("unknown,1,0.4\n")
            with self.assertRaises(ValueError):
                loss.load_table(dest)
