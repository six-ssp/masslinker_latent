"""Synthetic checks only. No archived spectrum, metadata or document required."""
import copy
import json
import unittest

import numpy as np

from masslinker_latent.evidence import card_v2 as cards
from masslinker_latent.evidence.audit_v2 import selective_audit, stability


class EmptyIndex:
    def __init__(self):
        self.calls = []

    def retrieve(self, ids, medium):
        self.calls.append((list(ids), medium))
        return []

    def verify(self, ids, medium, hits):
        if hits != self.retrieve(ids, medium):
            raise ValueError("forged hit")
        return len(hits)


class TestCard(unittest.TestCase):
    def setUp(self):
        self.rag = EmptyIndex()
        self.catalog = [
            dict(accession=f"hsa{i:05d}", official_name=f"route {i}", pathway_index=i,
                 class_parts=["Human Diseases" if i == 3 else "Metabolism", "example"],
                 description="synthetic" if i % 2 else None)
            for i in range(256)
        ]
        self.maps = {"negative": {"800": ["hsa00000"]}, "positive": {"800": ["hsa00001"]}}
        self.inputs = dict(key=cards.card_key("a"*64, 0, 1), medium="serum", polarity="negative",
                           z_g=0., single=-1., ref5=[.5]*20, ref10=[1., -1.]*10,
                           observed=100, supported=20, count=50, mz_left=100., mz_right=500.,
                           source_checks=dict(gate_source_ratios=[.8, 1.1],
                                              fullspec_source_ratio=.6, low_bin_count=False,
                                              short_span=False, cross_medium_shift=True),
                           deltas=[-.5, .3, -.1, -.6, .3, .2]+[0.]*250,
                           bin_effects={t: [(800+i, float(i-10), bool(i)) for i in range(10)]
                                        for t in ("single", "ref10")},
                           catalog=self.catalog, mappings=self.maps, rag=self.rag)
        self.card = cards.build_card(**self.inputs)

    def validate(self, card):
        return cards.validate_card(card, self.catalog, self.maps, self.rag)

    def test_roundtrip(self):
        data = cards.canonical(self.card)
        self.assertEqual(data, cards.canonical(cards.build_card(**self.inputs)))
        self.assertEqual(self.validate(json.loads(data)), 0)
        self.assertNotEqual(cards.card_key("a"*64, 0, 2), self.card["card_id"])

    def test_statistics_and_thresholds(self):
        q = self.card["quantitative_summary"]
        self.assertEqual(q["track2_fullspec_intensity"]["z_b_ref10_sd"], 1.)
        self.assertEqual(q["track_agreement"], "concordant_positive")
        self.assertEqual(q["margin_band"], "low")
        self.assertEqual(q["states"]["ref5"]["margin_band"], "middle")
        self.assertEqual(q["states"]["single"]["margin_band"], "high")
        self.assertEqual(q["states"]["single"]["track_agreement"], "discordant")
        self.assertTrue(q["qc_and_scope_flags"]["gate_source_ood"])

    def test_no_disease_or_direction_to_lookup(self):
        self.assertEqual(self.rag.calls, [(["hsa00000", "hsa00001", "hsa00004", "hsa00005"], "serum")])
        cards.build_card(**{**self.inputs, "z_g": -5., "ref10": [-10.]*20,
                            "deltas": [-x for x in self.inputs["deltas"]]})
        self.assertEqual(*self.rag.calls)
        rows = self.card["attributions"]["track1_pathways"]
        self.assertEqual([r["pathway_index"] for r in rows], [3, 0, 1, 4, 5])
        self.assertEqual(rows[1]["description"], "")

    def test_no_zero_padding(self):
        self.inputs["deltas"] = [0.]*256
        self.inputs["deltas"][3] = .1
        obj = cards.build_card(**self.inputs)
        self.validate(obj)
        self.assertEqual(len(self.rag.calls), 1)
        self.assertEqual(len(obj["attributions"]["track1_pathways"]), 1)
        self.assertTrue(obj["quantitative_summary"]["qc_and_scope_flags"]["limited_supported_pathways"])

    def test_polarity_and_absent_bin(self):
        a, b = self.card["attributions"]["track2_fullspec"]["single"][:2]
        self.assertFalse(a["query_bin_observed"])
        self.assertEqual(a["candidate_kegg_pathways"], ["hsa00000"])
        self.assertEqual((a["mz_left"], a["mz_right"]), (400., 400.5))
        self.assertEqual(b["region"], "unannotated_fullspec_region")
        self.assertTrue(b["within_400_1200"])

    def test_reject_tampered_json(self):
        changes = [
            ("label", 1),
            ("quantitative_summary/joint_a0/score_ref10", 3.),
            ("quantitative_summary/qc_and_scope_flags/research_use_only", False),
            ("quantitative_summary/qc_and_scope_flags/forbid_individual_diagnosis", False),
            ("quantitative_summary/states/ref5/margin_band", "low"),
            ("quantitative_summary/source_checks/diagnosis", "forged"),
            ("quantitative_summary/track2_fullspec_intensity/z_b_ref5_sd", -1.),
            ("attributions/track1_pathways/0/official_name", "forged"),
            ("attributions/track1_pathways/0/annotation_only", False),
            ("attributions/track2_fullspec/ref10/0/candidate_kegg_pathways", []),
            ("attributions/track2_fullspec/ref10/0/contrib_zb", 0.),
            ("literature", [{"pmid": "1"}]),
        ]
        for path, value in changes:
            obj = copy.deepcopy(self.card)
            sub = obj
            *parts, key = path.split("/")
            for part in parts:
                sub = sub[int(part) if part.isnumeric() else part]
            sub[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.validate(obj)

    def test_require_complete_inputs(self):
        for field, bad in (("ref10", [.5]*19), ("z_g", float("nan")), ("observed", 1829),
                           ("medium", "blood"), ("deltas", [0.]*255)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cards.build_card(**{**self.inputs, field: bad})


class TestPostLockAudit(unittest.TestCase):
    def test_no_cross_study_pairs(self):
        g = np.array([[1., 2., -2., -1.]])
        a = selective_audit([0, 1, 0, 1], [1, 1, 2, 2], g, g)
        self.assertEqual(a["agree"]["auc"], 1.)
        self.assertEqual(a["agree"]["acc"], .5)
        self.assertIsNone(a["conflict"]["auc"])

    def test_single_class_subsets(self):
        a = selective_audit([0, 1, 0], [0, 0, 1], [[0., 0., -1.]], [[0., 0., -1.]])
        self.assertEqual(a["all"]["valid"], 2)
        self.assertEqual(a["all"]["calls"], 3)
        self.assertEqual(a["all"]["auc"], .5)
        self.assertEqual(a["all"]["acc"], 2/3)
        self.assertIsNone(a["high"]["ba"])
        self.assertEqual(a["high"]["acc"], 1.)

    def test_card_vs_draw(self):
        b = np.array([[[2., -2.], [-3., 3.]]])
        args = ([0, 1], [0, 0], [[0., 0.]])
        self.assertEqual(selective_audit(*args, b)["all"]["acc"], .5)
        self.assertEqual(selective_audit(*args, b.mean(1))["all"]["acc"], 1.)
        with self.assertRaises(ValueError):
            selective_audit(*args, [[float("inf"), 1.]])

    def test_shared_denominator(self):
        r = stability([[{"a": 1., "b": 1.}]*4 + [{"a": -1., "c": 2.}]])
        self.assertEqual(r["pairs"], 10)
        self.assertEqual(r["shared"], 16)
        self.assertEqual(r["signed"], .75)
        self.assertEqual(r["all5_items"], 1)
        self.assertFalse(r["any5_signed"])
        with self.assertRaises(ValueError):
            stability([[{}]*4])
