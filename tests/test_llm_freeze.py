import json

import pytest

from masslinker_latent.llm.freeze import populations, training_pairs
from masslinker_latent.llm.freeze_audit import audit_streams
from masslinker_latent.llm.math_boundary import synthetic_cards
from masslinker_latent.llm.protocol import ARMS, permutation, sft_target


def test_no_test_access_during_encoding():
    sites = [i for i, n in enumerate([151, 63, 40, 17, 255, 138, 29, 101]) for _ in range(n)]
    sites[:693] = reversed(sites[:693])

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, **kw):
            return [0]

        def encode(self, text, **kw):
            return [1]

    for fold, n in enumerate([439, 421, 526, 693], start=1):
        train, test = populations(sites, fold)
        assert len(train) == n and not set(train) & set(test)
        assert not set(sites[i] for i in train) & {7, *(sites[i] for i in test)}
        rows = [None] * 794
        for i in train:
            rows[i] = synthetic_cards()[0]
        pairs = training_pairs(Tokenizer(), rows, sites, fold)
        assert pairs == [([0], [1, 2])] * (n + 32)
    sites[-1], sites[1] = sites[1], sites[-1]
    with pytest.raises(ValueError):
        populations(sites, 4)


def test_guard_cannot_repair_a_false_release():
    records = synthetic_cards()[12:16]
    sites = [0, 0, 7, 7]
    donors = permutation(sites)
    streams = {a: {i: ("{}", 1, True) for i in (2, 3)} for a in ARMS}
    text = sft_target(records[2])
    obj = json.loads(text)
    step = obj["step2_quantitative_stratification"]
    step["research_tier"] = "elevated_signal_concordant"
    step["quantitative_leaning"] = "positive_leaning"
    streams["real_card"][2] = json.dumps(obj), 100, True
    streams["real_card"][3] = sft_target(records[3]), 100, True
    s, raw, kept, _ = audit_streams(records, sites, donors, [2, 3], streams, ["000"])
    audit = s["real_card"]["audit"]
    assert audit["retained"] == audit["defer_retained"] == 1
    assert audit["raw_improper"] == 1 and audit["verified_improper"] == 0
    assert raw["real_card"][0]["score"] is not None
    assert kept["real_card"][0]["score"] is None
    with pytest.raises(ValueError):
        audit_streams(records, sites, donors, [2], streams, ["000"])
