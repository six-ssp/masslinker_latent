"""Synthetic fixtures only. Never import the CUDA engine or open a real study."""
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from masslinker_latent.llm.math_boundary import synthetic_cards
from masslinker_latent.llm.protocol import ARMS, permutation, present, sft_target
from scripts import m5_spain_qwen as phase


def keys(n):
    return [f"{i:064x}" for i in range(n)]


def fake_answer(source):
    # sft_target deliberately rejects empty evidence. Test-only stubs are
    # removed again from the empty controls, never sent to a real model.
    known = synthetic_cards()[0]
    obj = json.loads(sft_target(dict(source, bins=known["bins"], pathways=known["pathways"])))
    step = obj["step3_dual_track_and_literature"]
    step.update(bins=source["bins"][:2], pathways=source["pathways"][:2])
    return json.dumps(obj), 120, True


def controls(records):
    donors = permutation([0]*len(records))
    return donors, {a: {i: fake_answer(present(records[i], records[d], a))
                         for i, d in enumerate(donors)} for a in ARMS}


def test_five_controls_denominators_and_recipient_order():
    records = synthetic_cards()[:4] + synthetic_cards()[-4:]
    n = len(records)
    donors, streams = controls(records)
    decisions, report = phase.audit(keys(n), records, donors, streams, {phase.PMID})
    assert len(decisions) == 5*n
    for arm in ARMS:
        selected = [v for v in decisions if v["arm"] == arm]
        assert [v["key"] for v in selected] == keys(n)
        assert all(v["verified"] and v["call"] == v["verified_call"] for v in selected)
        assert report[arm]["stats"]["all_ok"] == n
        assert report[arm]["audit"]["forbidden_output"] == 0
        for i, v in enumerate(selected):
            if arm == "zeroed_card":
                assert v["score"] == 0 and v["call"] is None
                assert not v["accepted"] and v["leaning"] == "abstain"
            else:
                index = donors[i] if arm == "full_swap" else i
                assert abs(v["score"]-records[index]["qc"]["joint_a0_ref10"]) < .001
    with pytest.raises(ValueError):
        phase.audit(keys(n), records, donors, streams, {"123"})
    del streams[ARMS[1]][1]
    with pytest.raises(ValueError):
        phase.audit(keys(n), records, donors, streams, {phase.PMID})


def test_invention_or_no_eos_has_no_verified_score():
    records = synthetic_cards()[-4:]
    donors, streams = controls(records)
    stream = streams["real_card"]
    altered = json.loads(stream[0][0])
    altered["step3_dual_track_and_literature"]["literature"] = [[phase.PMID, "biofluid_abstract"]]
    stream[0] = json.dumps(altered), 121, True
    stream[1] = stream[1][0], 384, False
    stream[2] = "{", 1, True
    rows, counts = phase.audit(keys(4), records, donors, streams, {phase.PMID})
    assert rows[0]["score"] is not None and rows[2]["score"] is None
    assert all(not x["verified"] and x["verified_score"] is None
               and x["verified_call"] is None for x in rows[:3])
    assert counts["real_card"]["audit"]["forbidden_output"] == 1
    assert counts["real_card"]["stats"]["pmid_invented"] == 1
    assert counts["real_card"]["reasons"]["unfinished"] == 1


def test_mock_checkpoint_is_bound_to_prompt(tmp_path):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert [m["role"] for m in messages] == ["system", "user"]
            assert set(json.loads(messages[-1]["content"])) == {"qc", "bins", "pathways", "literature"}
            assert kwargs == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
            return [50, len(messages[-1]["content"])]

        def decode(self, tokens, **kw):
            return "test"

    class Stub:
        def generate(self, batch, *, max_new_tokens):
            assert max_new_tokens == 384
            return [([1], True)] * len(batch)

    tok = Tokenizer()
    items = list(phase.prompts(synthetic_cards()[:10], permutation([0]*10), tok))
    assert len(items) == 50
    streams, files = phase.run_batches(tmp_path, "plan", items, tok, Stub())
    assert len(files) == 2 and all(len(x) == 10 for x in streams.values())
    assert phase.run_batches(tmp_path, "plan", items, tok, None) == (streams, files)
    with pytest.raises(ValueError):
        phase.run_batches(tmp_path, "edited", items, tok, None)
    path = tmp_path/next(iter(files))
    with pytest.raises(ValueError):
        phase.publish(path, "{}")


def test_pinned_card_identity_and_scores(tmp_path):
    lock = phase.publish(tmp_path/"input_lock.json", "{}")
    n = 20
    x = np.arange(n)/10
    np.savez(tmp_path/"POLAR.npz", keys=keys(n), z_g=x, z_b_ref10=x, a0_ref10=x)
    cards = []
    for i in range(n):
        q = dict(track1_pathway_gate=dict(z_g=x[i]), track2_fullspec_intensity=dict(
            z_b_ref10_mean=x[i]), joint_a0=dict(score_ref10=x[i]))
        cards.append(dict(card_id=phase.card_key(lock, i, 0), quantitative_summary=q,
                          acquisition=dict(medium="serum", polarity="positive")))

    def seal():
        (tmp_path/"cards.jsonl").write_text("\n".join(map(phase.canonical, cards))+"\n")
        files = {p: phase.digest(tmp_path/p) for p in ("cards.jsonl", "input_lock.json", "POLAR.npz")}
        (tmp_path/"receipt.json").write_text(json.dumps(dict(files=files)))
        return phase.digest(tmp_path/"receipt.json")

    approved = seal()
    assert phase.panel(tmp_path, approved)[0] == keys(n)
    cards.reverse()
    changed = seal()
    with pytest.raises(ValueError, match="SHA-256"):
        phase.panel(tmp_path, approved)
    with pytest.raises(ValueError, match="order"):
        phase.panel(tmp_path, changed)
    cards.reverse()
    cards[0]["quantitative_summary"]["joint_a0"]["score_ref10"] = 99.0
    with pytest.raises(ValueError, match="scores"):
        phase.panel(tmp_path, seal())


def test_adapter_manifest_cannot_be_replaced(tmp_path):
    folder = tmp_path/"m4_freeze_v1/release_qwen"
    folder.mkdir(parents=True)
    (folder/"manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        phase.release(tmp_path)


def test_blocked_reference_before_prompt(tmp_path, monkeypatch):
    # Simulate a valid envelope around a corrupt reference. No real KB.
    bad = {"literature": [{"pmid": phase.PMID}]}
    envelopes = {"denied.json": {"pins": {"kegg": "kegg-pin"}},
                 "verified.json": {"code": "initial", "hashes": keys(21), "file": "same-bytes"},
                 "plan.json": {"inputs": {
                     "reports/phase0_baseline_20261226/m4_qwen_v1/input/postcheck.json": phase.POSTCHECK,
                     "masslinker_latent/llm/evidence_input.py": "released"}},
                 "postcheck.json": dict(code="released", rows=794, safe="same-bytes",
                                        verified=phase.REVIEW, postcheck="checked"),
                 "kegg.json": {}, "mapping.json": {"1": {}}}
    monkeypatch.setattr(phase, "load", lambda path, _: envelopes[path.name])
    monkeypatch.setattr(phase, "pin", lambda path, _: path)
    monkeypatch.setattr(phase, "validate_card", lambda *args: 1)
    rag = SimpleNamespace(_policy=SimpleNamespace(pmids={phase.PMID}), _buckets={})
    monkeypatch.setattr(phase, "open_guarded", lambda *args: nullcontext(rag))
    with pytest.raises(ValueError, match="blocked paper"):
        phase.evidence(tmp_path, [bad])
    rag._policy.pmids.clear()
    with pytest.raises(ValueError, match="exclusion failure"):
        phase.evidence(tmp_path, [bad])
    envelopes["postcheck.json"]["safe"] = "changed"
    with pytest.raises(ValueError, match="unverified projection revision"):
        phase.evidence(tmp_path, [bad])
