"""The post-decision runner must not turn a missing model into a disease evaluation."""
import json
import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import v2_branch_b as b


def test_flow_mrr_contrast():
    x = np.eye(5)
    wrong = np.roll(np.arange(len(x)), 1)
    path = [x[wrong], x]
    gain, control = b.rr_deltas(path, x, wrong)
    assert np.allclose(gain, control)
    assert np.all(gain > 0)
    gain, _ = b.rr_deltas([x, x], x, wrong)
    assert not gain.any()


def test_require_pinned_failure(tmp_path, monkeypatch):
    top, decision = tmp_path/'top.json', tmp_path/'decision.json'
    top.write_text('{"entries":[]}')
    monkeypatch.setattr(b, 'PRIVATE', tmp_path)
    monkeypatch.setattr(b, 'audit', lambda: (json.loads(top.read_text()), []))
    row = dict(top=b.sha(top), branch='B', promoted=[], evaluated=0)
    decision.write_text(json.dumps(row))
    assert b.authenticate(b.sha(decision)) == {'entries': []}
    for patch in [dict(branch='A'), dict(promoted=['x']), dict(evaluated=1), dict(top='other')]:
        decision.write_text(json.dumps(dict(row, **patch)))
        with pytest.raises(ValueError):
            b.authenticate(b.sha(decision))
    with pytest.raises(ValueError):
        b.authenticate('changed')
