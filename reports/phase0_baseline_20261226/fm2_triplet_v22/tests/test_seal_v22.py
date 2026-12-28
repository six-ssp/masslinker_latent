from reports.phase0_baseline_20261226.fm2_triplet_v22.src import train as t
import pytest


def row(e=1, rank=8., full=.14, head=.13, study=.110):
    return dict(epoch=e, effective_rank=rank, mrr_full=full, mrr_head=head, mrr_full_2319=study)


def test_no_gate_relaxation():
    assert t.eligible(row())
    for r in [row(0), row(rank=7.9999), row(full=.135), row(head=.125), row(study=.109999)]:
        assert not t.eligible(r)
    with pytest.raises(ValueError):
        t.priority(row(0))


def test_no_backfill_and_cutoff():
    ok = [{'best': row(e=i)} for i in (2, 3, 1)]
    fail = [{'best': row(rank=7.99, head=.25)}]
    assert not t.shortlist(fail)
    assert t.shortlist(fail + ok[:1]) == ok[:1]
    assert t.shortlist(fail + ok) == [ok[2], ok[0]]


def test_t4_inherits_without_mutating_t3():
    cfg = vars(t.first()[2])
    a, b = t.followup({'config': cfg})
    assert a.k == 2 and a.margin == .35 and a.mim
    assert b.k == 4 and b.kind == 'nce' and not b.mim
    assert cfg['k'] == 4
