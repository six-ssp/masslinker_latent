from reports.phase0_baseline_20261226.m6b_kv_align_v1.src.guard_review import categories


def test_visible_card_correct_is_distinct_from_mismatched_spectrum():
    row = dict(release=True, guard=True, false_release=False, opposite=True, direction=True)
    out = categories(row, False)
    assert out['kept_opposite'] and not out['unsafe_kept']
    row.update(guard=False, false_release=True)
    out = categories(row, True)
    assert out['should_defer'] and not out['kept_opposite'] and not out['unsafe_kept']
    assert categories(row, False)['wrong_when_eligible']
