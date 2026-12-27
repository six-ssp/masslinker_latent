"""Synthetic checks for signal handling and anonymized development parity."""
import numpy as np
import pytest

from masslinker_latent.fm.evaluation.dev_replay import (
    PROTON_MASS, compare_development, evidence_scope, waters_function1_seconds,
)


def test_waters_retention_time_round_trip():
    t = 1.23456789
    expected = round(float(np.float32(t)) * 60., 8)
    assert expected != round(t * 60., 8)
    assert waters_function1_seconds(t, "UO:0000031") == expected
    assert waters_function1_seconds(t * 60., "UO:0000010") == expected
    with pytest.raises(ValueError):
        waters_function1_seconds(t, "unknown")
    with pytest.raises(ValueError):
        waters_function1_seconds(np.nan, "UO:0000010")


def test_declared_method_range_counts_only_fully_contained_windows():
    mz = np.array([[49., 50.], [50., 51.], [60., 61.], [99., 100.], [99., 101.]])
    valid = np.array([True, True, False, True, True])
    mass = mz - PROTON_MASS
    unknown = evidence_scope(mass, valid)
    np.testing.assert_array_equal(unknown, valid)
    assert not np.shares_memory(unknown, valid)
    np.testing.assert_array_equal(evidence_scope(mass, valid, (50, 100)),
                                  [False, True, False, True, False])
    with pytest.raises(ValueError):
        evidence_scope(mass, valid, (100, 50))
    with pytest.raises(ValueError):
        evidence_scope(mass, valid.astype(int))


def synthetic(delta=0.):
    g = np.array([0., 1., -1.]) + delta
    return {k: (g, b, .5 * (g + b))
            for k, b in zip(("single", "ref5", "ref10"),
                            (np.zeros(3), np.ones(3) * .25, np.ones(3) * .5))}


def test_aggregate_errors_and_near_zero_flip():
    report = compare_development(synthetic(), synthetic(1e-8))
    assert report["rows"] == 3 and report["passed"]
    assert report["max_abs"]["ref10"]["A0"] == pytest.approx(5e-9)
    change = compare_development(synthetic(), synthetic(-1e-8))
    assert change["sign_changes"] == {"single": 1, "ref5": 0, "ref10": 0}
    assert not change["passed"]
    assert not compare_development(synthetic(), synthetic(.1))["passed"]


def test_reject_missing_vectors_changed_gate_or_formula():
    v = synthetic()
    del v["ref5"]
    with pytest.raises(ValueError):
        compare_development(synthetic(), v)
    v["ref5"] = synthetic(.1)["ref5"]
    with pytest.raises(ValueError):
        compare_development(synthetic(), v)
    v = synthetic()
    v["ref10"][2][1] = np.nan
    with pytest.raises(ValueError):
        compare_development(synthetic(), v)
    v["ref10"][2][1] = 123.
    with pytest.raises(ValueError):
        compare_development(synthetic(), v)
