import numpy as np
import pytest

from masslinker_latent.fm.members.targets import member_deviations


def inputs():
    first = np.array([1., 3., 4., 5., 6., 7., 8., 9., 10.])
    x = np.zeros((len(first), 2, 2))
    x[:, 0, 0] = first
    x[:, 1] = np.nan
    observed = np.zeros(x.shape[:2], dtype=bool)
    observed[:, 0] = True
    assay = np.array([0] * 5 + [3] * 4)
    exclusion = np.array([10, 10, 13, 14, 17, 20, 21, 22, 23])
    return x, observed, assay, exclusion, assay == 0


def test_exclude_whole_group_and_equal_votes():
    x, obs, assay, excl, train = inputs()
    orig = x.copy()
    target, valid, scale = member_deviations(x, obs, assay, excl, train)
    # Both first rows see only 4, 5 and 6. The third sees 2, 5 and 6.
    truth = np.array([-4, -2, 4 - 13 / 3, 5 - 12 / 3, 6 - 11 / 3])
    np.testing.assert_allclose(scale, [np.sqrt(np.mean(truth ** 2)), .025])
    np.testing.assert_allclose(target[:5, 0, 0], truth / scale[0])
    np.testing.assert_allclose(target[5, 0, 0], -2 / scale[0])
    assert target.dtype == np.float32 and np.array_equal(valid, obs)
    assert not target[~valid].any()
    np.testing.assert_array_equal(x, orig)
    x[~train, 0] *= 1000
    y, _, new_scale = member_deviations(x, obs, assay, excl, train)
    np.testing.assert_array_equal(scale, new_scale)
    np.testing.assert_array_equal(y[train], target[train])
    assert y[~train].min() == -5 and y[~train].max() == 5


def test_polarity_and_minimum_independent_groups():
    x, obs, assay, excl, train = inputs()
    assay[-1] = 2
    y, valid, _ = member_deviations(x, obs, assay, excl, train)
    assert not valid[~train].any() and not y[~train].any()
    obs[4, 0] = False
    with pytest.raises(ValueError, match="eligible"):
        member_deviations(x, obs, assay, excl, train)


def test_reject_untrusted_groups_or_nonfinite_values():
    x, obs, assay, excl, train = inputs()
    for which in (assay, excl):
        orig = which[-1]
        which[-1] = which[0] + 1 if which is assay else which[0]
        with pytest.raises(ValueError, match="crosses"):
            member_deviations(x, obs, assay, excl, train)
        which[-1] = orig
    obs[0, 1] = True
    with pytest.raises(ValueError, match="nonfinite"):
        member_deviations(x, obs, assay, excl, train)
