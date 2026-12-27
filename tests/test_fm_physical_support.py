import numpy as np
import pytest

from masslinker_latent.fm.evaluation.physical import PhysicalFeatures
from masslinker_latent.fm.evaluation.physical_support import physical_support


def dictionary(n):
    graph = np.zeros((256, n), bool)
    graph[np.arange(256), np.arange(256) % n] = True
    mz = np.arange(n) + 100.
    return graph, np.column_stack((mz - .01, mz + .01))


def test_zero_contrast_is_not_missing():
    graph, bounds = dictionary(4)
    graph[0, 1] = True
    model = PhysicalFeatures(graph, bounds)
    x = np.zeros((3, 4, 5), dtype=np.float32)
    keep = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=bool)
    x[~keep] = np.nan
    x[..., 2:] = np.inf
    z = model(x, keep)["P_A_256"]
    support = physical_support(model, x, keep)
    assert not z.any() and support.dtype == np.bool_ and support.shape == (3, 256)
    assert not support[0, 0] and support[0, 4] and support[0, 1]
    assert not support[1:].any()
    x[0, 1, 1] = .5
    assert not physical_support(model, x, keep).any()


def test_agrees_with_independent_positive_member_probes():
    # Give every member of a chosen pathway area 1 and every nonmember
    # area 0. Geometry stays fixed and signed area contrasts cannot cancel.
    graph, bounds = dictionary(9)
    graph[::3, :2] = True
    bounds[:3] = [[100., 101.], [100.5, 102.], [101.5, 102.7]]
    rng = np.random.default_rng(912)
    perm = rng.permutation(9)
    graph = graph[:, perm]
    model = PhysicalFeatures(graph, bounds[perm])
    x = rng.random((10, 9, 2))
    measured = rng.random((10, 9)) > .3
    support = physical_support(model, x, measured)
    z = model(x, measured)["P_A_256"]
    assert not z[~support].any()
    for group in np.unique(graph, axis=0):
        paths = (graph == group).all(axis=1)
        probe = x.copy()
        probe[..., 0] = group
        local = model(probe, measured)["P_A_256"]
        np.testing.assert_array_equal(local[:, paths, 0] > 0, support[:, paths])
    np.testing.assert_array_equal(physical_support(model, x[:1], measured[:1]), support[:1])


def test_cap_precedes_exclusions_and_masking_precedes_search():
    graph, bounds = dictionary(35)
    half = np.arange(1, 35) * .001
    bounds[1:] = np.column_stack((101. - half, 101. + half))
    graph[0, 3:] = True
    model = PhysicalFeatures(graph, bounds)
    x = np.zeros((2, 35, 2))
    keep = np.ones((2, 35), bool)
    keep[1, -1] = False
    support = physical_support(model, x, keep)
    assert not support[0, 0] and support[1, 0]


def test_empty_batch_and_input_validation():
    model = PhysicalFeatures(*dictionary(5))
    x = np.zeros((2, 5, 2))
    m = np.ones((2, 5), bool)
    assert physical_support(model, x[:0], m[:0]).shape == (0, 256)
    for values, keep in [(x, m[:, :2]), (x, m.astype(int)), (x[..., :1], m),
                         (x.astype(int), m), (x + np.nan, m), (x - .1, m), (x + 2., m)]:
        with pytest.raises(ValueError):
            physical_support(model, values, keep)
