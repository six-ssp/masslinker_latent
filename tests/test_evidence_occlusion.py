"""Synthetic checks against the original single-spectrum readout."""

import numpy as np
import pytest

from masslinker_latent.evidence import occlusion
from masslinker_latent.evidence.occlusion import pathway_occlusion
from masslinker_latent.fm.evaluation import frozen_scores


def _fold(dtype=np.float64):
    rng = np.random.default_rng(9201)
    # Uneven studies, label counts and an auxiliary source. Width 11 puts
    # a pathway across the boundary of two 2048-column Gram blocks.
    train = rng.normal(.3, 1., (12, 256, 11)).astype(dtype)
    query = rng.normal(.2, 1., (3, 256, 11)).astype(dtype)
    args = dict(labels=[0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1],
                study=np.repeat([1, 2, 3], [3, 4, 5]), primary=7,
                train_groups=np.arange(12), query_groups=[12, 13, 14])
    w = np.repeat([.175 / 2, .175, .175, .175 / 3, .15 / 3, .15 / 2], [2, 1, 1, 3, 3, 2])
    center = (w @ train.astype(np.float64).reshape(12, -1)).reshape(256, -1)
    return train, query, args, center


@pytest.mark.parametrize("mode", ["zero", "mean"])
def test_one_query_one_pathway_direct_replacement(mode):
    train, query, args, center = _fold()
    args["query_groups"] = [12]
    query = query[:1]
    changed = query.copy()
    changed[0, 186] = center[186] if mode == "mean" else 0.
    old = frozen_scores(train, query, **args)
    new = frozen_scores(train, changed, **args)
    result = pathway_occlusion(train, query, **args)
    np.testing.assert_allclose(result["scores"], old, atol=1e-13)
    np.testing.assert_allclose(result[mode][:, 186], old - new, atol=1e-13)


def test_all_pathways_against_brute_force(monkeypatch):
    train, query, args, center = _fold(np.float32)
    train.setflags(write=False)
    query.setflags(write=False)
    solves = []
    solve = occlusion.solve

    def count(*a, **kw):
        solves.append(1)
        return solve(*a, **kw)

    monkeypatch.setattr(occlusion, "solve", count)
    result = pathway_occlusion(train, query, **args)
    assert len(solves) == 1
    assert set(result) == {"scores", "zero", "mean"}
    old = frozen_scores(train, query, **args)
    np.testing.assert_allclose(result["scores"], old, atol=1e-13)
    for mode, row_values in (("zero", np.zeros_like(center)), ("mean", center)):
        assert result[mode].shape == (3, 256)
        for i, q in enumerate(query):
            for start in range(0, 256, 16):
                paths = np.arange(start, start + 16)
                changed = np.repeat(q[None].astype(np.float64), len(paths), axis=0)
                changed[np.arange(len(paths)), paths] = row_values[paths]
                # Repeated acquisitions within query are allowed.
                keys = np.repeat(args["query_groups"][i], len(paths))
                new = frozen_scores(train, changed, **dict(args, query_groups=keys))
                np.testing.assert_allclose(result[mode][i, paths], old[i] - new,
                                           atol=1e-12, rtol=1e-11)


def test_cutoff_after_removing_dominant_row_and_zero_norm():
    train = np.zeros((4, 256, 1))
    train[:, 3, 0] = [-1., 1., -1., 1.]
    query = np.zeros_like(train)
    query[:, 3, 0] = np.sqrt(1e-13) * np.array([0., .99, 1., 1.01])
    query[:, 8, 0] = 1e9
    args = dict(labels=[0, 1, 0, 1], study=[1] * 4, primary=4,
                train_groups=np.arange(4), query_groups=np.arange(4, 8))
    result = pathway_occlusion(train, query, **args)
    query[:, 8] = 0.
    new = frozen_scores(train, query, **args)
    np.testing.assert_allclose(new, [0., 0., 0., 1.], atol=1e-14)
    for mode in ("zero", "mean"):
        np.testing.assert_allclose(result[mode][:, 8], result["scores"] - new, atol=1e-14)
        np.testing.assert_array_equal(result[mode][:, 7], 0.)


def test_nonzero_center_gram_roundoff_at_cutoff(monkeypatch):
    # The analytical residual norm and the reference Gram subtraction can
    # land on opposite sides of the cutoff. Do not refit even in this case.
    train = np.zeros((4, 256, 1))
    train[:, 3, 0] = [-1., 1., -1., 1.]
    train[:, 6, 0] = 1.
    query = np.zeros((6, 256, 1))
    query[:, 3, 0] = np.sqrt(2e-13) * np.array([.99, .999999, 1., 1.000001, 1.01, 1.5])
    query[:, 6, 0] = 1.
    query[:, 8, 0] = 1.
    args = dict(labels=[0, 1, 0, 1], study=[1] * 4, primary=4,
                train_groups=np.arange(4), query_groups=np.arange(4, 10))
    solves = []
    solve = occlusion.solve

    def count(*a, **kw):
        solves.append(1)
        return solve(*a, **kw)

    monkeypatch.setattr(occlusion, "solve", count)
    result = pathway_occlusion(train, query, **args)
    assert len(solves) == 1
    query[:, 8] = 0.
    new = frozen_scores(train, query, **args)
    for mode in ("zero", "mean"):
        np.testing.assert_allclose(result[mode][:, 8], result["scores"] - new, atol=1e-12)


def test_floor_and_nonzero_center():
    # Class-conditional mean difference is deliberately small. With labels
    # balanced in both signs except for a single reversal, fitted SD < .2.
    train = np.full((40, 256, 1), 2.)
    train[:, 7, 0] += np.repeat([-1., 1.], 20)
    args = dict(labels=[0] * 11 + [1] * 9 + [0] * 9 + [1] * 11,
                study=[1] * 40, primary=40,
                train_groups=np.arange(40), query_groups=[40, 41])
    query = train[[0, -1]].copy()
    result = pathway_occlusion(train, query, **args)
    np.testing.assert_allclose(result["scores"], [-.5 / 1.025, .5 / 1.025], atol=1e-11)
    for mode, replacement in (("zero", 0.), ("mean", 2.)):
        changed = query.copy()
        changed[:, 7] = replacement
        new = frozen_scores(train, changed, **args)
        np.testing.assert_allclose(result[mode][:, 7], result["scores"] - new, atol=1e-11)


def test_constants_and_invalid_inputs():
    train = np.ones((4, 256, 1))
    query = train[:1].copy()
    args = dict(labels=[0, 1, 0, 1], study=[1, 1, 2, 2], primary=4,
                train_groups=[0, 1, 2, 3], query_groups=[4])
    for x in pathway_occlusion(train, query, **args).values():
        np.testing.assert_allclose(x, 0., atol=1e-14)
    # Even different acquisitions must not share a group across the split.
    with pytest.raises(ValueError, match="overlap"):
        pathway_occlusion(train, 2 * query, **dict(args, query_groups=["2"]))
    with pytest.raises(ValueError, match="classes"):
        pathway_occlusion(train, query, **dict(args, labels=[1, 1, 0, 1]))
    with pytest.raises(ValueError, match="floating"):
        pathway_occlusion(train, query[:, :-1], **args)
    with pytest.raises(ValueError, match="floating"):
        pathway_occlusion(train.astype(int), query, **args)
    query[:, 1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        pathway_occlusion(train, query, **args)
