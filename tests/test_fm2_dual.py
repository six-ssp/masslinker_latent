"""All tensors synthetic, no dependence on raw files, schema or GPUs."""
import numpy as np
import pytest
import torch

from masslinker_latent.fm.evaluation.untargeted import features
from masslinker_latent.fm2.dual import Dual, columns, augment
from masslinker_latent.fm2.frozen import encode
from masslinker_latent.fm2.pretrain import objective, choose
from masslinker_latent.fm2.unlabelled import Pool, nce, schedules, ranks


@pytest.fixture
def example():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    graph = np.zeros((2, 256, 8192), dtype=bool)
    graph[:, np.arange(256), np.arange(256)+20] = True
    graph[:, 0] = graph[:, 1]
    model = Dual(graph, d=32, depth=1, heads=4)
    raw = np.random.default_rng(3).uniform(0, 1e8, size=(8, 8192))
    raw[raw < 2.e7] = 0
    raw[0, :80] = 0
    return raw, model


def test_channels(example):
    area, _ = example
    expected = features(area, np.zeros_like(area))
    values = columns(torch.tensor(np.log1p(area), dtype=torch.float32)).numpy()
    np.testing.assert_allclose(values[:, :, :2], expected[:, :, ::2], atol=1.e-5)
    np.testing.assert_array_equal(values[:, :, 2], area > 0)
    assert not columns(torch.zeros(1, 8192)).any()


def test_hidden_values_cannot_change_unmasked_neighbors(example):
    area, model = example
    log = torch.tensor(np.log1p(area), dtype=torch.float32)
    pol = torch.arange(8) % 2
    hide, paths = model.masks(pol)
    assert torch.equal(paths[:, 0], paths[:, 1])
    assert torch.all(hide.reshape(8, 128, 64).all(2).sum(1) >= 32)
    for j in range(len(hide)):
        assert hide[j, model.bins][model.edges[pol[j], paths[j]].bool().any(0)].all()
    x = model(log.masked_fill(hide, 0), pol)
    other = log.masked_fill(hide, 200)
    assert x.shape == (8, 384, 32)
    assert torch.equal(x, model(other.masked_fill(hide, 0), pol))
    assert not (augment(log)[log == 0] > 0).any()


def test_batch_isolation_and_order(example, tmp_path):
    area, model = example
    signs = 1 - 2*(np.arange(len(area)) % 2)
    path = tmp_path/'output.npy'
    encode(model, area, signs, path, device='cpu', batch=3)
    original = np.load(path)
    encode(model, area[::-1], signs[::-1], path, device='cpu', batch=2)
    assert original.shape == (8, 384*32)
    np.testing.assert_allclose(np.load(path)[::-1], original, rtol=1.e-4, atol=1.e-4)
    with pytest.raises(ValueError):
        encode(model, area, signs*0, path, device='cpu')


def test_same_stratum_nce_excludes_kin():
    g = torch.tensor([0, 0, 0, 1, 1])
    donor = torch.tensor([0, 1, 2, 3, 3])
    a = torch.eye(5)
    score, count = nce(a, a, g, donor)
    assert count == 3
    b = a.clone()
    b[3:] = 100.
    assert torch.allclose(score, nce(a, b, g, donor)[0])
    assert nce(a, a.flip(0), g, donor)[0] > score


def test_training_step(example):
    area, model = example
    records = [dict(study='synthetic', specimen_key=i//2, polarity=('positive','negative')[i%2],
                    omics='assay') for i in range(8)]
    data = Pool(area, records)
    data.prepare('cpu')
    plan = schedules(data, epochs=1, batch=8)
    assert set(map(tuple, plan[0, 0])) == {(i, i+1, 1) for i in range(0, 8, 2)}
    loss, info = objective(model, data, torch.tensor(plan[0, 0]), 'cpu')
    loss.backward()
    assert info.isfinite().all() and info[-1] == 4
    for part in (model.kernels[0], model.path_out, model.reconstruct, model.retrieve[0]):
        assert part.weight.grad.abs().sum() > 0


def test_physical_control():
    pairs = np.array([[0, 3], [1, 4], [2, 5]])
    x = np.vstack((np.eye(3), np.eye(3)))
    assert ranks(pairs, x).mean() == 1
    assert ranks(pairs, np.ones_like(x)).mean() == .5
    assert choose(.2, .1, -.4) == choose(.2, .1, 0)
    assert choose(.2, .1, .1) < choose(.2, .1, 0)


def test_singleton_is_not_counted_as_active():
    from types import SimpleNamespace
    from masslinker_latent.fm2.audit import active_pairs
    pool = SimpleNamespace(group=np.array([0, 1, 0, 1, 2, 3]), person=np.repeat(np.arange(3), 2))
    plan = np.array([[[0, 1, 1], [2, 3, 1], [4, 5, 2]]])
    assert active_pairs(pool, plan) == dict(scheduled=[2, 1], active=[2, 0], exposures=2)


def test_stratified_controls_and_selection_free_inference():
    from masslinker_latent.fm2.audit import paired
    from masslinker_latent.fm2.retrieval import summarize
    scores = np.array([[0., 0., 1.], [1., 1., 0.]])
    sites = [np.array([0]), np.array([1])]
    details = np.array([[.5, 1., 1.], [.5, 1., 1.]])
    result = paired(scores, details, sites, sites)
    assert result["delta_mismatch"] == [.5, .5, .5]
    assert result["delta_initial"] == [0., 0., 0.]
    assert summarize(scores, [1, 1])["summary"][-1] == result["delta_raw"]
    with pytest.raises(ValueError):
        summarize(scores, [1])
