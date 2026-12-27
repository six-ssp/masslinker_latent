"""Synthetic CPU checks for the unlabelled fallback readouts."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import v2_physics_readout as readout
from masslinker_latent.fm2.unlabelled import physical_rr


class Toy(torch.nn.Module):
    def forward(self, x, sign):
        return x.reshape(len(x), 258, 2)


def fixture():
    rng = torch.Generator().manual_seed(908)
    n = 14
    tp = np.tile([1, 0], n // 2)
    study = np.arange(n) // 8
    train = SimpleNamespace(n=n, log=torch.rand(n, 516, generator=rng),
                            sign=torch.tensor(tp), pol=tp, study=study,
                            person=np.arange(n) // 2, group=2*study+tp,
                            cross=np.arange(n).reshape(-1, 2))
    # The two polarities have identical pathways, scrambled physical bands.
    a = torch.rand(9, 516, generator=rng)
    b = a.clone()
    b[:, 512:] = a[:, 512:].roll(1, 0)
    pairs = np.column_stack((np.arange(9), np.arange(9) + 9))
    vp = 1 - np.arange(18) // 9
    val_study = np.tile(np.arange(9) // 5, 2)
    val = SimpleNamespace(n=18, log=torch.cat((a, b)),
                          sign=torch.tensor(vp), pol=vp,
                          study=val_study, group=2*val_study+vp,
                          person=np.tile(np.arange(9), 2),
                          retrieval=[pairs[:5], pairs[5:]])
    return train, val


def test_train_only_dual_equals_primal_pca_even_with_shifted_queries():
    train, val = fixture()
    # A new offset makes accidental validation centering in PCA observable.
    x, q = train.log.double(), val.log.double() + 17
    actual, explained = readout._train_pca(x, q, 6)
    _, s, vh = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    gold = (q - x.mean(0)) @ vh[:6].T
    # Principal direction signs are arbitrary.
    torch.testing.assert_close(actual @ actual.T, gold @ gold.T)
    torch.testing.assert_close(explained, s[:6].square() / s.square().sum())
    with pytest.raises(ValueError, match='infeasible'):
        readout._train_pca(x, q, len(x))


def test_frozen_decomposition_matches_original_ranks_and_train_energies():
    train, val = fixture()
    before = train.log.clone(), val.log.clone()
    result = readout.diagnose(Toy(), train, val, ks=(3, 6))
    json.dumps(result, allow_nan=False)
    assert result['val_pairs'] == 9 and result['train_n'] == train.n
    rows = result['rows']
    assert set(rows) == {'full', 'bands', 'pathways', 'pca3', 'pca6', 'raw', 'raw_full'}
    assert rows['pathways']['mrr_full'] == 1.
    assert rows['pathways']['donor_gap'] > 0.
    assert rows['bands']['mrr_full'] < 1.
    rr = physical_rr(val, val.log.numpy())
    assert rows['full']['mrr_full'] == pytest.approx(rr.mean())
    assert rows['full']['mrr_full_group1'] == pytest.approx(rr[5:].mean())
    raw = readout._intensity(train)
    def energy(z):
        return float(((z - z.mean(0)) ** 2).sum(1).mean())
    e, f = energy(raw), energy(train.log)
    assert result['train_energy'] == pytest.approx(dict(raw=e, full=f))
    query = torch.cat((readout._intensity(val) / np.sqrt(e), val.log / np.sqrt(f)), 1)
    assert rows['raw_full']['mrr_full'] == pytest.approx(physical_rr(val, query.numpy()).mean())
    for row in rows.values():
        r = row['ridge']
        assert r['train_pairs'] == 7 and r['val_pairs'] == 9 and r['alpha'] == 1.
        for key in ('r2', 'r2_wrong', 'mrr', 'mrr_wrong'):
            for direction in ('pos_to_neg', 'neg_to_pos'):
                sectors = r[direction]['by_study']
                assert r[direction][key] == pytest.approx(
                    (sectors['group0'][key] * 5 + sectors['group1'][key] * 4) / 9)
            assert r['mean'][key] == pytest.approx(
                (r['pos_to_neg'][key] + r['neg_to_pos'][key]) / 2)
    assert torch.equal(before[0], train.log) and torch.equal(before[1], val.log)


def test_rejects_shared_partition_or_cross_person_positives():
    train, val = fixture()
    with pytest.raises(ValueError, match='separate'):
        readout.diagnose(Toy(), train, train, ks=(3, 6))
    val.person[-1] = 50
    with pytest.raises(ValueError, match='invalid paired'):
        readout.diagnose(Toy(), train, val, ks=(3, 6))


def test_physical_dual_matches_fixed_primal_ridge_for_both_directions():
    train, val = fixture()
    inputs = [(train.log[:, :3].double(), val.log[:, :3].double()),
              (train.log[:, 3:8].double(), val.log[:, 3:8].double())]
    target = train.log[:, 9:14].double()
    def residual(vectors, indices, group):
        block = vectors[indices].clone()
        for g in np.unique(group[indices]):
            mask = group[indices] == g
            block[mask] -= block[mask].mean(0)
        return block
    for j in (0, 1):
        fit = train.cross[:, ::-1].copy() if j else train.cross
        q = np.concatenate(val.retrieval)[:, j]
        pred, sy = readout._ridge_predict(inputs, target, train, val, fit, q)
        source, query = [], []
        for x, y in inputs:
            h = residual(x, fit[:, 0], train.group)
            scale = (2 * h.square().sum(1).mean()).sqrt()
            source.append(h / scale)
            query.append(residual(y, q, val.group) / scale)
        a, b = torch.cat(source, 1), torch.cat(query, 1)
        labels = residual(target, fit[:, 1], train.group)
        norm = labels.square().sum(1).mean().sqrt()
        beta = torch.linalg.solve(a.T @ a + torch.eye(8), a.T @ (labels / norm))
        torch.testing.assert_close(sy, norm)
        torch.testing.assert_close(pred, b @ beta)


def test_physical_ridge_identity_and_mismatched_donor_control():
    train, val = fixture()
    # Match polarities exactly in a single coordinate in both train and val.
    rng = torch.Generator().manual_seed(128)
    def basis(n):
        return torch.randn(n, 3, generator=rng).double()
    a = basis(7).repeat_interleave(2, 0)
    b = basis(9).repeat(2, 1)
    out = readout._ridge([(a, b)], a, b, train, val)
    assert out['mean']['r2'] > out['mean']['r2_wrong']
    assert out['mean']['mrr'] > out['mean']['mrr_wrong']
    assert out['pos_to_neg'] == out['neg_to_pos']
    assert out == readout._ridge([(a, b)], a, b, train, val)
    train.cross[0] = [0, 3]
    with pytest.raises(ValueError, match='invalid training'):
        readout._ridge([(a, b)], a, b, train, val)
