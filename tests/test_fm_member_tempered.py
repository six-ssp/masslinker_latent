import pytest
import torch

from masslinker_latent.fm.batches import Objective
from masslinker_latent.fm.members.direct import direct_step
from masslinker_latent.fm.members.objective import MemberPretraining
from masslinker_latent.fm.members.supervision import WindowDecoder
from masslinker_latent.fm.members.tempered import epoch_weights, tempered_step


def case():
    torch.manual_seed(21)
    graph = torch.eye(256, dtype=torch.bool)
    graph[0, 1] = True
    net = MemberPretraining([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    head = WindowDecoder(net.encoder.members, 16)
    x = torch.zeros(7, 256, 9)
    x[:, 0, 8] = 1
    measured = torch.ones(7, 256, dtype=torch.bool)
    valid = measured.clone()
    valid[5, :2] = False
    y = torch.randn(7, 256, 2)
    y[~valid] = 0
    bank = dict(values=torch.randn_like(y), x=x, measured=measured, keep=measured,
                train=torch.tensor([True] * 6 + [False]), target=y, eligible=valid,
                source=torch.arange(7), excl=torch.arange(7), y=torch.ones(7, 6),
                assay=torch.tensor([0, 1, 0, 1, 2, 2, 4]))
    pairs = [(u, u) for u in (torch.arange(3), torch.arange(3, 6))]
    return net, head, bank, pairs, torch.arange(256), Objective(mask=1)


def test_train_only_global_weights_and_shared_windows():
    net, head, bank, pairs, reps, obj = case()
    args = net.encoder.members, bank, pairs, reps, 99, obj
    w, n = epoch_weights(*args)
    assert n.tolist() == [2, 2, 2, 2, 2, 0, 0]
    torch.testing.assert_close(w, w.new_tensor([5 / 6] * 4 + [5 / 3, 0, 0]))
    bank["x"][-1] = float("nan")
    bank["eligible"][-1] = False
    bank["target"][:] = float("nan")
    assert torch.equal(w, epoch_weights(*args)[0])
    for bad in (pairs[:1], pairs * 2, pairs + [(torch.tensor([6]),) * 2]):
        with pytest.raises(ValueError):
            epoch_weights(net.encoder.members, bank, bad, reps, 99, obj)


def test_manual_objective_and_gradients_for_both_batches():
    net, head, bank, pairs, reps, obj = case()
    w, n = epoch_weights(net.encoder.members, bank, pairs, reps, 99, obj)
    for j, (u, v) in enumerate(pairs):
        args = net, head, bank, u, v, reps, 99 + j
        loss, stats = tempered_step(*args, w, n, obj)
        raw, base = direct_step(*args, obj)
        assert not head._forward_hooks
        for k in ("invariance", "zero", "physiology", "active", "masked_targets", "cross"):
            assert torch.equal(stats[k], base[k])
        # Reference computed independently for each active anchor.
        actual = 0.
        for row in u[n[u] > 0]:
            i = row.view(1)
            one, _ = direct_step(net, head, bank, i, i, reps, 99 + j,
                                 Objective(inv=0, phys=0, mask=1))
            actual = actual + w[row].float() * one
        actual = actual / int(base["active"])
        torch.testing.assert_close(stats["deviation"], actual)
        params = (net.encoder.project.weight, head.filter)
        got = torch.autograd.grad(loss, params)
        # Independently differentiate the unmodified auxiliary tasks.
        captured = []
        handle = head.register_forward_hook(lambda _, __, z: captured.append(z))
        aux, _ = direct_step(*args, obj)
        handle.remove()
        e = (captured[0][:, :2] - bank["target"][u, :2]).square().mean((1, 2))
        reference = actual + aux - e[n[u] > 0].mean()
        torch.testing.assert_close(loss, reference)
        expected = torch.autograd.grad(reference, params)
        for a, b in zip(got, expected):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)
        unit, _ = tempered_step(*args, (n > 0).float(), n, obj)
        assert torch.equal(unit, raw)


def test_stale_counts_bad_weights_and_validation_refused():
    net, head, bank, pairs, reps, obj = case()
    w, n = epoch_weights(net.encoder.members, bank, pairs, reps, 99, obj)
    args = net, head, bank, *pairs[0], reps, 99
    for a, b in [(w, n + 1), (w * float("nan"), n), (-w, n), (w, n.float())]:
        with pytest.raises(ValueError):
            tempered_step(*args, a, b, obj)
    with pytest.raises(ValueError):
        tempered_step(net, head, bank, *pairs[0], reps, 99, w, n, Objective(mask=0))
    with pytest.raises(ValueError):
        tempered_step(net, head, bank, pairs[0][0], pairs[1][1], reps, 99, w, n, obj)
    assert not head._forward_hooks
    net.eval()
    head.eval()
    with pytest.raises(ValueError, match="validation"):
        tempered_step(*args, w, n, obj)
