"""No disease data needed to exercise the masked member loss."""
import pytest
import torch

from masslinker_latent.fm.batches import Objective
from masslinker_latent.fm.members.direct import direct_step
from masslinker_latent.fm.members.objective import MemberPretraining, member_step
from masslinker_latent.fm.members.supervision import WindowDecoder


def fixture():
    torch.manual_seed(753)
    graph = torch.eye(256, dtype=torch.bool)
    graph[0, 1] = True
    graph[2, 1] = True
    model = MemberPretraining([f"hsa{i:05d}" for i in range(256)], graph, 16, 1)
    model.encoder.state.weight.requires_grad_(False).zero_()
    decoder = WindowDecoder(model.encoder.members, width=16)
    measured = torch.ones(4, 256, dtype=torch.bool)
    measured[1, 1] = False
    eligible = measured.clone()
    eligible[2] = False
    targets = torch.zeros(4, 256, 2)
    targets[0, 0, :] = 2
    targets[0, 1, 0] = 4
    targets[1, 0, :] = 3
    targets[0, 2, :] = 5
    x = torch.zeros(4, 256, 9)
    x[:, 0, 8] = 1
    bank = dict(x=x, measured=measured, keep=measured.clone(), target=targets,
                values=torch.randn(4, 256, 2), eligible=eligible, z=torch.rand_like(x),
                train=torch.tensor([True, True, True, False]), y=torch.ones(4, 6),
                assay=torch.zeros(4, dtype=torch.long), source=torch.arange(4),
                excl=torch.arange(4))
    return model, decoder, bank


def test_count_each_removed_member_once_then_average_active_spectra():
    model, decoder, bank = fixture()
    i = torch.arange(3)
    args = bank, i, i, torch.arange(256), 71, Objective(mask=1)
    loss, d = direct_step(model, decoder, *args)
    _, old = member_step(model, *args)
    assert d["active"] == 2 and d["masked_targets"] == 3 / 768
    # First row: (4 + 8) / 2. Second: 9. Third has no eligible members.
    assert d["zero"] == 7.5
    for k in ("physiology", "cross", "invariance"):
        torch.testing.assert_close(d[k], old[k], atol=0, rtol=0)
    torch.testing.assert_close(loss, d["deviation"] + .15 * d["invariance"] + .06 * d["physiology"])
    loss.backward()
    assert model.deviation.weight.grad is None and model.encoder.state.weight.grad is None
    assert model.encoder.project.weight.grad.abs().sum() > 0
    assert decoder.filter.grad[:2].abs().sum() > 0
    assert not decoder.filter.grad[2:].any()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoder.parameters())


def test_masked_reconstruction_depends_only_on_visible_anchor():
    model, decoder, bank = fixture()
    i = torch.arange(3)
    bank["keep"][:, :2] = False
    args = model, decoder, bank, i, i, torch.arange(256), 71
    a = direct_step(*args, Objective(mask=1))[0]
    bank["values"][:, :2] = float("nan")
    bank["x"][..., :8] = bank["z"][:] = float("nan")
    b = direct_step(*args, Objective(mask=1))[0]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    bank["values"][:, :2] = 1.
    _, stats = direct_step(*args, Objective(mask=0))
    assert stats["deviation"] == stats["zero"] == stats["active"] == 0


def test_reject_ineligible_and_cross_partition_supervision():
    model, decoder, bank = fixture()
    i = torch.arange(3)

    def run(j):
        return direct_step(model, decoder, bank, i, j, torch.arange(256), 71)

    for j in (i + 1, i.roll(1), i - 1):
        with pytest.raises(ValueError):
            run(j)
    bank["eligible"][1, 1] = True
    with pytest.raises(ValueError, match="invalid target"):
        run(i)
    bank["eligible"][1, 1] = False
    bank["target"][1, 1] = 1
    with pytest.raises(ValueError, match="nonzero fill"):
        run(i)
    decoder.eval()
    with pytest.raises(ValueError, match="mode"):
        run(i)
