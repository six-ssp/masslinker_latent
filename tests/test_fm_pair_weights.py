import numpy as np
import pytest
import torch

from masslinker_latent.fm.flow.observations import observation_error
from masslinker_latent.fm.members.differences import difference_error
from masslinker_latent.fm.members.pair_weights import (
    paired_epoch_weights, study_weights, weighted_pair_loss,
)


def test_study_weights():
    counts = np.array([[10, 0, 0], [10, 0, 0], [2, 2, 0], [0, 0, 0]])
    weights = study_weights(counts)
    assert weights[2] == 0
    assert weights[1] / weights[0] == pytest.approx(np.sqrt(5))
    assert 2.5 * weights[0] + .5 * weights[1] == pytest.approx(3)
    assert study_weights([[1, 999]])[0] == 3
    assert not study_weights([[0, 0]]).any()
    with pytest.raises(ValueError):
        study_weights([[3, -1]])


def test_schedule_uses_only_training_and_groups_polarities():
    bank = dict(train=torch.arange(10) < 8, assay=torch.tensor([0, 0, 1, 1, 2, 2, 2, 2, 0, 0]),
                measured=torch.ones(10, 9, dtype=torch.bool),
                source=torch.arange(10), excl=torch.arange(10))
    bank["measured"][6, 0] = False
    batches = [(row, row) for row in torch.arange(8).split(2)]
    w = paired_epoch_weights(bank, batches, 100)
    assert w[:6].sum().item() == pytest.approx(6.)
    assert w[4] / w[2] == pytest.approx(np.sqrt(2))
    assert not w[6:].any()
    bank["measured"][8:] = False
    bank["assay"][8:] = 10**8
    assert torch.equal(w, paired_epoch_weights(bank, batches, 100))
    for bad in (batches[:-1], batches * 2, batches + [(torch.tensor([8, 9]), None)]):
        with pytest.raises(ValueError):
            paired_epoch_weights(bank, bad, 100)


def test_unit_weights_replay_delta_loss_and_gradients():
    pred = torch.randn(6, 3, 2, generator=torch.Generator().manual_seed(456),
                       dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 1, 1]], dtype=torch.bool).repeat_interleave(2, 0)
    y = torch.ones_like(pred).masked_fill(~mask[..., None], torch.nan)
    ref = .5 * (observation_error(pred, y, mask) + difference_error(pred, y, mask))
    w = torch.ones(6)
    result = weighted_pair_loss(pred, y, mask, w)
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(torch.autograd.grad(result, pred)[0], torch.autograd.grad(ref, pred)[0])
    torch.testing.assert_close(weighted_pair_loss(pred, y, mask, w * 2), 2 * ref)
    w[1] = 2
    with pytest.raises(ValueError):
        weighted_pair_loss(pred, y, mask, w)
