import pytest
import torch

from masslinker_latent.observed_contrast import exchange_observed, nearest_masks, paired_margin


def test_exchange_keeps_fit_positions_and_respects_assays():
    mask = torch.tensor([[1, 0, 1], [1, 1, 1], [0, 0, 1],
                         [0, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    x = torch.arange(36.).reshape(6, 3, 2).requires_grad_()
    y = exchange_observed(x, mask)
    torch.testing.assert_close(y[~mask], x[~mask])
    for off in (0, 3):
        for col in range(3):
            i = torch.where(mask[off:off + 3, col])[0] + off
            torch.testing.assert_close(y[i, col], x[i.roll(-1), col])
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert torch.equal(exchange_observed(x, torch.zeros_like(mask)), x)


def test_negatives_are_local_indices_and_skip_the_positive():
    m = torch.tensor([[1, 0], [0, 1], [1, 0], [1, 1], [1, 1], [0, 0]], dtype=torch.bool)
    ix = nearest_masks(m)
    assert ix.shape == (6, 2)
    assert (ix != torch.arange(3).repeat(2)[:, None]).all()
    assert ix[0, 0] == 1 and ix[3, 0] == 2
    with pytest.raises(ValueError):
        exchange_observed(m.float()[:, :, None], m[:5])


def test_matching_partner_has_lower_loss():
    true = torch.eye(3).repeat(2, 1).requires_grad_()
    swapped = true.detach().roll(1, dims=0)
    good = paired_margin(true, swapped, 0.1)
    assert good < paired_margin(true, true, 0.1)
    good.backward()
    assert torch.isfinite(true.grad).all()
