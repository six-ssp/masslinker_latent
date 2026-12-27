import pytest
import torch

from masslinker_latent.fm.flow.observations import ObservationHead
from masslinker_latent.fm.members.balanced import balanced_step
from masslinker_latent.fm.members.differences import paired_step
from masslinker_latent.fm.members.pair_weights import paired_epoch_weights
from masslinker_latent.fm.members.profiles import ProfilePretraining


def test_balanced_training_parity_and_mask_isolation():
    torch.manual_seed(587)
    g = torch.eye(256, dtype=torch.bool)
    net = ProfilePretraining([f"hsa{i:05d}" for i in range(256)], g, 16, 1)
    head = ObservationHead(g, 16)
    mask = torch.rand(8, 256) > .1
    bank = dict(values=torch.randn(8, 256, 5), x=torch.rand(8, 256, 9),
                z=torch.rand(8, 256, 9), y=torch.ones(8, 6), measured=mask,
                keep=mask & (torch.rand(8, 256) > .25), train=torch.arange(8) < 6,
                assay=torch.zeros(8, dtype=torch.long), source=torch.arange(8),
                excl=torch.arange(8))
    u = torch.arange(6)
    args = (net, head, bank, u, u, torch.arange(256), 111)
    w = paired_epoch_weights(bank, [(u, u)], 111)
    expected, stats = paired_step(*args, mode="delta")
    value, tab = balanced_step(*args, w)
    torch.testing.assert_close(expected, value)
    for k in ("core", "deviation", "geometry", "auxiliary", "difference", "power"):
        torch.testing.assert_close(tab[k], stats[k])
    params = list(p for p in [*net.parameters(), *head.parameters()] if p.requires_grad)
    for x, y in zip(torch.autograd.grad(expected, params, allow_unused=True),
                    torch.autograd.grad(value, params, allow_unused=True)):
        torch.testing.assert_close(x, y)
    bank["values"][~mask] = torch.nan
    double, _ = balanced_step(*args, 2 * w)
    torch.testing.assert_close(double, tab["core"] + .2 * tab["auxiliary"])
    with pytest.raises(ValueError):
        balanced_step(*args, w * 0)
    bank["excl"].zero_()
    empty, record = balanced_step(*args, w * 0)
    torch.testing.assert_close(empty, record["core"])
    net.eval()
    with pytest.raises(ValueError):
        balanced_step(*args, w)
