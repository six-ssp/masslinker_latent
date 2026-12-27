"""Small exhaustive transport problems. All tensors are synthetic and on CPU."""

from itertools import permutations

import pytest
import torch

from masslinker_latent.fm.flow.masked import masked_noise_order


def costs(noise, target, active, ids):
    # Direct pairwise reference with no squared-distance expansion.
    return torch.stack([
        torch.stack([(target[i, active[i]].double() - noise[j, active[i]].double()).square().mean()
                     for j in ids]) for i in ids
    ])


def check_exhaustive(noise, target, active, strata):
    order = masked_noise_order(noise, target, active, strata)
    assert order.device == noise.device and order.dtype == torch.long
    assert order.shape == strata.shape and not order.requires_grad
    idx = torch.arange(len(noise))
    assert torch.equal(order.sort().values, idx)
    assert torch.equal(strata[order], strata)
    used = active.any(1)
    assert torch.equal(order[~used], idx[~used])
    for group in strata[used].unique():
        ids = idx[used & (strata == group)].tolist()
        c = costs(noise.detach(), target.detach(), active, ids)
        row = torch.arange(len(ids))
        best = min(float(c[row, list(p)].sum()) for p in permutations(range(len(ids))))
        actual = float(c[row, [ids.index(int(order[i])) for i in ids]].sum())
        assert actual == pytest.approx(best, abs=1e-12, rel=1e-12)
    return order


@pytest.mark.parametrize("n", [3, 4, 5])
def test_minimum_matches_all_permutations_with_unequal_masks(n):
    gen = torch.Generator().manual_seed(1900 + n)
    for _ in range(5):
        # Preserve non-contiguous layouts and unequal numbers of scored windows.
        x, z = torch.randn((2, n, 2, 7), generator=gen).transpose(-1, -2)
        active = torch.rand((7, n), generator=gen).T < .5
        active[:, 0] = True
        active[0, 1:] = False
        active[-1] = True
        group = torch.zeros(n, dtype=torch.long)
        check_exhaustive(x, z, active, group)


def test_masked_noise_norm_changes_assignment():
    noise = torch.tensor([[[100., 0.], [1., 0.]], [[1., 0.], [100., 0.]], [[0., 0.], [0., 0.]]])
    target = torch.tensor([[[1., 0.], [0., 0.]], [[0., 0.], [1., 0.]], [[0., 0.], [0., 0.]]])
    active = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool)
    order = check_exhaustive(noise, target, active, torch.zeros(3, dtype=torch.long))
    assert order.tolist() == [1, 0, 2]
    # Even after per-row normalization the dot product alone favors the identity.
    dots = (target * active[..., None]).flatten(1) @ noise.flatten(1).T
    dots /= 2 * active.sum(1)[:, None]
    choices = list(permutations(range(3)))
    dot_winner = max(choices, key=lambda p: float(dots[torch.arange(3), list(p)].sum()))
    assert dot_winner == (0, 1, 2)


def test_each_recipient_gets_equal_weight_despite_different_window_counts():
    noise = torch.tensor([[[0., 0.], [0., 0.]], [[2., 0.], [1., 0.]], [[50., 0.], [50., 0.]]])
    target = noise.clone()
    target[1].zero_()
    active = torch.tensor([[1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    order = check_exhaustive(noise, target, active, torch.zeros(3, dtype=torch.long))
    assert order.tolist() == [0, 1, 2]
    # Unnormalized sums prefer swapping the first two rows (4 < 5).
    squared = (target - noise[order]).square()[active].sum()
    swapped = (target - noise[[1, 0, 2]]).square()[active].sum()
    assert swapped < squared


def test_strata_missing_rows_and_unscored_target_changes():
    gen = torch.Generator().manual_seed(107)
    strata = torch.tensor([2**60, 2**60+1, -3, 2**60, 2**60+1, -3, 2**60, 2**60+1, 2**60])
    active = torch.rand((len(strata), 5), generator=gen) < .5
    active[:, 0] = True
    active[[3, 5]] = False
    noise, target = torch.randn((2, len(strata), 5, 2), generator=gen)
    a, b = noise.clone(), target.clone()
    order = check_exhaustive(noise.requires_grad_(), target.requires_grad_(), active, strata)
    assert torch.equal(noise, a) and torch.equal(target, b)
    for change in (float("nan"), float("inf"), -9.e18):
        changed = target.masked_fill(~active[..., None], change)
        assert torch.equal(order, masked_noise_order(noise, changed, active, strata))
    noise = noise.detach().masked_fill(~active.any(1)[:, None, None], float("nan"))
    assert torch.equal(order, masked_noise_order(noise, target, active, strata))


def test_inactive_identity_and_nonfinite_on_scored_edges():
    noise = torch.randn(4, 4, 2)
    target = torch.randn_like(noise)
    group = torch.tensor([0, 0, 0, 1])
    active = torch.zeros(4, 4, dtype=torch.bool)
    nan = torch.full_like(noise, float("nan"))
    assert torch.equal(masked_noise_order(nan, nan, active, group), torch.arange(4))
    active.fill_diagonal_(True)
    # Row 1 can donate at window 0 despite not using it for its own target.
    bad = noise.clone()
    bad[1, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        masked_noise_order(bad, target, active, group)
    # Row 3 is in a different stratum, so its window 0 can never be scored.
    unused = noise.clone()
    unused[3, 0] = float("nan")
    assert torch.equal(masked_noise_order(unused, target, active, group),
                       masked_noise_order(noise, target, active, group))
    for poison in (float("inf"), float("-inf"), float("nan")):
        bad = target.clone()
        bad[3, 3, 0] = poison
        with pytest.raises(ValueError, match="nonfinite"):
            masked_noise_order(noise, bad, active, group)


def test_bad_inputs():
    z = torch.ones(4, 3, 2)
    m = torch.ones(4, 3, dtype=torch.bool)
    s = torch.arange(4)
    for args in [(z, z[:3], m, s), (z, z, m.T, s), (z, z, m, s[:, None]),
                 (z[..., :1], z[..., :1], m, s), (z, z.double(), m, s),
                 (z.half(), z, m, s), (z, z, m.float(), s), (z, z, m, s.int()),
                 (None, z, m, s), (z[:, 0], z[:, 0], m, s)]:
        with pytest.raises(ValueError):
            masked_noise_order(*args)
