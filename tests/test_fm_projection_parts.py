import pytest
import torch
from torch import nn

from masslinker_latent.fm.evaluation.projection_parts import projection_parts


def test_partition_is_linear_and_preserves_member_order():
    gen = torch.Generator().manual_seed(893)
    x = torch.randn(4, 256, 3, 5, generator=gen, dtype=torch.double)
    p = nn.Linear(15, 128, bias=False).double()
    with torch.no_grad():
        p.weight.normal_(generator=gen)
    orig = x.clone()
    result = projection_parts(p, x.requires_grad_())
    assert torch.equal(x, orig)
    assert all(not v.requires_grad for v in result)
    w = p.weight.view(128, 3, 5)
    for part, cols in [(result.core, slice(None, 2)), (result.auxiliary, slice(2, None))]:
        expected = torch.einsum("bpmc,dmc->bpd", x[..., cols], w[..., cols])
        torch.testing.assert_close(part, expected)
    torch.testing.assert_close(result.mixed, result.core + result.auxiliary)
    torch.testing.assert_close(result.mixed, p(x.flatten(2)))
    assert result.concatenated.shape == (4, 256, 256)
    a, b = result.concatenated.chunk(2, -1)
    assert torch.equal(a, result.core) and torch.equal(b, result.auxiliary)
    assert torch.equal(result.half_each, torch.cat([a[..., :64], b[..., 64:]], -1))


def test_block_diagonal_gram_and_zero_path():
    x = torch.zeros(2, 256, 1, 5)
    x[0, 3, 0, 0] = 2.
    x[1, 3, 0, 4] = 3.
    p = nn.Linear(5, 4, bias=False)
    with torch.no_grad():
        p.weight.fill_(1.)
    z = projection_parts(p, x)
    assert all(not v[:, :3].any() and not v[:, 4:].any() for v in z)
    assert (z.mixed[0] * z.mixed[1]).sum() == 24
    assert (z.concatenated[0] * z.concatenated[1]).sum() == 0
    assert (z.half_each[0] * z.half_each[1]).sum() == 0


def test_malformed_or_nonfinite_input():
    x = torch.ones(2, 256, 2, 5)
    p = nn.Linear(10, 4, bias=False)
    for bad in (x[:0], x[:, :255], x[..., :2], x.long(), x * float("nan")):
        with pytest.raises(ValueError):
            projection_parts(p, bad)
    for wrong in (nn.Linear(10, 4), nn.Linear(10, 3, bias=False),
                  nn.Linear(15, 4, bias=False), nn.Identity(), nn.Linear(10, 4, bias=False).double()):
        with pytest.raises(ValueError):
            projection_parts(wrong, x)
    with torch.no_grad():
        p.weight[0, 0] = float("inf")
    with pytest.raises(ValueError):
        projection_parts(p, x)
