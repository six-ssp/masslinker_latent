import pytest
import torch
from torch.nn import functional as F

from masslinker_latent.fm.evaluation.pathway_angles import angle_exchange


def test_exchange_separates_length_and_direction():
    a = torch.zeros(1, 4, 256, 1)
    a[0, [0, 2], :2, 0] = torch.tensor([[3., 4.], [3., 4.]])
    b = a.clone()
    b[0, 0, :2, 0] = torch.tensor([4., 3.])
    b[0, 2, :2, 0] = torch.tensor([4., -3.])
    c, missing = angle_exchange(a, b)
    torch.testing.assert_close(c, c.new_tensor([[1., .28, -.28, 1.]]))
    assert not missing.any()
    b.zero_()
    c, missing = angle_exchange(a, b)
    assert c[0, 0] == 1. and not c[:, 1:].any()
    assert missing[0, 2] == 1. and not missing[:, [0, 1, 3]].any()


def test_exchange_matches_whole_cosines_and_handles_sparse_rows():
    torch.manual_seed(813)
    a, b = (torch.randn(3, 4, 256, w) for w in (7, 13))
    a[:, :, :101] = 0.
    b[:, :, 228:] = 0.
    c, missing = angle_exchange(a, b)
    for i, data in enumerate((a, b)):
        u, v = (data[:, ::2].double() - data[:, 1::2].double()).flatten(2).unbind(1)
        torch.testing.assert_close(c[:, i], F.cosine_similarity(u, v))
    assert not missing[:, :2].any() and (missing[:, 2:] > 0).all()
    perm = [0, 1, 3, 2]
    flipped, _ = angle_exchange(a[:, perm], b[:, perm])
    torch.testing.assert_close(flipped, -c)
    for bad in (b[:2], b[:, :2], b[:, :, :1], b[..., :0], b.long(), b * torch.nan):
        with pytest.raises(ValueError):
            angle_exchange(a, bad)
