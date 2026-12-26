import pytest
import torch

from masslinker_latent.fm.alignment.unique import training_partners, unique_opposites


def fixture():
    return {
        "train": torch.tensor([True] * 11 + [False] * 2),
        "source": torch.tensor([1, 2, 1, 3, 3, 4, 4, 4, 5, 5, 6, 7, 7]),
        "excl": torch.tensor([5, 2, 5, 3, 3, 4, 4, 4, 8, 8, 8, 9, 9]),
        "assay": torch.tensor([1, 2, 0, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9]),
    }


def test_changes_only_unambiguous_training_self_pairs():
    bank = fixture()
    m = unique_opposites(bank)
    assert m.tolist() == [2, 1, 0, *range(3, 13)]
    assert torch.equal(m[m], torch.arange(13))
    u = torch.tensor([2, 0, 5, 3, 9])
    v = torch.tensor([2, 2, 6, 3, 9])
    assert training_partners(m, u, v).tolist() == [0, 2, 6, 3, 9]
    assert v.tolist() == [2, 2, 6, 3, 9]
    with pytest.raises(ValueError):
        training_partners(m, u, u.roll(1))


@pytest.mark.parametrize("key,idx,bad", [
    ("source", 0, 7), ("excl", 0, 9), ("assay", 0, 8),
    ("excl", 0, 6), ("assay", 0, 3), ("source", 1, -1),
])
def test_split_or_identity_failure(key, idx, bad):
    bank = fixture()
    bank[key][idx] = bad
    with pytest.raises(ValueError):
        unique_opposites(bank)


def test_absent_pairs():
    bank = fixture()
    bank["assay"][2] = 1
    assert torch.equal(unique_opposites(bank), torch.arange(len(bank["train"])))
