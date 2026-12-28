from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.replay import tiles


def test_last_batch_alignment():
    for n in (1,8,10,101,254):
        groups = list(tiles(list(range(n))))
        assert [i for batch,k in groups for i in batch[:k]]==list(range(n))
        assert all(len(batch)==8 and 1<=k<=8 for batch,k in groups)
