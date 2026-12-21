"""Host metadata, empty compressed pools and isolated compressor state."""

import pytest
import torch

from attn_gym_ascend.ops import compressed, quant_indexer


@pytest.mark.parametrize("inference", [True, False])
def test_repacking_in_place_invalidates_metadata(inference):
    with torch.inference_mode(inference):
        q = torch.tensor([0, 4, 16], dtype=torch.int32)
        k = torch.tensor([0, 1, 4], dtype=torch.int32)
        assert compressed._max_seqlens(q, k) == (12, 3)
        assert compressed._max_seqlens(q, k) == (12, 3)
        q[1] = 8
        k[1] = 2
        assert compressed._max_seqlens(q, k) == (8, 2)
        assert list(compressed.document_ranges(q, k)) == [([0, 0], [8, 2]), ([8, 2], [16, 4])]


@pytest.mark.parametrize("length", [0, 1, 7])
def test_partial_groups_and_empty_documents(monkeypatch, length):
    def select(query, key, weights, *, topk, **kwargs):
        assert query.size(0) == 8 and key.size(0) == 1 and topk == 512
        result = torch.full((8, topk), -1, dtype=torch.int32)
        result[-1, 0] = 0
        return result, None, None

    monkeypatch.setattr(quant_indexer, "_quant_select", select)
    q = torch.ones(length + 8, 32, 128)
    ids, mask = quant_indexer.select_documents(
        q,
        torch.ones(1, 128),
        q[..., 0],
        torch.tensor([0, length, length, length + 8]),
        torch.tensor([0, 0, 0, 1]),
        topk=1,
        index_topk=512,
        compress_ratio=8,
        page_size=128,
        candidate_topk_blocks=-1,
        candidate_block_size=-1,
    )
    assert mask is None and ids.shape == (length + 8, 1)
    assert ids[-1, 0] == 0 and (ids[:-1] == -1).all()


def test_compressor_replay_has_fresh_scratch():
    def kernel(x, wkv, wgate, state, ape, ratio, **kwargs):
        assert not state.any() and not ape.any()
        assert state.shape == (2, 1024, 2 * 128)
        assert kwargs["state_block_table"].tolist() == [[1]]
        assert x.shape == (1, 4, 8) and x.dtype == wkv.dtype == wgate.dtype
        state.fill_(7)
        return x.view(1, 2, ratio, -1).sum(2)

    x = torch.randn(7, 8, dtype=torch.bfloat16)
    w = torch.randn(128, 8)
    groups = torch.tensor([[0, 1], [4, 5]])
    for _ in range(2):
        y = compressed.compressor_pool(kernel, x, w, w, groups, ratio=2)
        torch.testing.assert_close(y, x[groups].sum(1))
