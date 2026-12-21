"""Check public sparse dispatch, TND shapes and option restrictions on CPU."""

import sys
from types import SimpleNamespace

import pytest
import torch
from attn_gym.sparse import lightning_indexer

from attn_gym_ascend import indexer


@pytest.fixture
def inputs(monkeypatch, route_npu):
    monkeypatch.setattr(indexer, "require_a5", lambda device: None)
    route_npu("lightning_indexer", indexer.lightning_indexer)
    return (
        torch.randn(1, 9, 8, 128, dtype=torch.bfloat16),
        torch.randn(1, 9, 128, dtype=torch.bfloat16),
        torch.randn(1, 9, 8, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("offsets", [[0, 3, 3, 9], [0, 3, 3, 8], None])
def test_local_ids_and_padding(inputs, monkeypatch, offsets):
    cu = torch.tensor(offsets, dtype=torch.int32) if offsets else None
    kwargs = {"causal": True, "cu_seqlens": cu, "cu_seqlens_k": cu}
    expected = lightning_indexer(*inputs, 12, impl="reference", **kwargs)

    def select(q, k, weights, **opts):
        torch.testing.assert_close(q, inputs[0][0])
        torch.testing.assert_close(k, inputs[1][0, :, None, :])
        torch.testing.assert_close(weights, inputs[2][0])
        ends = [*offsets[1:], 9] if offsets else [9]
        assert opts["actual_seq_lengths_query"].tolist() == ends
        assert opts["actual_seq_lengths_key"].tolist() == ends
        assert opts["layout_query"] == opts["layout_key"] == "TND"
        assert opts["sparse_count"] == 12 and opts["sparse_mode"] == 3
        assert not opts["return_value"]
        ids = expected[0, :, None, :].clone()
        if offsets:
            ids[offsets[-1] :] = 0
        return ids, None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_lightning_indexer=select))
    actual = lightning_indexer(*inputs, 12, **kwargs)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
    assert lightning_indexer(*inputs, 0, **kwargs).shape == (1, 9, 0)


def test_reject_unsupported_semantics(inputs):
    with pytest.raises(ValueError, match="causal"):
        lightning_indexer(*inputs, 4)
    with pytest.raises(ValueError, match="kernel options"):
        lightning_indexer(*inputs, 4, causal=True, kernel_options={"backend": "triton"})
    with pytest.raises(ValueError, match="topk"):
        lightning_indexer(*inputs, 2049, causal=True)


@pytest.mark.parametrize("width,heads,ratio", [(64, 4, 4), (128, 8, 2), (64, 2, 1)])
def test_block_ends_and_activation_padding(inputs, monkeypatch, width, heads, ratio):
    q, k, w = inputs
    q = q[:, :, :heads, :width]
    k = k[:, :8, :width]
    w = w[:, :, :heads]
    cu = torch.tensor([0, 3, 3, 8], dtype=torch.int32)
    cu_k = torch.tensor([0, 3 // ratio, 3 // ratio, 3 // ratio + 5 // ratio], dtype=torch.int32)
    kwargs = {"causal": True, "cu_seqlens": cu, "cu_seqlens_k": cu_k, "compress_ratio": ratio}
    expected = lightning_indexer(q, k, w, 4, impl="reference", **kwargs)

    def metadata(h, heads_k, d, topk, **opts):
        assert (h, heads_k, d, topk) == (heads, 1, 128, 4)
        assert opts["batch_size"] == 3 and opts["mask_mode"] == 3
        assert opts["max_seqlen_q"] == 9 and opts["max_seqlen_k"] == 8
        assert opts["layout_q"] == opts["layout_k"] == "TND"
        assert opts["cmp_ratio"] == ratio
        assert torch.equal(opts["cu_seqlens_q"], cu)
        assert torch.equal(opts["cu_seqlens_k"], cu_k)
        tail = opts["cmp_residual_k"]
        if ratio == 1:
            assert tail is None
        else:
            assert tail.tolist() == [3 % ratio, 0, 5 % ratio]
        return "ready"

    def select(a, b, c, topk, **opts):
        assert torch.equal(a[:, :, :width], q[0])
        assert torch.equal(b[:, 0, :width], k[0])
        assert not a[:, :, width:].count_nonzero()
        assert not b[:, :, width:].count_nonzero()
        assert c.dtype == torch.float32 and torch.equal(c, w[0].float())
        assert opts["metadata"] == "ready"
        ids = expected[0, :, None].clone()
        ids[-1].fill_(1)
        return ids, None

    ops = SimpleNamespace(lightning_indexer_metadata=metadata, lightning_indexer=select)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    got = lightning_indexer(q, k, w, 4, **kwargs)
    torch.testing.assert_close(got, expected)
    assert got.is_contiguous()


def test_empty_and_deterministic(inputs):
    q, k, w = inputs
    assert (lightning_indexer(q, k[:, :0], w, 4, causal=True, compress_ratio=100) == -1).all()
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(NotImplementedError, match="tie"):
            lightning_indexer(*inputs, 8, causal=True)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)


@pytest.mark.parametrize("permuted", [False, True])
def test_block_indexer_opcheck(inputs, monkeypatch, permuted):
    def layout(t):
        return t.transpose(0, 1).contiguous().transpose(0, 1) if permuted else t

    q, k, w = inputs
    cu = torch.tensor([0, 5, 9], dtype=torch.int32)
    cu_k = torch.tensor([0, 1, 2], dtype=torch.int32)
    args = layout(q[0]), layout(k[0, :2]), layout(w[0]), cu, cu_k, 3, 4

    def select(a, b, c, topk, **opts):
        assert a.is_contiguous() and b.is_contiguous() and c.is_contiguous()
        return a.new_full((len(a), 1, topk), -1, dtype=torch.int32), None

    ops = SimpleNamespace(
        lightning_indexer_metadata=lambda *a, **kwargs: None, lightning_indexer=select
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    torch.library.opcheck(indexer._select, args)
    compiled = torch.compile(
        lambda *xs: indexer._select(*xs), dynamic=True, fullgraph=True, backend="aot_eager"
    )
    torch.testing.assert_close(compiled(*args), indexer._select(*args))
