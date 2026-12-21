# SPDX-License-Identifier: BSD-3-Clause
"""Page routing, shape and precision contracts independent of CANN and the serving runtime."""

import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend import cache


@pytest.fixture
def page_indexer(monkeypatch, route_npu):
    route_npu("paged_lightning_indexer", cache.paged_lightning_indexer)
    monkeypatch.setattr(cache, "require_a5", lambda _: None)
    batches = []

    def run(q, keys, weights, **kw):
        assert kw["layout_query"] == "TND" and kw["layout_key"] == "PA_BSND"
        assert q.size(1) >= 8 and keys.size(2) == 1 and kw["sparse_mode"] == 0
        ends = kw["actual_seq_lengths_query"]
        torch.testing.assert_close(ends, torch.arange(1, len(q) + 1, dtype=torch.int32))
        batches.append(q.size(0))
        table = kw["block_table"]
        ids = q.new_full((q.size(0), 1, kw["sparse_count"]), -1, dtype=torch.int32)
        for i, n in enumerate(kw["actual_seq_lengths_key"].tolist()):
            if not n:
                continue
            pos = torch.arange(n)
            rows = keys[table[i, pos // keys.size(1)].long(), pos % keys.size(1), 0]
            score = (q[i].double() @ rows.double().T).relu()
            values = torch.sum(weights[i, :, None] * score, 0)
            limit = min(kw["sparse_count"], n)
            ids[i, 0, :limit] = values.topk(limit).indices
        return ids, None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_lightning_indexer=run))
    return batches


@pytest.mark.parametrize("ratio,topk,h", [(4, 3, 4), (1, 64, 8), (4, 0, 16)])
def test_paged_candidate_visibility_and_tail(page_indexer, ratio, topk, h):
    from attn_gym.sparse import paged_lightning_indexer
    from attn_gym.testing.indexer import (
        assert_paged_indexer_selection,
        make_paged_indexer_test_inputs,
    )

    args = make_paged_indexer_test_inputs(
        (2, 0, 4), (129, 0, 5), heads=h, page_size=16, compress_ratio=ratio, device="cpu", tail=2
    )
    before = [x.clone() for x in args]
    for pos in (None, torch.tensor([2**31 - 1, -1, 0, 1, 2, 3, 4, 5], dtype=torch.int32)):
        ids = paged_lightning_indexer(*args, topk=topk, compress_ratio=ratio, query_positions=pos)
        assert_paged_indexer_selection(args, ids, topk, ratio, pos)
    torch.testing.assert_close(args, tuple(before))
    assert page_indexer == ([8, 8] if topk else [])


def test_indexer_splits_large_page_tables_and_rejects_incompatible_options(page_indexer):
    from attn_gym.sparse import paged_lightning_indexer
    from attn_gym.testing.indexer import make_paged_indexer_test_inputs

    args = make_paged_indexer_test_inputs((1,), (5,), device="cpu", page_size=16, tail=512)
    op = torch.compile(paged_lightning_indexer, backend="aot_eager", fullgraph=True, dynamic=True)
    selected = op(*args, topk=1)
    assert selected[0, 0] == 0 and (selected[1:] == -1).all()
    assert page_indexer == [512, 1]
    with pytest.raises(ValueError, match="options"):
        paged_lightning_indexer(*args, topk=1, kernel_options={"batch_invariant": True})
    with pytest.raises(ValueError, match="candidate pages"):
        paged_lightning_indexer(args[0], args[1][:, ::2], *args[2:], topk=1)
    assert page_indexer == [512, 1]


@pytest.fixture
def pages(monkeypatch, route_npu):
    route_npu("paged_mla_decode", cache.paged_mla_decode)
    route_npu("paged_sparse_decode", cache.paged_sparse_decode)
    monkeypatch.setattr(cache, "require_a5", lambda _: None)
    launches = []

    def launch(
        query, rope, key, value, table, seq, visible, ids, lengths, sink, ratio, window, scale
    ):
        launches.append((seq, visible, key, value, ids, lengths, sink, ratio, window, scale))
        return query.contiguous().clone(), visible[:, None].float().expand(
            query.shape[:2]
        ).contiguous()

    monkeypatch.setitem(
        sys.modules, "attn_gym_ascend.ops._paged_attention", SimpleNamespace(launch=launch)
    )
    return launches


def test_paged_mla_preserves_packed_cache_and_suffix(pages):
    from attn_gym.mla import AuxRequest, PagedMLADecodeAux, paged_mla_decode

    q = torch.randn(6, 8, 192, dtype=torch.bfloat16)
    joined = torch.randn(2, 16, 192, dtype=q.dtype)
    table = torch.tensor([[1], [-1], [0]], dtype=torch.int32)
    cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    used = torch.tensor([1, 0, 9], dtype=torch.int32)
    args = (*q.split([128, 64], -1), *joined.split([128, 64], -1), table, cu, used)
    op = torch.compile(paged_mla_decode, backend="aot_eager", fullgraph=True, dynamic=True)
    out, aux = op(
        *args,
        max_seqlen_q=3,
        scale=0.25,
        kernel_options={"autotune": True},
        return_aux=AuxRequest(lse=True),
    )
    assert isinstance(aux, PagedMLADecodeAux)
    torch.testing.assert_close(out, args[0])
    assert aux.lse[:, 0].tolist() == [0, 1, 7, 8, 9, 0]
    seq, _, k, r, *rest = pages[-1]
    assert seq.tolist() == [0, 0, 2, 2, 2, 2]
    assert k.data_ptr() == joined.data_ptr() and r.data_ptr() == args[3].data_ptr()
    assert k.stride(1) == r.stride(1) == 192 and rest == [None, None, None, 1, 0, 0.25]
    with pytest.raises(ValueError, match="options"):
        paged_mla_decode(
            *args, max_seqlen_q=3, scale=0.25, kernel_options={"batch_invariant": True}
        )
    torch.library.opcheck(
        cache._read, (*args[:2], k, r, table, cu, used, None, None, None, 1, 0, 0.25)
    )


def test_sparse_paged_read_dispatch_and_rejections(pages):
    from attn_gym.sparse import AuxRequest, PagedKV, PagedSparseDecodeAux, paged_sparse_decode
    from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs

    kw = make_paged_sparse_decode_inputs(
        [7, 0, 31],
        [3, 0, 1],
        heads=8,
        kv_heads=2,
        head_dim=64,
        page_size=16,
        topk=5,
        attention_sink=True,
        window_size=3,
        device="cpu",
    )
    old = kw["kv"]
    storage = torch.cat([old.key_cache, old.value_cache], -1).transpose(1, 2).contiguous()
    k, v = storage.transpose(1, 2).chunk(2, -1)
    kw["kv"] = PagedKV(k, v, old.block_table)
    op = torch.compile(paged_sparse_decode, backend="aot_eager", fullgraph=True, dynamic=True)
    out, aux = op(**kw, return_aux=AuxRequest(lse=True))
    assert isinstance(aux, PagedSparseDecodeAux)
    torch.testing.assert_close(out, kw["query"])
    assert aux.lse[:, 0].tolist() == [5, 6, 7, 31]
    _, _, key, value, ids, widths, sink, ratio, window, scale = pages[-1]
    assert key.data_ptr() == k.data_ptr() and value.data_ptr() == v.data_ptr()
    assert key.stride() == k.stride() and value.stride() == v.stride()
    assert ratio == 4 and window == 3 and scale == 0.125
    torch.testing.assert_close(
        (ids, widths, sink), (kw["indices"], kw["topk_length"], kw["attention_sink"])
    )
    torch.library.opcheck(
        cache._read,
        (
            kw["query"],
            None,
            k,
            v,
            old.block_table,
            kw["cu_seqlens_q"],
            kw["seqused_k"],
            ids,
            widths,
            sink,
            ratio,
            window,
            scale,
        ),
    )
    with pytest.raises(NotImplementedError, match="shared"):
        paged_sparse_decode(**{**kw, "window_kv": old})
    with pytest.raises(ValueError, match="blocks"):
        paged_sparse_decode(**{**kw, "index_block_size": 3})
    with pytest.raises(ValueError, match="options"):
        paged_sparse_decode(**kw, kernel_options={"batch_invariant": True})


@pytest.mark.parametrize("sink", [None, torch.tensor([-10.0, 12.0])])
def test_empty_pool_never_launches(pages, sink):
    from attn_gym.sparse import AuxRequest, PagedKV, paged_sparse_decode

    q = torch.randn(2, 2, 64, dtype=torch.bfloat16)
    empty = q.new_empty((0, 16, 1, 64))
    table = torch.empty(1, 0, dtype=torch.int32)
    args = (
        q,
        PagedKV(empty, empty, table),
        torch.full((2, 3), -1, dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
    )
    y, aux = paged_sparse_decode(*args, attention_sink=sink, return_aux=AuxRequest(lse=True))
    assert not pages and torch.count_nonzero(y) == 0
    if sink is not None:
        torch.testing.assert_close(aux.lse, sink.expand(2, 2))
    else:
        assert torch.isneginf(aux.lse).all()
    assert torch.equal(paged_sparse_decode(*args), y)
    assert paged_sparse_decode(*args, return_aux=AuxRequest(lse=False))[1].lse is None
