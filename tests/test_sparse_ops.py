"""Rank-local sparse attention, prefix alignment and auxiliary gradients."""

import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend.ops.indexer_kl import IndexerKL, indexer_kl_grads
from attn_gym_ascend.ops.sparse import (
    local_sparse_indices,
    packed_topk,
    unpack_topk,
)
from attn_gym_ascend.ops.sparse_attention import selected_key_mask, sparse_attention


def offsets():
    # Two remote keys precede the local suffix of the first document.
    return torch.tensor([0, 2, 2, 5], dtype=torch.int32), torch.tensor(
        [0, 4, 4, 7], dtype=torch.int32
    )


@pytest.mark.parametrize("padding", [True, False])
@pytest.mark.parametrize("seed", [23, 204, 2026, 5617])
def test_indexer_prefix_scores_and_gradients(monkeypatch, padding, seed):
    torch.manual_seed(seed)
    cu_q, cu_k = offsets()
    q = torch.randn(5, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(7, 128, dtype=q.dtype, requires_grad=True)
    w = torch.randn(5, 8, requires_grad=True)
    local = torch.tensor([[2, 1], [0, 3], [0, -1], [1, 0], [1, 2]], dtype=torch.int32)
    expected = torch.tensor([[2, 1], [0, 3], [4, -1], [5, 4], [5, 6]], dtype=torch.int32)

    def topk(q, k, weights, **opts):
        assert not torch.is_grad_enabled()
        assert q.shape == (5, 8, 128) and k.shape == (7, 1, 128)
        assert weights.dtype == q.dtype and opts["sparse_count"] == 2
        assert opts["actual_seq_lengths_query"].tolist() == [2, 2, 5]
        assert opts["actual_seq_lengths_key"].tolist() == [4, 4, 7]
        return local.unsqueeze(1), None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_lightning_indexer=topk))
    ids = packed_topk(q, k, w, 2, cu_q[1:], cu_k[1:])
    mask = torch.tensor([False, False, True, True, True]) if padding else None
    actual, scores = unpack_topk(ids, q, k, w, cu_q, cu_k, mask, True)
    if padding:
        expected[2:] = -1
    torch.testing.assert_close(actual, expected)
    back, empty, positions = local_sparse_indices(actual, actual >= 0, cu_q, cu_k)
    assert positions.tolist() == [2, 3, 0, 1, 2]
    assert empty.tolist() == [False, False, padding, padding, padding]
    torch.testing.assert_close(back, local.masked_fill(empty[:, None], -1))
    logits = torch.einsum("thd,sd->ths", q.float(), k.float())
    dense = (logits.relu() * w.unsqueeze(-1)).sum(dim=1)
    ref = dense.gather(1, expected.long().clamp_min(0)).masked_fill(expected < 0, -torch.inf)
    torch.testing.assert_close(scores, ref, rtol=2e-5, atol=2e-5)
    grad = torch.randn_like(ref)
    torch.testing.assert_close(
        torch.autograd.grad(scores, (q, k, w), grad),
        torch.autograd.grad(ref, (q, k, w), grad),
        atol=1e-4,
        rtol=1e-4,
    )
    assert unpack_topk(ids, q, k, w, cu_q, cu_k, mask, False)[1] is None


def test_absorbed_kv_has_both_gradients_and_masks_empty_queries(monkeypatch):
    cu_q, cu_k = offsets()
    q, kv, qr, kr = (
        torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
        for shape in ((5, 2, 512), (7, 512), (5, 2, 64), (7, 64))
    )
    ids = torch.full((5, 1024), -1, dtype=torch.int32)
    ids[:, 0] = torch.tensor([0, 2, -1, 4, 6])

    def forward(q, k, v, idx, scale, **kwargs):
        assert k is v and idx[:, 0, 0].tolist() == [0, 2, 0, 0, 2]
        assert kwargs["actual_seq_lengths_kv"].tolist() == [4, 4, 7]
        assert kwargs["actual_seq_lengths_query"].tolist() == [2, 2, 5]
        assert kwargs["attention_mode"] == 2 and kwargs["sparse_mode"] == 3
        return q.clone(), torch.ones(1, 5, 2), torch.ones(1, 5, 2)

    def backward(q, k, v, idx, dy, *args, **kwargs):
        assert not dy[2].any()
        assert k is v and kwargs["actual_seq_kvlen"].tolist() == [4, 4, 7]
        return (
            dy,
            torch.full_like(k, 2),
            torch.full_like(v, 3),
            kwargs["query_rope"],
            kwargs["key_rope"],
        )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_sparse_flash_attention=forward, npu_sparse_flash_attention_grad=backward
        ),
    )
    y, lse = sparse_attention(q, kv, qr, kr, ids, cu_q, cu_k, 0.1)
    assert not y[2].any() and torch.isneginf(lse[2]).all() and not lse.requires_grad
    dq, dkv, dqr, dkr = torch.autograd.grad(y.sum(), (q, kv, qr, kr))
    torch.testing.assert_close(dkv, torch.full_like(kv, 5))
    torch.testing.assert_close((dqr, dkr), (qr, kr))
    assert not dq[2].any()
    mask, empty = selected_key_mask(ids, num_keys=7)
    assert not mask[0, 0] and empty[2] and not mask[2, 0] and mask[2, 1:].all()


@pytest.mark.parametrize("divisor", [1, 4])
def test_kl_divides_only_gradients(monkeypatch, divisor):
    cu_q, cu_k = offsets()
    student = [torch.ones(*shape, requires_grad=True) for shape in [(5, 8, 128), (7, 128), (5, 8)]]
    teacher = [
        torch.randn(shape, requires_grad=True)
        for shape in [(5, 3, 512), (7, 512), (5, 3, 64), (7, 64)]
    ]
    ids = torch.tensor([[0], [2], [4], [4], [6]])
    padding = torch.tensor([False, False, True, False, False])

    def kl(q, k, qi, ki, w, local, maximum, total, scale, **kwargs):
        assert q.shape == (5, 32, 512) and q[2].count_nonzero() == 0
        assert not qi[2].any() and not w[2].any() and torch.isinf(maximum[0, :, 3:]).all()
        assert kwargs["actual_seq_klen"] == [4, 4, 7]
        assert local[:, 0, 0].tolist() == [0, 2, 0, 0, 2]
        return (
            torch.ones_like(qi),
            torch.ones_like(ki),
            torch.ones_like(w),
            torch.tensor([2.0, 4.0]),
        )

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_sparse_lightning_indexer_grad_kl_loss=kl)
    )
    loss = IndexerKL.apply(
        indexer_kl_grads,
        divisor,
        *student,
        *teacher,
        ids,
        torch.zeros(5, 3),
        cu_q,
        cu_k,
        padding,
        3,
        32,
        0.5,
    )
    assert loss.item() == 6
    (loss * 2).backward()
    for i, x in enumerate(student):
        expected = torch.full_like(x, 2 / divisor)
        if i != 1:
            expected[2] = 0
        torch.testing.assert_close(x.grad, expected)
    assert all(x.grad is None for x in teacher)
