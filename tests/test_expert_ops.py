# SPDX-License-Identifier: BSD-3-Clause
"""Reference contracts for grouped local math, with no process groups or model."""

import itertools
import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend.ops import gmm, mxfp4, mxfp8, permute


@pytest.fixture
def grouped_backend(monkeypatch):
    calls = []

    def run(left, right, *, group_list, group_type, group_list_type, split_item, bias):
        assert bias is None and group_list.dtype == torch.int64
        calls.append((group_type, group_list_type, split_item))
        left, right = left[0], right[0]
        if group_list_type:
            group_list = group_list.cumsum(0)
        spans = list(itertools.pairwise([0, *group_list.tolist()]))
        if group_type == 2:
            assert split_item == 3
            return [torch.stack([left[:, i:j] @ right[i:j] for i, j in spans])]
        if split_item == 3:
            assert right.is_contiguous()
        return [torch.cat([left[i:j] @ w for (i, j), w in zip(spans, right, strict=True)])]

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_grouped_matmul=run))
    return calls


@pytest.mark.parametrize("direct, packed", itertools.product((False, True), repeat=2))
@pytest.mark.parametrize("need_x,need_w", [(True, True), (True, False), (False, True)])
def test_grouped_gradient(grouped_backend, direct, packed, need_x, need_w):
    x = torch.randn(9, 5, requires_grad=need_x)
    w = torch.randn(3, 7, 5, requires_grad=need_w)
    dy = torch.randn(7, 9).T
    inputs = [v for v in (x, w) if v.requires_grad]
    y = gmm.GroupedMatmul.apply(x, w, torch.tensor([2, 2, 9]), direct, packed)
    ref = torch.cat([x[:2] @ w[0].T, x[2:] @ w[2].T])
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(
        torch.autograd.grad(y, inputs, dy), torch.autograd.grad(ref, inputs, dy)
    )
    assert grouped_backend == [(0, 0, 3 if packed else 2)] * (1 + need_x) + [(2, 0, 3)] * need_w


def test_counts_and_expert_slots(grouped_backend):
    x = torch.randn(7, 3)
    w = torch.randn(5, 9, 3)
    dy = torch.randn(7, 9)
    y = gmm.mapped_rows_mm(x, (w, torch.tensor([1, 3, 4])), torch.tensor([2, 2, 7]))
    torch.testing.assert_close(y, torch.cat((x[:2] @ w[1].T, x[2:] @ w[4].T)))
    dw = gmm.weight_grad_by_counts(x, dy, torch.tensor([2, 0, 5]))
    torch.testing.assert_close(
        dw, torch.stack((x[:2].T @ dy[:2], x[:0].T @ dy[:0], x[2:].T @ dy[2:]))
    )
    assert grouped_backend == [(0, 0, 2), (2, 1, 3)]


@pytest.mark.parametrize("allow_mixed", [False, True])
def test_inverse_permute_preserves_token_dtype(monkeypatch, allow_mixed):
    x = torch.randn(9, 11, dtype=torch.bfloat16)
    order = torch.randperm(9)
    probs = torch.randn(9, 1, dtype=torch.float32)

    def inverse(tokens, indices, p, *, restore_shape):
        assert restore_shape == x.shape and p is probs
        assert tokens.dtype == (x.dtype if allow_mixed else probs.dtype)
        return tokens[indices.argsort()] * p

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_moe_token_unpermute=inverse))
    y = permute.unpermute(x[order], order, probs, x.shape, allow_mixed_dtype=allow_mixed)
    torch.testing.assert_close(y, (x * probs).bfloat16())


@pytest.mark.parametrize("n", [1, 16, 19])
@pytest.mark.parametrize("weight_type", [torch.float32, torch.bfloat16])
def test_mxfp4_pads_only_rows(monkeypatch, n, weight_type):
    def mm(padded, w, scale):
        assert padded.shape == ((n + 15) // 16 * 16, 64)
        assert not torch.count_nonzero(padded[n:])
        return padded @ w.bfloat16().T

    monkeypatch.setattr(mxfp4, "quantize_mxfp4", lambda w: (w, None))
    monkeypatch.setattr(mxfp4, "mxfp4_matmul", mm)
    x = torch.randn(n, 64, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 64, dtype=weight_type, requires_grad=True)
    y = mxfp4.MXFP4Projection.apply(x, w)
    ref = x @ w.bfloat16().T
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)
    )


def test_mxfp8_buckets_span_multiple_batches():
    counts = [1, 32, 33, 65] * 11
    rows = torch.arange(sum(counts) * 3).view(-1, 3)
    expected = rows.split(counts)
    visited = []
    for group in mxfp8.buckets(counts, device=rows.device):
        batch = group.gather(rows)
        assert len(batch) <= 16 and batch.shape[1] % 32 == 0
        for data, index in zip(batch, group.positions, strict=True):
            visited.append(index)
            torch.testing.assert_close(data[: counts[index]], expected[index])
            assert not torch.count_nonzero(data[counts[index] :])
    assert sorted(visited) == list(range(len(counts)))
