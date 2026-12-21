# SPDX-License-Identifier: BSD-3-Clause
"""Boundary contracts for optional cache, quantization and loss implementations."""

import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend.ops.gmm import quantized_grouped_linear
from attn_gym_ascend.ops.loss import chunked_cross_entropy
from attn_gym_ascend.ops.qsa import teacher
from attn_gym_ascend.short_conv import cached_conv1d


@pytest.mark.parametrize("prefill", [True, False])
def test_cached_convolution(prefill, monkeypatch):
    state = torch.zeros(9, 3, 64)
    slots = torch.tensor([1, 7])
    initial = torch.tensor([True, False])
    starts = torch.tensor([0, 3, 5] if prefill else [0, 1, 2])
    w = torch.randn(64, 4)
    x = torch.randn(starts[-1], 64)

    def kernel(tokens, *args, **opts):
        assert tokens is x and opts["query_start_loc"] is starts
        assert opts["null_block_id"] == 0 and opts["activation"] == "silu"
        if prefill:
            weight, bias = args
            assert opts["conv_states"] is state and opts["cache_indices"] is slots
            assert opts["has_initial_state"] is initial and opts["pad_slot_id"] == -2
        else:
            cache, weight = args
            bias = opts["bias"]
            assert cache is state and opts["conv_state_indices"] is slots
            assert opts["max_query_len"] == 1 and opts["out"].shape == x.shape
        assert weight.is_contiguous() and bias is None
        torch.testing.assert_close(weight, w.T)
        return tokens + 1

    backend = SimpleNamespace(causal_conv1d_fn=kernel, causal_conv1d_update=kernel)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=backend))
    y = cached_conv1d(
        x, w, state, slots=slots, starts=starts, initial=initial, prefill=prefill, pad_slot_id=-2
    )
    torch.testing.assert_close(y, x + 1)


@pytest.mark.parametrize("kind", ["MXFP8", "W4A8"])
@pytest.mark.parametrize("rows", [0, 11])
def test_quantized_layout_and_empty_rank(kind, rows):
    x = torch.randn(rows, 64, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 128, 64, requires_grad=True)
    config = object()

    def backend(*, x, weight, group_list, **options):
        assert rows > 0
        assert group_list.tolist() == [0, 0, rows] and group_list.dtype == torch.int64
        if kind == "W4A8":
            assert options == {"block_size": 32}
            return x @ weight[-1]
        assert options == {
            "config": config,
            "weight_layout": "EOI",
            "grad_enabled": True,
            "group_list_type": 0,
        }
        return x @ weight[-1].T

    y = quantized_grouped_linear(
        x,
        w,
        torch.tensor([0, 0, rows], dtype=torch.int32),
        backend=backend,
        in_features=64,
        out_features=128,
        format_name=kind,
        config=config,
    )
    ref = x @ w.bfloat16()[-1].T
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, w)), torch.autograd.grad(ref.sum(), (x, w))
    )


def test_teacher_reduces_before_pooling():
    q = torch.randn(7, 4, 8)
    k = torch.randn(9, 2, 8)
    ids = torch.tensor(
        [[5, 4, 0, 3, 7], [0, 1, -1, -1, 3], [-1] * 5, [3, 2, 1, 0, 8]] + [[0, 3, 5, 6, 7]] * 3
    )
    valid = ids >= 0
    logits = torch.einsum("qhd,qjhd->qhj", q, k.repeat_interleave(2, 1)[ids.clamp_min(0)]) * 0.5
    probs = logits.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1).nan_to_num()
    ref = probs.mean(1)[:, :4].view(7, 2, 2).amax(-1)
    args = {"num_blocks": 2, "scale": 0.5, "ratio": 2, "chunk_size": 3, "num_global_heads": 4}
    torch.testing.assert_close(teacher(q, k, ids, **args), ref)
    other = (probs[:, 2:, :4].sum(1) / 4).split(3)
    calls = []

    def reduce(value):
        result = value + other[len(calls)]
        calls.append(value.shape)
        return result

    torch.testing.assert_close(teacher(q[:, :2], k[:, :1], ids, reduce_heads=reduce, **args), ref)
    assert calls == [(3, 4), (3, 4), (1, 4)]
    assert teacher(q[:0], k, ids[:0], **args).shape == (0, 2)


def test_loss_preserves_ignore_and_storage(monkeypatch):
    def cce(x, w, y, **options):
        assert options == {"ignore_index": -100, "vt": 64, "store_logits": False}
        return torch.nn.functional.cross_entropy(x.float() @ w.float().T, y, reduction="sum")

    module = "fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(chunk_loss_cce_fused=cce))
    x, w = (torch.randn(n, 32, dtype=torch.bfloat16, requires_grad=True) for n in (4, 128))

    def fn(x):
        return chunked_cross_entropy(
            x, w, torch.tensor([2, -100, 8, 7]), vt=64, ignore_index=-100, store_logits=False
        )

    dx, dw = torch.autograd.grad(fn(x), (x, w))
    assert not dx[1].count_nonzero() and dw.count_nonzero()
    with pytest.raises(TypeError, match="BF16"):
        fn(x.float())
