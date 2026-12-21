# SPDX-License-Identifier: BSD-3-Clause
"""Check selection-only expert bias, replay and gradients of both router outputs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend.ops.router import softmax_topk


@pytest.mark.parametrize("shape", [(0, 16, 4), (1, 8, 1), (17, 64, 8), (32, 16, 16)])
@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("bias", [False, True])
def test_router(monkeypatch, shape, norm, bias):
    calls = []

    def select(logits, k, *, bias, renorm, norm_type, out_flag):
        assert (renorm, norm_type, out_flag) == (0, 0, True)
        calls.append(k)
        probs = logits.softmax(-1)
        selection = probs if bias is None else probs + bias
        ids = selection.argsort(descending=True)[:, :k]
        return None, ids.int(), probs

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_moe_gating_top_k=select))
    n, e, k = shape
    rng = torch.Generator().manual_seed(4201)
    x = torch.randn(e, n, generator=rng).T.requires_grad_()
    b = torch.randn(e, generator=rng).requires_grad_() if bias else None
    options = {"top_k": k, "route_norm": norm, "route_norm_epsilon": 0.002, "route_scale": 2.5}
    prob = x.softmax(-1)
    ids = (prob + (b if bias else 0)).topk(k, dim=1).indices
    expected = prob.gather(1, ids)
    if norm:
        expected = expected / (expected.sum(1, keepdim=True) + 0.002)
    expected = expected * 2.5
    dy = torch.randn(n, k, generator=rng)
    aux = torch.randn(n, e, generator=rng)
    (dx,) = torch.autograd.grad((expected, prob), (x,), (dy, aux))
    result = softmax_topk(x, b, **options)
    replay = softmax_topk(x, expert_ids=result.ids, **options)
    assert calls == ([k] if n else [])
    for row in (result, replay):
        torch.testing.assert_close(row.ids, ids)
        torch.testing.assert_close(
            row.mask, torch.zeros_like(prob, dtype=torch.bool).scatter(1, ids, True)
        )
        torch.testing.assert_close(row.weights, expected)
        torch.testing.assert_close(row.probabilities, prob)
        torch.autograd.backward([row.weights, row.probabilities], [dy, aux])
        torch.testing.assert_close(x.grad, dx)
        assert b is None or b.grad is None
        x.grad = None


def test_replay_uses_decision_instead_of_reselecting():
    x = torch.tensor([[1.0, 3.0, -1.0]])
    saved = torch.tensor([[2, 0]])
    result = softmax_topk(x, top_k=2, expert_ids=saved)
    assert result.ids is saved
    torch.testing.assert_close(result.weights, x.softmax(-1)[:, [2, 0]])
    for opts in ({"top_k": 4}, {"top_k": 1, "expert_ids": saved}, {"top_k": 2, "bias_E": x}):
        with pytest.raises(ValueError):
            softmax_topk(x, **opts)
