# SPDX-License-Identifier: BSD-3-Clause
"""Rank-local softmax router. T = tokens, E = experts, K = experts per token."""

from typing import NamedTuple

import torch


class Routing(NamedTuple):
    weights: torch.Tensor
    ids: torch.Tensor
    mask: torch.Tensor
    probabilities: torch.Tensor


class _SoftmaxTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits_TE, bias_E, top_k):
        from torch_npu import npu_moe_gating_top_k

        # CANN only implements the forward. Bias changes which experts win
        # but never the probabilities or their derivatives.
        _, ids_TK, probs_TE = npu_moe_gating_top_k(
            logits_TE, top_k, bias=bias_E, renorm=0, norm_type=0, out_flag=True
        )
        ctx.save_for_backward(probs_TE)
        return probs_TE, ids_TK.long()

    @staticmethod
    def backward(ctx, grad_TE, _ids):
        (probs_TE,) = ctx.saved_tensors
        dx_TE = torch.ops.aten._softmax_backward_data.default(
            grad_TE.contiguous(), probs_TE, -1, torch.float32
        )
        return dx_TE, None, None


def softmax_topk(
    logits_TE,
    bias_E=None,
    *,
    top_k,
    route_norm=False,
    route_norm_epsilon=0.0,
    route_scale=1.0,
    expert_ids=None,
):
    """Select by softmax plus bias, then weight from unbiased FP32 probabilities.

    Pass the saved int64 ids for checkpoint replay. The caller owns padding,
    auxiliary losses, expert counts, rematerialization and communication.
    """
    if logits_TE.ndim != 2 or logits_TE.dtype != torch.float32:
        raise ValueError("Router logits must be a FP32 [T,E] tensor")
    tokens, experts = logits_TE.shape
    if not 1 <= top_k <= experts <= 2048:
        raise ValueError("Expected 1 <= top_k <= num_experts <= 2048")
    if bias_E is not None and (
        bias_E.shape != (experts,)
        or bias_E.dtype != logits_TE.dtype
        or bias_E.device != logits_TE.device
    ):
        raise ValueError("Expected FP32 bias [E] on the logits device")
    if expert_ids is not None:
        if (
            expert_ids.shape != (tokens, top_k)
            or expert_ids.dtype != torch.int64
            or expert_ids.device != logits_TE.device
        ):
            raise ValueError("Expected saved int64 ids [T,K] on the logits device")
        probs_TE, ids_TK = logits_TE.softmax(-1), expert_ids
    elif tokens == 0:
        probs_TE = logits_TE
        ids_TK = logits_TE.new_empty((0, top_k), dtype=torch.int64)
    else:
        probs_TE, ids_TK = _SoftmaxTopK.apply(logits_TE, bias_E, top_k)
    weights_TK = probs_TE.gather(1, ids_TK)
    if route_norm:
        weights_TK = weights_TK / (weights_TK.sum(-1, keepdim=True) + route_norm_epsilon)
    mask_TE = torch.zeros_like(probs_TE, dtype=torch.bool).scatter_(1, ids_TK, True)
    return Routing(weights_TK * route_scale, ids_TK, mask_TE, probs_TE)
