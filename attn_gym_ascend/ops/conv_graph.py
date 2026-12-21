# Copyright (c) 2026 Tianjin University
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Graph boundaries for the same packed FLA convolution used in eager mode."""

import torch
from torch.nn import functional

from .. import _native
from .._common import host_offsets


@torch.library.custom_op("attn_gym_ascend::causal_conv1d_fwd", mutates_args=())
def _causal_conv1d_fwd(
    x_TC: torch.Tensor,
    weight_WC: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    offsets = host_offsets(cu_seqlens, x_TC.shape[0])
    return _native.causal_conv1d_fwd(x_TC, weight_WC, cu_seqlens=offsets).contiguous()


@_causal_conv1d_fwd.register_fake
def _causal_conv1d_fwd_fake(x_TC, weight_WC, cu_seqlens):
    return torch.empty_like(x_TC, memory_format=torch.contiguous_format)


@torch.library.custom_op(
    "attn_gym_ascend::causal_conv1d_bwd",
    mutates_args=(),
    schema=(
        "(Tensor x_TC, Tensor weight_WC, Tensor? cu_seqlens, "
        "Tensor grad_output_TC, Tensor? preactivation_TC=None) "
        "-> (Tensor, Tensor)"
    ),
)
def _causal_conv1d_bwd(
    x_TC: torch.Tensor,
    weight_WC: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    grad_output_TC: torch.Tensor,
    preactivation_TC: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = host_offsets(cu_seqlens, x_TC.shape[0])
    dx, dw, *_ = _native.causal_conv1d_bwd(
        x_TC,
        weight_WC,
        grad_output_TC.contiguous(),
        cu_seqlens=offsets,
        preactivation=preactivation_TC,
    )
    return dx.contiguous(), dw.contiguous()


@_causal_conv1d_bwd.register_fake
def _causal_conv1d_bwd_fake(x_TC, weight_WC, cu_seqlens, grad_output_TC, preactivation_TC=None):
    return (
        torch.empty_like(x_TC, memory_format=torch.contiguous_format),
        torch.empty_like(weight_WC, memory_format=torch.contiguous_format),
    )


class GraphCausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_TC, weight_WC, cu_seqlens, fused_silu_grad):
        y_TC = torch.ops.attn_gym_ascend.causal_conv1d_fwd.default(x_TC, weight_WC, cu_seqlens)
        ctx.save_for_backward(x_TC, weight_WC, cu_seqlens, y_TC if fused_silu_grad else None)
        return functional.silu(y_TC) if fused_silu_grad else y_TC

    @staticmethod
    def backward(ctx, grad_output_TC):
        x_TC, weight_WC, cu_seqlens, preactivation_TC = ctx.saved_tensors
        dx_TC, dw_WC = torch.ops.attn_gym_ascend.causal_conv1d_bwd.default(
            x_TC, weight_WC, cu_seqlens, grad_output_TC, preactivation_TC
        )
        return dx_TC, dw_WC, None, None
