# Copyright (c) 2026 Tianjin University
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import torch
import torch.nn.functional as F

from ._common import host_offsets, require_a5


class AscendCausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets, activation):
        from ._native import causal_conv1d_fwd

        output = causal_conv1d_fwd(x, weight, cu_seqlens=offsets)
        ctx.save_for_backward(x, weight, output if activation == "silu" else None)
        ctx.offsets = offsets
        return F.silu(output) if activation == "silu" else output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        from ._native import causal_conv1d_bwd

        x, weight, preactivation = ctx.saved_tensors
        grad_x, grad_weight, *_ = causal_conv1d_bwd(
            x,
            weight,
            grad_output.contiguous(),
            cu_seqlens=ctx.offsets,
            preactivation=preactivation,
        )
        return grad_x, grad_weight, None, None


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    kernel_options=None,
) -> torch.Tensor:
    require_a5(x.device)
    if x.shape[0] != 1:
        raise ValueError("Ascend causal_conv1d currently requires packed batch-one input")
    if initial_state is not None or return_final_state:
        raise ValueError("Ascend causal_conv1d does not support recurrent state yet")
    if activation not in (None, "silu"):
        raise ValueError("Ascend causal_conv1d currently supports None or 'silu' activation")
    if kernel_options:
        raise ValueError("Ascend causal_conv1d does not accept kernel options")
    if x.dtype != torch.bfloat16:
        raise TypeError("Ascend causal_conv1d requires BF16 inputs")
    offsets = host_offsets(cu_seqlens, x.shape[1])
    return AscendCausalConv1d.apply(
        x[0].contiguous(), weight.T.contiguous(), offsets, activation
    ).unsqueeze(0)


def packed_conv1d(x, weight, cu_seqlens, *, fused_silu_grad=False, graph_capture=False):
    """SiLU causal convolution on [T,C] tokens with [C,1,W] weights.

    Keep runtime boundaries as tensor inputs to the graph. Local CP shards
    may provide a precomputed host list, including a history prefix per span.
    """
    if graph_capture:
        from .ops.conv_graph import GraphCausalConv1d

        apply = GraphCausalConv1d.apply
        if cu_seqlens is not None and not isinstance(cu_seqlens, torch.Tensor):
            cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int64, device="cpu")
        boundaries = cu_seqlens
        activation = fused_silu_grad
    else:
        apply = AscendCausalConv1d.apply
        boundaries = (
            host_offsets(cu_seqlens, x.shape[0])
            if cu_seqlens is None or isinstance(cu_seqlens, torch.Tensor)
            else cu_seqlens
        )
        activation = "silu" if fused_silu_grad else None
    weight = weight[:, 0].T.to(x.dtype).contiguous()
    result = apply(x.contiguous(), weight, boundaries, activation)
    return result if fused_silu_grad else F.silu(result)


def head_first_conv1d(qkv, weight, heads):
    """FSDPTurbo fixed-length SiLU convolution, returning [B,H,L,K]."""
    from fsdp_turbo.ops.npu.causal_conv1d_ascendc import AscendCCausalConv1dFunction

    output, _ = AscendCCausalConv1dFunction.apply(
        qkv, weight.to(qkv.dtype), heads, None, None, None, "silu"
    )
    return output


def dilated_conv1d(normed_TC, weight_C1W, *, dilation, seq_len, convolution=packed_conv1d):
    """Apply a packed SiLU convolution independently to each dilation phase."""
    if dilation < 1 or seq_len < 1:
        raise ValueError("dilation and seq_len must be positive")
    # Each dilation phase is an independent sequence. Pad only to the right.
    docs_BLC = normed_TC.unflatten(0, (-1, seq_len))
    padded_BLC = F.pad(docs_BLC, (0, 0, 0, -seq_len % dilation))
    stride = padded_BLC.size(1) // dilation
    phases_BPXC = padded_BLC.unflatten(1, (stride, dilation)).transpose(1, 2)
    packed_TC = phases_BPXC.flatten(0, 2)
    offsets = list(range(0, packed_TC.size(0) + 1, stride))
    output_TC = convolution(packed_TC, weight_C1W, offsets, fused_silu_grad=True)
    output_BLC = output_TC.unflatten(0, (-1, dilation, stride)).transpose(1, 2).flatten(1, 2)
    return output_BLC[:, :seq_len].reshape_as(normed_TC)


def cached_conv1d(
    x_TC,
    weight_CW,
    state,
    *,
    slots,
    starts,
    prefill,
    initial=None,
    pad_slot_id=-1,
    null_block_id=0,
):
    """Run local FLA prefill or single-step decode against caller-owned convolution state.

    The caller supplies cache slots and runtime sequence starts. FLA updates
    state in place. This inference path does not manage any request metadata.
    """
    from fla_npu.ops import ascendc

    weight_WC = weight_CW.T.contiguous()
    if prefill:
        return ascendc.causal_conv1d_fn(
            x_TC,
            weight_WC,
            None,
            conv_states=state,
            query_start_loc=starts,
            cache_indices=slots,
            has_initial_state=initial,
            activation="silu",
            pad_slot_id=pad_slot_id,
            null_block_id=null_block_id,
        )
    return ascendc.causal_conv1d_update(
        x_TC,
        state,
        weight_WC,
        bias=None,
        activation="silu",
        conv_state_indices=slots,
        query_start_loc=starts,
        max_query_len=1,
        null_block_id=null_block_id,
        out=torch.empty_like(x_TC, memory_format=torch.contiguous_format),
    )
