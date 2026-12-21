# Copyright (c) 2026 Tianjin University
# SPDX-License-Identifier: BSD-3-Clause
"""GDN training on Ascend950 with the FLA-NPU chunk-64 operators.

Adapted from TorchTitan-Ascend's GDN override. The public handler receives
normalized Q/K. Fused projections can request normalization inside the kernel.
"""

import torch
from torch.autograd.function import once_differentiable

from ._common import chunk_indices, host_offsets, require_a5, validate_chunk_options
from ._native import check_gdn_backward


class AscendChunkGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, beta, scale, offsets, layout, normalize):
        from fla_npu.ops import ascendc

        chunk_size = 64
        ctx.options = {
            "layout": layout,
            "chunk_size": chunk_size,
            "cu_seqlens": offsets,
            "chunk_indices": None
            if offsets is None
            else chunk_indices(tuple(offsets), chunk_size),
            "use_qk_l2norm_in_kernel": normalize,
        }
        ctx.scale = scale
        output, _, cumulative_gate, inverse, *cache = ascendc.chunk_gated_delta_rule_fwd(
            q, k, v, gate, beta, scale=scale, **ctx.options
        )
        if normalize:
            q, k, q_rstd, k_rstd = cache[-4:]
        else:
            q_rstd = k_rstd = None
        ctx.save_for_backward(q, k, v, cumulative_gate, beta, inverse, q_rstd, k_rstd)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        from fla_npu.ops import ascendc

        check_gdn_backward()
        *inputs, q_rstd, k_rstd = ctx.saved_tensors
        norms = (
            {"q_rstd": q_rstd, "k_rstd": k_rstd} if ctx.options["use_qk_l2norm_in_kernel"] else {}
        )
        dq, dk, dv, dbeta, dgate, *_ = ascendc.chunk_gated_delta_rule_bwd(
            *inputs, grad_output.contiguous(), ctx.scale, **norms, **ctx.options
        )
        return dq, dk, dv, dgate, dbeta, None, None, None, None


def chunk_gdn(
    q,
    k,
    v,
    gate,
    beta,
    initial_state,
    *,
    cu_seqlens,
    scale,
    output_final_state,
    kernel_options,
):
    require_a5(q.device)
    validate_chunk_options("chunk_gdn", initial_state, output_final_state, kernel_options)
    if q.shape[0] != 1 or q.shape[-1] != 128 or v.shape[-1] != 128:
        raise ValueError("Ascend chunk_gdn requires batch one and K=V=128")
    if q.dtype != torch.bfloat16:
        raise TypeError("Ascend chunk_gdn requires BF16 Q/K/V")
    if gate.dtype != torch.float32 or beta.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Ascend chunk_gdn requires FP32 gate and BF16 or FP32 beta")
    offsets = None if cu_seqlens is None else host_offsets(cu_seqlens, q.shape[1])
    output = AscendChunkGDN.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        gate.contiguous(),
        beta.float().contiguous(),
        scale,
        offsets,
        "BSND",
        False,
    )
    return output, None


def fused_gdn(q, k, v, gate, beta, *, cu_seqlens=None, head_first=False):
    """Normalize Q/K in FLA. Packed TND or dense BNSD projections, BSN gates."""
    scale = q.shape[-1] ** -0.5
    if head_first:
        if cu_seqlens is not None:
            raise ValueError("BNSD GDN does not support cu_seqlens")
        return AscendChunkGDN.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), gate, beta, scale, None, "BNSD", True
        )
    offsets = None if cu_seqlens is None else host_offsets(cu_seqlens, q.shape[0])
    inputs = [t.unsqueeze(0).contiguous() for t in (q, k, v, gate.float(), beta.float())]
    return AscendChunkGDN.apply(*inputs, scale, offsets, "BSND", True).squeeze(0)


def turbo_gdn(q, k, v, gate, beta, *, cu_seqlens=None, head_first=False):
    """Adapt packed TND or dense BNSD to FSDPTurbo's BSND kernel."""
    from fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc import (
        chunk_gated_delta_rule_ascendc,
    )

    if head_first:
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    else:
        q, k, v, gate, beta = (x.unsqueeze(0) for x in (q, k, v, gate, beta))
    output, _ = chunk_gated_delta_rule_ascendc(
        q, k, v, gate.float(), beta.float(), cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True
    )
    return output if head_first else output.squeeze(0)
