# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unweighted sparse indexer KL with detached teacher statistics."""

import math

import torch
from torch.nn import functional as F

from .sparse import safe_local_indices


def indexer_kl_grads(
    qi_TID,
    ki_TD,
    weights_TI,
    q_THL,
    k_TL,
    qr_THR,
    kr_TR,
    indices_TK,
    lse_TH,
    cu_q,
    cu_k,
    padding_T,
    num_heads,
    native_heads,
    scale,
):
    import torch_npu

    if q_THL.size(1) != num_heads:
        raise ValueError("Indexer KL requires all configured teacher heads.")
    local_TK, empty_T, counts_T = safe_local_indices(indices_TK, cu_q, cu_k, padding_T)

    # Empty rows have uniform teacher and student distributions.
    qi_TID = qi_TID.masked_fill(empty_T[:, None, None], 0)
    weights_TI = weights_TI.masked_fill(empty_T[:, None], 0)
    maximum_TH = torch.where(empty_T[:, None], counts_T.float().log()[:, None], lse_TH)
    # The kernel averages over padded heads. Preserve the mass of the real heads.
    maximum_TH = maximum_TH - math.log(native_heads / num_heads)
    pad = native_heads - num_heads
    maximum_TG = F.pad(maximum_TH, (0, pad), value=torch.inf)
    q_TGL = F.pad(q_THL, (0, 0, 0, pad)).masked_fill_(empty_T[:, None, None], 0)
    qr_TGR = F.pad(qr_THR, (0, 0, 0, pad)).masked_fill_(empty_T[:, None, None], 0)
    dq_TID, dk_T1D, dw_TI, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
        q_TGL.contiguous(),
        k_TL.unsqueeze(1).contiguous(),
        qi_TID.contiguous(),
        ki_TD.unsqueeze(1).contiguous(),
        weights_TI.contiguous(),
        local_TK.unsqueeze(1).contiguous(),
        maximum_TG.unsqueeze(0).contiguous(),
        torch.ones_like(maximum_TG).unsqueeze(0),
        scale,
        query_rope=qr_TGR.contiguous(),
        key_rope=kr_TR.unsqueeze(1).contiguous(),
        actual_seq_qlen=cu_q[1:].tolist(),
        actual_seq_klen=cu_k[1:].tolist(),
        layout="TND",
        sparse_mode=3,
    )
    return (
        dq_TID.masked_fill(empty_T[:, None, None], 0),
        dk_T1D.squeeze(1),
        dw_TI.masked_fill(empty_T[:, None], 0),
        loss.sum(),
    )


class IndexerKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel, grad_divisor, qi_TID, ki_TD, weights_TI, *teacher_inputs):
        dq_TID, dk_TD, dw_TI, loss = kernel(qi_TID, ki_TD, weights_TI, *teacher_inputs)
        ctx.save_for_backward(dq_TID, dk_TD, dw_TI)
        ctx.num_teacher_inputs = len(teacher_inputs)
        ctx.grad_divisor = grad_divisor
        return loss

    @staticmethod
    def backward(ctx, gradient):
        dq_TID, dk_TD, dw_TI = ctx.saved_tensors
        # Scale the gradient only. The reported loss is always the raw sum.
        if ctx.grad_divisor > 1:
            gradient = gradient / ctx.grad_divisor
        return (
            None,
            None,
            dq_TID * gradient,
            dk_TD * gradient,
            dw_TI * gradient,
            *([None] * ctx.num_teacher_inputs),
        )


@torch.library.custom_op("attn_gym_ascend::dsa_indexer_kl_region", mutates_args=())
def indexer_kl_region(
    qi_TID: torch.Tensor,
    ki_TD: torch.Tensor,
    weights_TI: torch.Tensor,
    query_THE: torch.Tensor,
    key_TL: torch.Tensor,
    key_TR: torch.Tensor,
    key_weight_HNL: torch.Tensor,
    selected_TK: torch.Tensor,
    maximum_TH: torch.Tensor,
    total_TH: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    padding_T: torch.Tensor | None,
    num_heads: int,
    native_heads: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    content_THN, query_rope_THR = query_THE.split(
        (key_weight_HNL.size(1), key_TR.size(-1)), dim=-1
    )
    query_THL = torch.einsum("thd,hdl->thl", content_THN, key_weight_HNL)
    return indexer_kl_grads(
        qi_TID,
        ki_TD,
        weights_TI,
        query_THL,
        key_TL,
        query_rope_THR,
        key_TR,
        selected_TK,
        maximum_TH + total_TH.log(),
        cu_q,
        cu_k,
        padding_T,
        num_heads,
        native_heads,
        scale,
    )


@indexer_kl_region.register_fake
def _fake(
    qi_TID,
    ki_TD,
    weights_TI,
    query_THE,
    key_TL,
    key_TR,
    key_weight_HNL,
    selected_TK,
    maximum_TH,
    total_TH,
    cu_q,
    cu_k,
    padding_T,
    num_heads,
    native_heads,
    scale,
):
    return (
        torch.empty_like(qi_TID),
        torch.empty_like(ki_TD),
        torch.empty_like(weights_TI),
        maximum_TH.new_empty(()),
    )
