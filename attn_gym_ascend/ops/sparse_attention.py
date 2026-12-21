# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Absorbed sparse flash attention and expanded masked attention, including backward."""

import torch

from .sparse import safe_local_indices

_CAUSAL = 3
_ABSORBED_MLA = 2
_TOKEN_BLOCK = 1


class _SparseFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, q_tail, k_tail, indices, cu_q, cu_k, scale):
        import torch_npu

        out, maximum, total = torch_npu.npu_sparse_flash_attention(
            q,
            kv,
            kv,
            indices,
            scale,
            actual_seq_lengths_query=cu_q,
            actual_seq_lengths_kv=cu_k,
            query_rope=q_tail,
            key_rope=k_tail,
            sparse_block_size=_TOKEN_BLOCK,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=_CAUSAL,
            attention_mode=_ABSORBED_MLA,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(q, kv, q_tail, k_tail, indices, cu_q, cu_k, out, maximum, total)
        ctx.scale = scale
        ctx.mark_non_differentiable(maximum, total)
        return out, maximum, total

    @staticmethod
    def backward(ctx, d_out, _d_maximum, _d_total):
        import torch_npu

        (
            q,
            kv,
            q_tail,
            k_tail,
            indices,
            cu_q,
            cu_k,
            out,
            maximum,
            total,
        ) = ctx.saved_tensors
        dq, dk, dv, dq_tail, dk_tail = torch_npu.npu_sparse_flash_attention_grad(
            q,
            kv,
            kv,
            indices,
            d_out.contiguous(),
            out,
            maximum,
            total,
            ctx.scale,
            _TOKEN_BLOCK,
            query_rope=q_tail,
            key_rope=k_tail,
            actual_seq_qlen=cu_q,
            actual_seq_kvlen=cu_k,
            layout="TND",
            sparse_mode=_CAUSAL,
            attention_mode=_ABSORBED_MLA,
        )
        # Passing value=None on CANN 9.2 and 9.3 drops the value contribution.
        dkv = (dk.float() + dv.float()).to(kv.dtype)
        return dq, dkv, dq_tail, dk_tail, None, None, None, None


def sparse_attention(q, kv, query_rope, key_rope, indices, cu_q, cu_k, scale):
    """Token-major latent Q and shared KV, separate RoPE, packed global Top-K."""
    top_k = indices.size(1)
    if not 1024 <= top_k <= 8192 or top_k % 1024:
        raise ValueError("SFAG requires Top-K to be a multiple of 1024 up to 8192.")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("SFA requires BF16 or FP16 Ascend tensors.")
    local, empty, _ = safe_local_indices(indices, cu_q, cu_k)
    out, maximum, total = _SparseFlashAttention.apply(
        q.contiguous(),
        kv.unsqueeze(1).contiguous(),
        query_rope.contiguous(),
        key_rope.unsqueeze(1).contiguous(),
        local.unsqueeze(1).contiguous(),
        cu_q[1:].contiguous(),
        cu_k[1:].contiguous(),
        scale,
    )
    lse = (maximum[0] + total[0].log()).masked_fill(empty[:, None], -torch.inf)
    return out.masked_fill(empty[:, None, None], 0), lse


def selected_key_mask(indices_TK, *, num_keys):
    valid_TK = indices_TK >= 0
    empty_T = ~valid_TK.any(dim=-1)
    # Use a sentinel column so repeated invalid slots cannot mask a valid key 0.
    mask_TS = torch.ones(
        (indices_TK.size(0), num_keys + 1), dtype=torch.bool, device=indices_TK.device
    )
    mask_TS.scatter_(1, indices_TK.masked_fill(~valid_TK, num_keys).long(), False)
    # Give FA a finite softmax for empty rows. The caller zeros their outputs.
    mask_TS[:, 0] &= ~empty_T
    return mask_TS[:, :num_keys].contiguous(), empty_T


@torch.library.custom_op("attn_gym_ascend::masked_dsa_attention", mutates_args=())
def masked_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu

    out, maximum, total, *_ = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.size(2),
        "BSND",
        atten_mask=mask,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        next_tockens=0,
    )
    return out, maximum, total


@masked_attention.register_fake
def _fake(q, k, v, mask, scale):
    stat = (q.size(0), q.size(2), q.size(1), 8)
    return (
        q.new_empty((*q.shape[:-1], v.size(-1))),
        q.new_empty(stat, dtype=torch.float32),
        q.new_empty(stat, dtype=torch.float32),
    )


def _setup_context(ctx, inputs, output):
    q, k, v, mask, ctx.scale = inputs
    out, maximum, total = output
    ctx.mark_non_differentiable(maximum, total)
    ctx.save_for_backward(q, k, v, mask, out, maximum, total)


def _backward(ctx, grad_out, _grad_maximum, _grad_total):
    import torch_npu

    q, k, v, mask, out, maximum, total = ctx.saved_tensors
    dq, dk, dv, *_ = torch_npu.npu_fusion_attention_grad(
        q,
        k,
        v,
        grad_out.contiguous(),
        q.size(2),
        "BSND",
        atten_mask=mask,
        scale_value=ctx.scale,
        softmax_max=maximum,
        softmax_sum=total,
        attention_in=out,
        keep_prob=1.0,
        sparse_mode=0,
        next_tockens=0,
    )
    return dq, dk, dv, None, None


masked_attention.register_autograd(_backward, setup_context=_setup_context)
