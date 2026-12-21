# SPDX-License-Identifier: BSD-3-Clause
"""Dispatch gather attention, specializing pure windows with a shared latent sink.

Adapted from TorchTitan-Ascend's DeepSeek V4.1 SparseFlashMLA wrapper.
"""

import torch
from torch.autograd.function import once_differentiable

from ._common import require_a5


def _options(q, offsets, window, *, backward):
    from cann_ops_transformer import ops

    build = ops.sparse_flash_mla_grad_metadata if backward else ops.sparse_flash_mla_metadata
    params = {
        "cu_seqlens_q": offsets,
        "cu_seqlens_ori_kv": offsets,
        "layout_q": "TND",
        "layout_kv": "TND",
        "cmp_ratio": 1,
        "ori_mask_mode": 4,
        "ori_win_left": window - 1,
        "ori_win_right": 0,
    }
    # Tensor capacity bounds every document and avoids reading device offsets.
    params["metadata"] = build(
        num_heads_q=q.size(1),
        num_heads_kv=1,
        head_dim=q.size(2),
        batch_size=offsets.numel() - 1,
        max_seqlen_q=q.size(0),
        max_seqlen_ori_kv=q.size(0),
        max_seqlen_cmp_kv=0,
        ori_topk=0,
        cmp_topk=0,
        cmp_mask_mode=0,
        has_ori_kv=True,
        has_cmp_kv=False,
        **params,
    )
    return params


class AscendWindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, sink, offsets, scale, window, sparse_kv):
        from cann_ops_transformer import ops

        out, lse = ops.sparse_flash_mla(
            q,
            ori_kv=kv,
            sinks=sink,
            softmax_scale=scale,
            return_softmax_lse=True,
            **_options(q, offsets, window, backward=False),
        )
        # The specialized kernel never reads the empty pool. Keep it in the
        # autograd signature even when it is an independent leaf.
        ctx.sparse_shape = sparse_kv.shape if ctx.needs_input_grad[-1] else None
        ctx.scale, ctx.window = scale, window
        ctx.save_for_backward(q, kv, sink, offsets, out, lse)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, _grad_lse):
        from cann_ops_transformer import ops

        q, kv, sink, offsets, out, lse = ctx.saved_tensors
        dq, dkv, _, dsink, *_ = ops.sparse_flash_mla_grad(
            q,
            grad_out.contiguous(),
            out,
            lse,
            ori_kv=kv,
            sinks=sink,
            softmax_scale=ctx.scale,
            **_options(q, offsets, ctx.window, backward=True),
        )
        dsparse = dkv.new_empty(ctx.sparse_shape) if ctx.sparse_shape is not None else None
        return dq, dkv, dsink, None, None, None, dsparse


def gather_attn(
    query,
    local_kv,
    sparse_kv,
    kv_indices,
    *,
    attention_sink,
    sliding_window_size,
    cu_seqlens,
    cu_seqlens_k,
    kernel_options,
    scale,
    return_aux,
    local_v,
    sparse_v,
):
    from attn_gym.sparse import GatherAttnAux

    q = query[0] if isinstance(query, tuple) else query
    require_a5(q.device)
    if kernel_options:
        raise ValueError("Ascend gather_attn does not accept kernel options")
    if q.dtype != torch.bfloat16:
        raise TypeError("Ascend gather_attn requires BF16")
    batch, _, tokens, width = q.shape
    pure_window = (
        isinstance(query, torch.Tensor)
        and local_kv is not None
        and sliding_window_size > 0
        and batch == 1
        and width == 512
        and local_kv.size(1) == 1
        and attention_sink is not None
        and not sparse_kv.size(2)
        and not kv_indices.size(2)
        and local_v is None
        and sparse_v is None
    )
    if not pure_window:
        from .ops.gather import gather

        out, lse = gather(
            query,
            local_kv,
            sparse_kv,
            kv_indices,
            attention_sink,
            sliding_window_size,
            cu_seqlens,
            cu_seqlens_k,
            scale,
            local_v,
            sparse_v,
        )
        if return_aux is None:
            return out
        return out, GatherAttnAux(lse=lse if return_aux.lse else None)

    # TND consumes whole documents. Isolate any inactive suffix in one extra
    # document. The sparse offsets describe an empty pool in this variant.
    if cu_seqlens is None:
        offsets = query.new_tensor([0, tokens], dtype=torch.int32)
    else:
        offsets = torch.cat((cu_seqlens, cu_seqlens.new_full((1,), tokens)))
    out, lse = AscendWindowAttention.apply(
        query[0].transpose(0, 1).contiguous(),
        local_kv[0].transpose(0, 1).contiguous(),
        attention_sink.float().contiguous(),
        offsets,
        scale,
        sliding_window_size,
        sparse_kv,
    )
    result = out.transpose(0, 1).unsqueeze(0)
    if return_aux is None:
        return result
    return result, GatherAttnAux(lse=lse.transpose(1, 2) if return_aux.lse else None)
