# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Window and compressed KV attention and native indexer gradients."""

from contextlib import nullcontext
from itertools import pairwise
from threading import local
from weakref import ref

import torch
from torch.nn import functional as F


def document_ranges(cu_q, cu_k):
    """Read all (query, key) offsets together. Preserve empty documents."""
    return pairwise(torch.stack((cu_q, cu_k), dim=1).tolist())


_last_lengths = local()


def _max_seqlens(cu_q, cu_k):
    # Reuse an immutable layout. An in-place repack can keep the same tensor
    # object while changing the largest document. Inference has no version.
    tracked = not cu_q.is_inference() and not cu_k.is_inference()
    if tracked:
        versions = (cu_q._version, cu_k._version)
        previous = getattr(_last_lengths, "entry", None)
        if previous is not None:
            q, k, saved, lengths = previous
            if q() is cu_q and k() is cu_k and versions == saved:
                return lengths
    lengths = tuple(torch.stack((cu_q.diff().max(), cu_k.diff().max())).tolist())
    if tracked:
        _last_lengths.entry = (ref(cu_q), ref(cu_k), versions, lengths)
    return lengths


# T = packed tokens, H = query heads, D = latent width, S = compressed entries,
# K = selected compressed slots. The original and compressed KV have one head.


def _get_cann_ops():
    from cann_ops_transformer import ops

    return ops


def _metadata(
    ops,
    device: torch.device,
    *,
    backward: bool,
    batch_size: int,
    num_heads: int,
    topk: int,
    compress_ratio: int,
    window_size: int,
    max_seqlen: int,
    max_seqlen_cmp: int,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cmp: torch.Tensor,
    residual: torch.Tensor | None,
):
    metadata_fn = ops.sparse_flash_mla_grad_metadata if backward else ops.sparse_flash_mla_metadata
    device_context = torch.npu.device(device) if device.type == "npu" else nullcontext()
    with device_context:
        return metadata_fn(
            num_heads_q=num_heads,
            num_heads_kv=1,
            head_dim=512,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen,
            max_seqlen_ori_kv=max_seqlen,
            max_seqlen_cmp_kv=max_seqlen_cmp,
            ori_topk=0,
            cmp_topk=topk,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=True,
        )


class _SparseFlashMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_THD,
        original_kv_TD,
        compressed_kv_SD,
        compressed_indices_T1K,
        attention_sink_H,
        softmax_scale,
        compress_ratio,
        window_size,
        cu_seqlens,
        cu_seqlens_cmp,
        backward_ratio_one_residual,
    ):
        ops = _get_cann_ops()
        sequence_lengths = torch.diff(cu_seqlens)
        residual = (
            None
            if compress_ratio == 1
            else torch.remainder(sequence_lengths, compress_ratio).to(torch.int32)
        )
        max_q, max_k_cmp = _max_seqlens(cu_seqlens, cu_seqlens_cmp)
        metadata_kwargs = {
            "batch_size": cu_seqlens.numel() - 1,
            "num_heads": query_THD.size(1),
            "topk": compressed_indices_T1K.size(-1),
            "compress_ratio": compress_ratio,
            "window_size": window_size,
            # Shared per-forward cache: one host sync per microbatch instead
            # of one per CSA2 layer.
            "max_seqlen": max_q,
            "max_seqlen_cmp": max_k_cmp,
        }
        metadata = _metadata(
            ops,
            query_THD.device,
            backward=False,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cmp=cu_seqlens_cmp,
            residual=residual,
            **metadata_kwargs,
        )
        output_THD, softmax_lse_TH = ops.sparse_flash_mla(
            query_THD,
            ori_kv=original_kv_TD,
            cmp_kv=compressed_kv_SD,
            cmp_sparse_indices=compressed_indices_T1K,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            query_THD,
            original_kv_TD,
            compressed_kv_SD,
            compressed_indices_T1K,
            attention_sink_H,
            output_THD,
            softmax_lse_TH,
            cu_seqlens,
            cu_seqlens_cmp,
        )
        ctx.metadata_kwargs = metadata_kwargs
        ctx.softmax_scale = softmax_scale
        ctx.residual = residual
        ctx.backward_ratio_one_residual = backward_ratio_one_residual
        ctx.mark_non_differentiable(softmax_lse_TH)
        return output_THD, softmax_lse_TH.squeeze(0)

    @staticmethod
    def backward(ctx, grad_output_THD, _grad_softmax_lse_TH):
        (
            query_THD,
            original_kv_TD,
            compressed_kv_SD,
            compressed_indices_T1K,
            attention_sink_H,
            output_THD,
            softmax_lse_TH,
            cu_seqlens,
            cu_seqlens_cmp,
        ) = ctx.saved_tensors
        residual = ctx.residual
        ops = _get_cann_ops()
        metadata = _metadata(
            ops,
            query_THD.device,
            backward=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cmp=cu_seqlens_cmp,
            residual=residual,
            **ctx.metadata_kwargs,
        )
        if residual is None and ctx.backward_ratio_one_residual:
            residual = cu_seqlens.new_zeros(cu_seqlens.numel() - 1)
        gradients = ops.sparse_flash_mla_grad(
            query_THD,
            grad_output_THD.contiguous(),
            output_THD,
            softmax_lse_TH,
            ori_kv=original_kv_TD,
            cmp_kv=compressed_kv_SD,
            ori_sparse_indices=None,
            cmp_sparse_indices=compressed_indices_T1K,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            seqused_q=None,
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            cmp_residual_kv=residual,
            ori_topk_length=None,
            cmp_topk_length=None,
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=ctx.softmax_scale,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=ctx.metadata_kwargs["window_size"] - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            cmp_ratio=ctx.metadata_kwargs["compress_ratio"],
        )
        grad_query, grad_original_kv, grad_compressed_kv, grad_sinks = gradients[:4]
        return (
            grad_query,
            grad_original_kv,
            grad_compressed_kv,
            None,
            grad_sinks,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def sparse_flash_mla(
    query_THD: torch.Tensor,
    original_kv_TD: torch.Tensor,
    compressed_kv_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    attention_sink_H: torch.Tensor,
    softmax_scale: float,
    compress_ratio: int,
    window_size: int,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cmp: torch.Tensor,
    backward_ratio_one_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run CSA2 without gathering KV slots or materializing dense logits."""
    topk = topk_indices_TK.size(-1)
    if topk == 0 or compressed_kv_SD.size(0) == 0:
        raise ValueError("SparseFlashMla CSA2 requires a non-empty compressed pool.")
    padded_topk = 512 if topk <= 512 else 1024
    if topk > padded_topk:
        raise ValueError("SparseFlashMla CSA2 supports at most 1024 indices.")
    if topk < padded_topk:
        topk_indices_TK = F.pad(topk_indices_TK, (0, padded_topk - topk), value=-1)
    return _SparseFlashMla.apply(
        query_THD.contiguous(),
        original_kv_TD.unsqueeze(1).contiguous(),
        compressed_kv_SD.unsqueeze(1).contiguous(),
        topk_indices_TK.unsqueeze(1).contiguous(),
        attention_sink_H.float().contiguous(),
        softmax_scale,
        compress_ratio,
        window_size,
        cu_seqlens,
        cu_seqlens_cmp,
        backward_ratio_one_residual,
    )


class _IndexerGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, indices, target, ratio):
        ctx.save_for_backward(query, key, weights, indices, target)
        ctx.ratio = ratio
        return query.new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, scale):
        from cann_ops_transformer import ops

        query, key, weights, indices, target = ctx.saved_tensors
        batch, length, heads, dim = query.shape
        residual = indices.new_full((batch,), length % ctx.ratio)
        attrs = {
            "cmp_residual_k": residual,
            "layout_q": "BSND",
            "layout_k": "BSND",
            "mask_mode": 3,
            "cmp_ratio": ctx.ratio,
        }
        metadata = ops.sparse_lightning_indexer_kl_loss_grad_metadata(
            heads,
            1,
            dim,
            batch_size=batch,
            max_seqlen_q=length,
            max_seqlen_k=key.size(1),
            topk=indices.size(-1),
            **attrs,
        )
        (
            grad_query,
            grad_key,
            grad_weights,
            _,
        ) = ops.sparse_lightning_indexer_kl_loss_grad(
            query,
            key,
            weights,
            indices,
            target,
            metadata=metadata,
            **attrs,
        )
        return (
            grad_query * scale,
            grad_key * scale,
            grad_weights * scale,
            None,
            None,
            None,
        )


def indexer_gradient(
    query_THD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_TH: torch.Tensor,
    indices_TK: torch.Tensor,
    target_TK: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Return a zero scalar carrying the selected student KL gradient."""
    return _IndexerGradient.apply(
        query_THD.unsqueeze(0).bfloat16().contiguous(),
        key_ND.unsqueeze(0).unsqueeze(2).bfloat16().contiguous(),
        weights_TH.unsqueeze(0).float().contiguous(),
        indices_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        target_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        ratio,
    )


def softmax_l1_norm(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    ratio: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Local-head mean of ``exp(qk * softmax_scale - attn_lse)`` over the selected
    compressed slots as fp32 ``[T, K]``, from ``SparseFlashMlaSoftmaxL1Norm``.

    ``H`` is the local main-attention head count of ``q_THD``/``attn_lse_TH``.
    ``topk_indices_TK`` holds document-local compressed-entry indices with -1
    in unusable slots, exactly as the Selector emits them; the kernel adds the
    per-document pool base itself.
    """
    from cann_ops_transformer import ops

    sequence_lengths = torch.diff(cu_seqlens)
    cu_seqlens_k = F.pad((sequence_lengths // ratio).cumsum(0, dtype=torch.int32), (1, 0))
    residual = None if ratio == 1 else torch.remainder(sequence_lengths, ratio).to(torch.int32)
    attrs = {
        "cu_seqlens_q": cu_seqlens,
        "cu_seqlens_k": cu_seqlens_k,
        "cmp_residual_k": residual,
        "layout_q": "TND",
        "layout_k": "TND",
        "mask_mode": 3,
        "cmp_ratio": ratio,
    }
    max_q, max_k_cmp = _max_seqlens(cu_seqlens, cu_seqlens_k)
    metadata = ops.sparse_flash_mla_softmax_l1_norm_metadata(
        q_THD.size(1),
        1,
        q_THD.size(-1),
        batch_size=cu_seqlens.numel() - 1,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k_cmp,
        topk=topk_indices_TK.size(-1),
        **attrs,
    )
    sparse_indices_T1K = topk_indices_TK.int().unsqueeze(1).contiguous()
    p_TK = ops.sparse_flash_mla_softmax_l1_norm(
        q_THD,
        cmp_k_SD.unsqueeze(1),
        attn_lse_TH.unsqueeze(0),
        sparse_indices=sparse_indices_T1K,
        metadata=metadata,
        softmax_scale=softmax_scale,
        **attrs,
    )
    return p_TK.squeeze(1)


def get_compressor():
    """Resolve the optional CANN implementation once at layer construction."""
    return _get_cann_ops().compressor


def compressor_pool(kernel, x_TD, wkv_KD, wgate_KD, token_GR, *, ratio):
    head_dim = wkv_KD.size(0)
    if token_GR is not None:
        x_TD = x_TD[token_GR].flatten(0, 1)
    # Forward-local scratch also makes replay independent of earlier calls.
    block_size = 1024
    num_blocks = (x_TD.shape[0] + block_size - 1) // block_size
    state_cache = x_TD.new_zeros((num_blocks + 1, block_size, 2 * head_dim), dtype=torch.float32)
    block_table = torch.arange(1, num_blocks + 1, dtype=torch.int32, device=x_TD.device).unsqueeze(
        0
    )
    ape_RK = x_TD.new_zeros((ratio, head_dim), dtype=torch.float32)
    start_pos_B = torch.zeros(1, dtype=torch.int32, device=x_TD.device)
    pooled_BGK = kernel(
        x_TD.unsqueeze(0).contiguous(),
        wkv_KD.to(x_TD.dtype),
        wgate_KD.to(x_TD.dtype),
        state_cache,
        ape_RK,
        ratio,
        state_block_table=block_table,
        start_pos=start_pos_B,
        coff=1,
        cache_mode=1,
    )
    return pooled_BGK.squeeze(0)
