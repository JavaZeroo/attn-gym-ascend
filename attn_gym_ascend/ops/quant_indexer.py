# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd.
#
"""QuantLightningIndexer and QuantSparseLightningIndexer for CSA2."""

import math

import torch
from torch.nn import functional as F

from .compressed import document_ranges

_MX_BLOCK_SIZE = 32
_MAX_CANDIDATE_BLOCKS = 2048

# T = packed tokens, L = document tokens, N = document compressed entries,
# H = indexer heads, D = indexer width, K = selected slots.


def _pack_mxfp4(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    if value.shape[-1] != 128 or value.device.type != "npu":
        raise ValueError("MXFP4 lightning indexer requires NPU tensors with D=128.")
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous(),
        axis=-1,
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=_MX_BLOCK_SIZE,
        round_mode="rint",
        scale_alg=2,
        dst_type_max=0.0,
    )
    return (
        data.view(torch.uint8).reshape(*value.shape[:-1], value.shape[-1] // 2).contiguous(),
        scale.view(torch.uint8).reshape(*value.shape[:-1], value.shape[-1] // 64, 2).contiguous(),
    )


def _make_paged_key(key_ND: torch.Tensor, page_size: int):
    if page_size <= 0 or page_size > 1024 or page_size % 16:
        raise ValueError("QLI page_size must be a multiple of 16 in [16, 1024].")
    key_length = key_ND.size(0)
    pages = math.ceil(key_length / page_size)
    padded = F.pad(key_ND.unsqueeze(0), (0, 0, 0, pages * page_size - key_length))
    paged = padded.reshape(pages, page_size, 1, 128)
    packed_key, key_scale = _pack_mxfp4(paged)
    block_table = torch.arange(pages, dtype=torch.int32, device=key_ND.device).reshape(1, pages)
    return packed_key, key_scale, block_table


def _pack_sparse_key(key: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    pages, page_size = key.shape[:2]
    return torch.cat(
        (
            key.reshape(pages, page_size // 8, 512),
            scale.reshape(pages, page_size // 8, 32),
        ),
        dim=-1,
    ).contiguous()


def _candidate_ids_from_mask(
    candidates_LN: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert document-local boolean blocks to the fixed QSLI representation."""
    length, key_length = candidates_LN.shape
    num_blocks = math.ceil(key_length / block_size)
    padded = F.pad(candidates_LN, (0, -key_length % block_size), value=False)
    blocks_LB = padded.reshape(length, num_blocks, block_size).any(dim=-1)
    ids_B = torch.arange(num_blocks, device=candidates_LN.device, dtype=torch.int32)
    ordered_LB = torch.where(blocks_LB, ids_B, num_blocks).sort(dim=-1).values
    ordered_LB = ordered_LB.masked_fill(ordered_LB == num_blocks, -1)
    if num_blocks > _MAX_CANDIDATE_BLOCKS:
        raise ValueError("QSLI supports at most 2048 candidate blocks per row.")
    indices = F.pad(
        ordered_LB.unsqueeze(1), (0, _MAX_CANDIDATE_BLOCKS - num_blocks), value=-1
    ).int()
    lengths = blocks_LB.sum(dim=-1, dtype=torch.int32).reshape(length, 1)
    return indices.contiguous(), lengths.contiguous()


def _mask_from_candidate_ids(
    candidates,
    lengths,
    *,
    num_queries: int,
    key_length: int,
    block_size: int,
) -> torch.Tensor:
    """Convert QLI block IDs to the model's document-local boolean mask."""
    num_blocks = math.ceil(key_length / block_size)
    ids = candidates.reshape(num_queries, -1).long()
    counts = lengths.reshape(num_queries, 1)
    valid = torch.lt(torch.arange(ids.size(1), device=ids.device).unsqueeze(0), counts)
    slots = torch.where(valid, ids.clamp_min(0).clamp_max(num_blocks - 1), num_blocks)
    selected = ids.new_zeros(num_queries, num_blocks + 1, dtype=torch.bool)
    selected.scatter_(1, slots, True)
    selected = selected[:, :num_blocks]
    return (
        selected.repeat_interleave(block_size, dim=-1)[:, :key_length]
        if key_length
        else selected.new_zeros(num_queries, 0)
    )


def _quant_select(
    query_LHD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_LH: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    page_size: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    candidate_mask: torch.Tensor | None,
):
    """Run one document through QLI or QSLI with document-local outputs."""
    length, num_heads, head_dim = query_LHD.shape
    key_length = key_ND.size(0)
    if (num_heads, head_dim) != (32, 128):
        raise ValueError("QLI/QSLI require indexer geometry 32x128.")
    if not 1 <= topk <= 8192:
        raise ValueError("QLI/QSLI require Top-K in [1, 8192].")
    packed_query, query_scale = _pack_mxfp4(query_LHD)
    packed_key, key_scale, block_table = _make_paged_key(key_ND, page_size)
    cu_q = torch.tensor([0, length], dtype=torch.int32, device=query_LHD.device)
    used_q = torch.tensor([length], dtype=torch.int32, device=query_LHD.device)
    used_k = torch.tensor([length // compress_ratio], dtype=torch.int32, device=query_LHD.device)
    residual = used_q.remainder(compress_ratio) if compress_ratio != 1 else None
    sequence_kwargs = {
        "cu_seqlens_q": cu_q,
        "seqused_q": used_q,
        "seqused_k": used_k,
        "cmp_residual_k": residual,
        "max_seqlen_q": length,
        "mask_mode": 3,
        "cmp_ratio": compress_ratio,
        "layout_q": "TND",
        "layout_k": "PA_BBND",
    }
    metadata_kwargs = dict(
        **sequence_kwargs,
        batch_size=1,
        max_seqlen_k=key_length,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=topk,
    )
    common_kwargs = dict(
        **sequence_kwargs,
        block_table=block_table,
        output_idx_offset=torch.zeros(length, 1, dtype=torch.int32, device=query_LHD.device),
        return_value=False,
    )
    weights = weights_LH.float().contiguous()
    # The ``ops`` arena package (cannbot-dsl-ops 0.3.0) packages the QLI/QSLI
    # entry points and metadata builders; importing it lazily keeps module
    # import CPU-safe.
    from ops.quant_lightning_indexer import quant_lightning_indexer
    from ops.quant_lightning_indexer_metadata import quant_lightning_indexer_metadata
    from ops.quant_sparse_lightning_indexer import quant_sparse_lightning_indexer
    from ops.quant_sparse_lightning_indexer_metadata import (
        quant_sparse_lightning_indexer_metadata,
    )

    if candidate_mask is None:
        metadata = quant_lightning_indexer_metadata(
            **metadata_kwargs,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
        )
        indices, _, candidates, candidate_lengths = quant_lightning_indexer(
            packed_query,
            packed_key,
            weights,
            query_scale,
            key_scale,
            topk=topk,
            quant_mode=1,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            metadata=metadata,
            **common_kwargs,
        )
        if candidate_topk_blocks <= 0:
            candidates = candidate_lengths = None
    else:
        candidate_indices, candidate_lengths = _candidate_ids_from_mask(
            candidate_mask, candidate_block_size
        )
        metadata = quant_sparse_lightning_indexer_metadata(
            candidate_lengths,
            **metadata_kwargs,
            quant_mode=1,
            candidate_block_size=candidate_block_size,
        )
        indices, _ = quant_sparse_lightning_indexer(
            packed_query,
            _pack_sparse_key(packed_key, key_scale),
            weights,
            query_scale,
            candidate_indices,
            candidate_lengths,
            descale_k=None,
            topk=topk,
            quant_mode=1,
            candidate_block_size=candidate_block_size,
            metadata=metadata,
            **common_kwargs,
        )
        candidates = candidate_lengths = None
    return indices.reshape(length, topk), candidates, candidate_lengths


def select_documents(
    idx_q,
    idx_k,
    weights,
    cu_seqlens,
    cu_seqlens_k,
    *,
    topk,
    index_topk,
    compress_ratio,
    page_size,
    candidate_topk_blocks,
    candidate_block_size,
    candidates=None,
    produce_candidates=False,
    consume_candidates=False,
):
    """Select document-local entries and optionally produce or consume block masks."""
    if consume_candidates and candidates is None:
        raise ValueError("Reindex with a candidate pool requires the source mask")
    if produce_candidates and candidates is None:
        candidates = torch.zeros(
            idx_q.size(0), idx_k.size(0), dtype=torch.bool, device=idx_q.device
        )
    selected_rows = []
    for (query_start, key_start), (query_end, key_end) in document_ranges(
        cu_seqlens, cu_seqlens_k
    ):
        length = query_end - query_start
        key_length = key_end - key_start
        if topk == 0:
            selected = idx_k.new_empty(length, 0, dtype=torch.int32)
        elif key_length == 0:
            # Match the fused rows' fixed kernel width so torch.cat
            # succeeds; the final slice restores the reference width.
            selected = idx_k.new_full((length, index_topk), -1, dtype=torch.int32)
        else:
            candidate_mask = (
                candidates[query_start:query_end, key_start:key_end]
                if consume_candidates
                else None
            )
            selected, block_ids, block_lengths = _quant_select(
                idx_q[query_start:query_end],
                idx_k[key_start:key_end],
                weights[query_start:query_end],
                topk=index_topk,
                compress_ratio=compress_ratio,
                page_size=page_size,
                candidate_topk_blocks=(candidate_topk_blocks if produce_candidates else -1),
                candidate_block_size=(
                    candidate_block_size if (produce_candidates or consume_candidates) else -1
                ),
                candidate_mask=candidate_mask,
            )
            if produce_candidates:
                candidates[query_start:query_end, key_start:key_end] = _mask_from_candidate_ids(
                    block_ids,
                    block_lengths,
                    num_queries=length,
                    key_length=key_length,
                    block_size=candidate_block_size,
                )
        selected_rows.append(selected)
    topk_indices = (
        torch.cat(selected_rows) if selected_rows else idx_k.new_empty(0, topk, dtype=torch.int32)
    )
    topk_indices = topk_indices.sort(dim=-1, descending=True).values
    if topk_indices.size(-1) > topk:
        topk_indices = topk_indices[:, :topk]
    return topk_indices, candidates
