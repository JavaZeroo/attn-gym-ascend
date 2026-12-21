# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# The gather logic is adapted from torchtitan_ascend/models/kimi_k3_1/dsa.py.
# SPDX-License-Identifier: BSD-3-Clause
"""Packed Top-K translation and differentiable scoring on local projections."""

import torch


def validate_indexer(heads, width, topk):
    if width != 128 or heads not in (8, 16, 24, 32, 64):
        raise ValueError("Ascend lightning_indexer requires D=128 and 8/16/24/32/64 heads")
    if topk < 0 or (topk > 2048 and (topk > 8192 or topk % 1024)):
        raise ValueError(
            "Ascend lightning_indexer requires topk <= 2048 or multiples of 1024 up to 8192"
        )


@torch.no_grad()
def packed_topk(q, k, weights, topk, q_ends, k_ends):
    """TND causal selection. Queries are right aligned to each visible key span.

    Cumulative ends exclude the leading zero, cover the physical input, and
    may repeat. Output indices are local to each document. CP and cache
    management live outside this function.
    """
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("Ascend lightning_indexer requires BF16 or FP16")
    validate_indexer(q.shape[1], q.shape[2], topk)
    if topk == 0:
        return q.new_empty((q.shape[0], 0), dtype=torch.int32)

    import torch_npu

    ids, _ = torch_npu.npu_lightning_indexer(
        q.contiguous(),
        k.unsqueeze(1).contiguous(),
        weights.to(q.dtype).contiguous(),
        actual_seq_lengths_query=q_ends.contiguous(),
        actual_seq_lengths_key=k_ends.contiguous(),
        layout_query="TND",
        layout_key="TND",
        sparse_count=topk,
        sparse_mode=3,
        return_value=False,
    )
    return ids[:, 0, :topk]


def document_ids(offsets: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(offsets[1:], positions, right=True, out_int32=True)


def gather_selected_rows(source_SD: torch.Tensor, indices_TK: torch.Tensor) -> torch.Tensor:
    # Keep masked slots spread across rows: a long repeated padding index can
    # lose that row's FP32 gradient in the Ascend index_select backward kernel.
    padding_T = torch.arange(indices_TK.size(0), device=indices_TK.device)
    padding_T = padding_T.clamp_max(source_SD.size(0) - 1)
    safe_TK = torch.where(torch.ge(indices_TK, 0), indices_TK, padding_T[:, None])
    return source_SD.index_select(0, safe_TK.long().flatten()).unflatten(0, indices_TK.shape)


def selected_index_scores(
    q_THDi: torch.Tensor,
    k_SDi: torch.Tensor,
    weights_TH: torch.Tensor,
    indices_TK: torch.Tensor,
) -> torch.Tensor:
    # Only selected scores need gradients for distillation.
    # Gather in FP32 so repeated keys accumulate their gradients before
    # the cast to the projection dtype, matching dense scoring.
    selected_keys_TKDi = gather_selected_rows(k_SDi.float(), indices_TK)
    selected_logits_THK = torch.einsum("thd,tkd->thk", q_THDi.float(), selected_keys_TKDi)
    return (
        selected_logits_THK.relu()
        .mul(weights_TH.float().unsqueeze(-1))
        .sum(dim=1)
        .masked_fill(indices_TK < 0, -torch.inf)
    )


def unpack_topk(
    local_TK: torch.Tensor,
    q_THDi: torch.Tensor,
    k_TDi: torch.Tensor,
    weights_TH: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    return_scores: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Map document-local IDs to packed positions before differentiable scoring."""
    positions = torch.arange(q_THDi.size(0), dtype=torch.int32, device=cu_q.device)
    docs = document_ids(cu_q, positions)
    offsets_T = cu_k.index_select(0, docs)
    local_TK = local_TK[:, : k_TDi.size(0)]
    valid_TK = torch.ge(local_TK, 0) & (positions < cu_q[-1])[:, None]
    if padding_mask_T is not None:
        # Packed loaders represent padding as separate document segments.
        torch._assert_async(
            torch.eq(
                padding_mask_T,
                padding_mask_T.index_select(
                    0, cu_q.index_select(0, docs).clamp_max(q_THDi.size(0) - 1)
                ),
            ).all(),
            "Lightning Indexer requires document-aligned padding.",
        )
        valid_TK = valid_TK & ~padding_mask_T[:, None]
    indices_TK = (local_TK + offsets_T[:, None]).masked_fill(~valid_TK, -1)
    scores_TK = None
    if return_scores:
        scores_TK = selected_index_scores(q_THDi, k_TDi, weights_TH, indices_TK)
    return indices_TK, scores_TK


def local_sparse_indices(
    indices_TK: torch.Tensor,
    valid_TK: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return document-local key indices, empty rows, and query positions."""
    empty_T = ~valid_TK.any(dim=-1)
    positions_T = torch.arange(indices_TK.size(0), device=indices_TK.device, dtype=torch.int32)
    docs_T = document_ids(cu_q, positions_T).clamp_max(cu_q.numel() - 2)
    offsets_T = cu_k.index_select(0, docs_T)
    local_TK = (indices_TK - offsets_T[:, None]).masked_fill(~valid_TK, -1)
    # The key segment can be longer than the query segment (a remote prefix is
    # prepended to keys), so queries are right-aligned with the key segment to
    # map each one onto its correct key.
    query_ends = cu_q.index_select(0, docs_T + 1)
    key_ends = cu_k.index_select(0, docs_T + 1)
    return local_TK, empty_T, key_ends - offsets_T - (query_ends - positions_T)


def safe_local_indices(indices, cu_q, cu_k, padding=None):
    """Supply finite causal keys for empty rows before masking their outputs."""
    valid = indices >= 0
    if padding is not None:
        valid = valid & ~padding[:, None]
    local, empty, positions = local_sparse_indices(indices, valid, cu_q, cu_k)
    counts = (positions + 1).clamp(1, local.size(1))
    slots = torch.arange(local.size(1), device=local.device, dtype=torch.int32)
    safe = slots.expand_as(local).masked_fill(slots >= counts[:, None], -1)
    return torch.where(empty[:, None], safe, local).int(), empty, counts
