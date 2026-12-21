# SPDX-License-Identifier: BSD-3-Clause
"""Local causal Top-K over whole documents on Ascend 950."""

import torch
from torch.nn import functional as F

from ._common import require_a5
from .ops.sparse import packed_topk, validate_indexer


@torch.library.custom_op("attn_gym_ascend::block_indexer", mutates_args=())
def _select(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cu: torch.Tensor,
    cu_k: torch.Tensor,
    topk: int,
    ratio: int,
) -> torch.Tensor:
    from cann_ops_transformer import ops

    # Right-aligned masking must account for each document's incomplete
    # final block. A single global remainder shifts causal visibility.
    tail = (cu[1:] - cu[:-1]).remainder(ratio) if ratio > 1 else None
    options = {
        "cu_seqlens_q": cu,
        "cu_seqlens_k": cu_k,
        "cmp_residual_k": tail,
        "layout_q": "TND",
        "layout_k": "TND",
        "mask_mode": 3,
        "cmp_ratio": ratio,
    }
    meta = ops.lightning_indexer_metadata(
        q.size(1),
        1,
        q.size(2),
        topk,
        batch_size=cu.numel() - 1,
        max_seqlen_q=q.size(0),
        max_seqlen_k=k.size(0),
        **options,
    )
    indices, _ = ops.lightning_indexer(
        q.contiguous(),
        k.unsqueeze(1).contiguous(),
        weights.float().contiguous(),
        topk,
        metadata=meta,
        **options,
    )
    return indices[:, 0, :topk].contiguous()


@_select.register_fake
def _fake_select(q, k, weights, cu, cu_k, topk, ratio):
    return q.new_empty((q.size(0), topk), dtype=torch.int32)


@torch.no_grad()
def lightning_indexer(
    q,
    k,
    weights,
    topk,
    *,
    causal,
    compress_ratio,
    cu_seqlens,
    cu_seqlens_k,
    scales,
    kernel_options,
):
    require_a5(q.device)
    if not causal or scales is not None:
        raise ValueError("Ascend lightning_indexer requires causal, unscaled inputs")
    if kernel_options:
        raise ValueError("Ascend lightning_indexer does not accept kernel options")
    if torch.are_deterministic_algorithms_enabled():
        raise NotImplementedError("Ascend Top-K cannot guarantee deterministic tie breaking")
    batch, tokens, heads, width = q.shape
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Ascend lightning_indexer requires BF16 or FP16")
    if width not in (64, 128):
        raise ValueError("Ascend lightning_indexer requires D=64 or 128")
    # LightningIndexerV2 also handles the smaller QSA head counts.
    small = heads in (2, 4)
    validate_indexer(8 if small else heads, 128, topk)
    if not topk or not k.size(1) or compress_ratio > tokens:
        return q.new_full((batch, tokens, topk), -1, dtype=torch.int32)
    # Zero extension preserves every dot product for 64-wide QSA projections.
    if width == 64:
        q = F.pad(q, (0, 64))
        k = F.pad(k, (0, 64))
    if compress_ratio == 1 and batch == 1 and not small and k.size(1) == tokens:
        # This TND operator consumes cumulative ends covering all physical
        # tokens. Give inactive capacity its own document, then mask its rows.
        end = q.new_full((1,), tokens, dtype=torch.int32)
        q_ends = k_ends = end
        if cu_seqlens is not None:
            q_ends = torch.cat((cu_seqlens[1:], end))
            k_ends = q_ends if cu_seqlens_k is cu_seqlens else torch.cat((cu_seqlens_k[1:], end))
        result = packed_topk(q[0], k[0], weights[0], topk, q_ends, k_ends)
    else:
        if cu_seqlens is None:
            batches = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
            cu_seqlens = batches * tokens
            cu_seqlens_k = batches * k.size(1)
        result = _select(
            q.flatten(0, 1),
            k.flatten(0, 1),
            weights.flatten(0, 1),
            cu_seqlens,
            cu_seqlens_k,
            topk,
            compress_ratio,
        )
    if cu_seqlens is not None:
        inactive = (
            torch.arange(batch * tokens, device=q.device, dtype=torch.int32) >= cu_seqlens[-1]
        )
        result = result.masked_fill(inactive[:, None], -1)
    return result.view(batch, tokens, topk).contiguous()
