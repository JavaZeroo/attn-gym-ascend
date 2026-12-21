# SPDX-License-Identifier: BSD-3-Clause
"""Forward-only attention over caller-managed page tables."""

import torch
import torch.nn.functional as F

from ._common import require_a5
from .ops.sparse import document_ids, validate_indexer


def _suffix(count, offsets, used):
    """Sequence and visible raw token count for each query, including capacity padding."""
    rows = torch.arange(count, device=used.device, dtype=torch.int32)
    seq = document_ids(offsets, rows).clamp_max(used.numel() - 1)
    end = offsets.index_select(0, seq + 1)
    lengths = used.index_select(0, seq)
    # Subtract the remaining query count before adding one. Neither the
    # sequence end nor the key count need fit in int32 when added together.
    remaining = (end - rows - 1).clamp_min(0)
    visible = (lengths - remaining).clamp_min(0).masked_fill(rows >= end, 0)
    return seq, lengths, visible


@torch.library.custom_op("attn_gym_ascend::paged_indexer", mutates_args=())
def _index(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    table: torch.Tensor,
    offsets: torch.Tensor,
    used: torch.Tensor,
    positions: torch.Tensor | None,
    topk: int,
    ratio: int,
) -> torch.Tensor:
    import torch_npu

    seq, lengths, visible = _suffix(q.size(0), offsets, used)
    if positions is not None:
        # A supplied position may be INT_MAX. Clip before incrementing it.
        visible = torch.minimum(positions, lengths - 1).clamp_min(-1) + 1
        live = torch.arange(q.size(0), device=q.device, dtype=torch.int32) < offsets[-1]
        visible = visible.masked_fill(~live, 0)
    candidates = torch.div(visible, ratio, rounding_mode="floor").int()
    if q.size(1) < 8:
        # Four-head QSA indexers. Zero weights make added heads score-neutral.
        padding = 8 - q.size(1)
        q = F.pad(q, (0, 0, 0, padding))
        weights = F.pad(weights, (0, padding))
    # Represent each new token as its own one-row request. Causal masking
    # in raw-token units would select incomplete pooled keys at a block edge.
    # Bound temporary page-table replication independently of the token count.
    outputs = []
    for start in range(0, q.size(0), 512):
        take = slice(start, start + 512)
        rows = seq[take]
        cu = torch.arange(1, rows.numel() + 1, dtype=torch.int32, device=q.device)
        ids, _ = torch_npu.npu_lightning_indexer(
            q[take].contiguous(),
            cache.unsqueeze(2),
            weights[take].contiguous(),
            actual_seq_lengths_query=cu,
            actual_seq_lengths_key=candidates[take],
            block_table=table.index_select(0, rows).contiguous(),
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=topk,
            sparse_mode=0,
            return_value=False,
        )
        outputs.append(ids[:, 0, :topk])
    result = torch.cat(outputs, 0)
    return result.masked_fill((result < 0) | (result >= candidates[:, None]), -1).contiguous()


@_index.register_fake
def _fake_index(q, cache, weights, table, offsets, used, positions, topk, ratio):
    return q.new_empty((q.size(0), topk), dtype=torch.int32)


def paged_lightning_indexer(
    query,
    key_cache,
    weights,
    block_table,
    cu_seqlens_q,
    seqused_k,
    *,
    topk,
    compress_ratio,
    query_positions,
    scales,
    kernel_options,
):
    require_a5(query.device)
    if scales is not None or query.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("Paged indexing requires unscaled BF16 or FP16 projections")
    if kernel_options not in (None, {}, {"batch_invariant": False}):
        raise ValueError("Unsupported paged indexer options")
    if torch.are_deterministic_algorithms_enabled():
        raise NotImplementedError("Ascend Top-K cannot guarantee lower-index tie breaking")
    t, h, d = query.shape
    validate_indexer(max(8, h), d, topk)
    if (
        not (t and topk and seqused_k.numel() and key_cache.size(0) and block_table.size(1))
        or compress_ratio > 2**31 - 1
    ):
        return query.new_full((t, topk), -1, dtype=torch.int32)
    size = key_cache.size(1)
    if size % 16 or size > 1024 or key_cache.stride()[1:] != (d, 1):
        raise ValueError(
            "Ascend requires contiguous candidate pages of 16 to 1024 rows in multiples of 16"
        )
    return _index(
        query,
        key_cache,
        weights,
        block_table,
        cu_seqlens_q,
        seqused_k,
        query_positions,
        topk,
        compress_ratio,
    )


@torch.library.custom_op("attn_gym_ascend::paged_read", mutates_args=())
def _read(
    query: torch.Tensor,
    rope: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
    table: torch.Tensor,
    offsets: torch.Tensor,
    used: torch.Tensor,
    indices: torch.Tensor | None,
    lengths: torch.Tensor | None,
    sink: torch.Tensor | None,
    ratio: int,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Query padding may outlive the last request. Never read the first
    # page as a stand-in for a missing request or an empty pool.
    if not (query.numel() and key.numel() and table.numel() and used.numel()):
        lse = query.new_full(query.shape[:2], -torch.inf, dtype=torch.float32)
        if sink is not None:
            lse.copy_(sink)
        return query.new_zeros(query.shape), lse

    from .ops._paged_attention import launch

    seq, _, visible = _suffix(query.size(0), offsets, used)
    return launch(
        query, rope, key, value, table, seq, visible, indices, lengths, sink, ratio, window, scale
    )


@_read.register_fake
def _fake_read(
    query, rope, key, value, table, offsets, used, indices, lengths, sink, ratio, window, scale
):
    return query.new_empty(query.shape), query.new_empty(query.shape[:2], dtype=torch.float32)


def paged_mla_decode(
    q_latent,
    q_rope,
    latent_cache,
    rope_cache,
    block_table,
    cu_seqlens_q,
    seqused_k,
    *,
    max_seqlen_q,
    max_seqlen_k,
    scale,
    kernel_options,
    return_aux,
):
    from attn_gym.mla import PagedMLADecodeAux

    require_a5(q_latent.device)
    if q_latent.dtype != torch.bfloat16:
        raise TypeError("Ascend paged MLA requires BF16")
    if q_latent.size(-1) not in (128, 512) or q_rope.size(-1) != 64:
        raise ValueError("Ascend paged MLA requires latent width 128 or 512 and rotary width 64")
    # Host sequence bounds and the autotune hint control the upstream FA4
    # tuner. Ascend uses a fixed tile and reads live bounds on the device.
    options = kernel_options or {}
    if options.get("batch_invariant") or options.keys() - {"autotune", "batch_invariant"}:
        raise ValueError("Unsupported paged MLA options")
    out, lse = _read(
        q_latent,
        q_rope,
        latent_cache.unsqueeze(2),
        rope_cache.unsqueeze(2),
        block_table,
        cu_seqlens_q,
        seqused_k,
        None,
        None,
        None,
        1,
        0,
        scale,
    )
    if return_aux is None:
        return out
    return out, PagedMLADecodeAux(lse=lse if return_aux.lse else None)


def paged_sparse_decode(
    query,
    kv,
    indices,
    cu_seqlens_q,
    seqused_k,
    *,
    topk_length,
    window_kv,
    attention_sink,
    index_block_size,
    window_size,
    scale,
    kernel_options,
    return_aux,
):
    from attn_gym.sparse import PagedSparseDecodeAux

    require_a5(query.device)
    if query.dtype != torch.bfloat16:
        raise TypeError("Ascend paged sparse attention requires BF16")
    if window_kv is not None:
        raise NotImplementedError("Ascend paged sparse attention needs a shared KV source")
    if kernel_options not in (None, {}, {"batch_invariant": False}):
        raise ValueError("Unsupported paged sparse attention options")
    if query.size(-1) not in (64, 128, 256) or kv.value_cache.size(-1) != query.size(-1):
        raise ValueError("Ascend requires equal key and value widths of 64, 128 or 256")
    if kv.key_cache.stride(-1) != 1 or kv.value_cache.stride(-1) != 1:
        raise ValueError("Ascend requires contiguous inner cache dimensions")
    if index_block_size not in (1, 4):
        raise ValueError("Ascend supports sparse blocks of 1 or 4 tokens")
    out, lse = _read(
        query,
        None,
        kv.key_cache,
        kv.value_cache,
        kv.block_table,
        cu_seqlens_q,
        seqused_k,
        indices,
        topk_length,
        attention_sink,
        index_block_size,
        min(window_size, 2**31 - 1),
        scale,
    )
    if return_aux is None:
        return out
    return out, PagedSparseDecodeAux(lse=lse if return_aux.lse else None)
