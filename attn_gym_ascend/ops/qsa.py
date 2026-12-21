# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""QSA over independent right-padded documents.

B: documents, T: tokens, H: heads, K/V: head widths, G: blocks,
J: selection width, R: tokens per block, P: prefix, S: suffix.
The indexer returns packed token IDs. Only the kernels use local block IDs.
"""

import torch

from .sparse_attention import selected_key_mask


@torch.no_grad()
def lightning(query_BTHK, key_BGK, *, topk, ratio):
    num_docs, length, num_heads, width = query_BTHK.shape
    # Until the next block is complete, every visible block fits the budget.
    prefix = min(length, (topk + 1) * ratio - 1)
    device = query_BTHK.device
    cols_J = torch.arange(topk, dtype=torch.int32, device=device)
    rows_P = torch.arange(prefix, dtype=torch.int32, device=device)
    dense_PJ = torch.where(cols_J < ((rows_P[:, None] + 1) // ratio), cols_J, -1)
    dense_BPJ = dense_PJ.expand(num_docs, -1, -1)
    if prefix == length:
        return dense_BPJ

    from cann_ops_transformer.ops import lightning_indexer, lightning_indexer_metadata

    options = {
        "cmp_residual_k": torch.zeros(num_docs, device=device, dtype=torch.int32),
        "layout_q": "BSND",
        "layout_k": "BSND",
        "mask_mode": 3,  # Right-aligned causal mask for the sparse suffix.
        "cmp_ratio": ratio,
    }
    metadata = lightning_indexer_metadata(
        num_heads_q=num_heads,
        num_heads_k=1,
        head_dim=width,
        topk=topk,
        batch_size=num_docs,
        max_seqlen_q=length - prefix,
        max_seqlen_k=key_BGK.size(1),
        **options,
    )
    weights_BSH = torch.full(
        (num_docs, length - prefix, num_heads),
        width**-0.5,
        dtype=torch.float32,
        device=device,
    )
    sparse_BS1J, _ = lightning_indexer(
        query_BTHK[:, prefix:].contiguous(),
        key_BGK.unsqueeze(2).contiguous(),
        weights_BSH,
        topk,
        metadata=metadata,
        **options,
    )
    return torch.cat((dense_BPJ, sparse_BS1J.squeeze(2).int()), dim=1)


@torch.no_grad()
def triton_blocks(query_BTHK, key_BGK, *, topk, ratio, rms_norm_eps):
    from fsdp_turbo.ops.qsa import qsa_selected_token_mask

    batch, length = query_BTHK.shape[:2]
    if query_BTHK.dtype != torch.bfloat16 or key_BGK.dtype != query_BTHK.dtype:
        raise ValueError("Triton QSA expects BF16 index queries and block keys")
    causal_TT = torch.ones(length, length, dtype=torch.bool, device=query_BTHK.device).tril_()
    budget = topk * ratio
    tokens_BTJ = qsa_selected_token_mask(
        query_BTHK,
        raw_keys=None,
        full_cos=None,
        full_sin=None,
        attention_mask=causal_TT.expand(batch, 1, -1, -1),
        k_norm_weight=None,
        rms_norm_eps=rms_norm_eps,
        token_budget=budget,
        compress_ratio=ratio,
        block_keys=key_BGK,
        return_token_ids=True,
        validate_prefix_mask=False,
    )
    # Sample the last lane of each block to exclude the incomplete causal tail.
    # Floor division preserves the -1 sentinel used by the distillation loss.
    return tokens_BTJ[..., ratio - 1 : budget : ratio].floor_divide(ratio).int()


def mask_blocks(selected_indices_TJ, *, seq_len: int, budget, ratio):
    """Recover local block IDs only for the sparse suffix consumed by ID2Mask."""
    prefix = budget + ratio - 1
    # Skip the incomplete tail and sample the first token of each complete block.
    first_BTJ = selected_indices_TJ.unflatten(0, (-1, seq_len))[:, prefix:, : 1 - ratio : ratio]
    blocks_BTJ = (first_BTJ % seq_len // ratio).masked_fill_(first_BTJ < 0, -1)
    # The native indexer caps the output width at the number of non-padding blocks.
    missing = budget // ratio - blocks_BTJ.size(-1)
    if missing:
        blocks_BTJ = torch.nn.functional.pad(blocks_BTJ, (0, missing), value=-1)
    return blocks_BTJ.contiguous()


def index_documents(
    query_THK,
    key_GK,
    block_indices_GR,
    tail_indices_TR,
    *,
    score,
    padding_mask_T,
    topk,
    ratio,
    chunk_size,
    seq_len,
    select,
):
    """Select and score blocks per document, returning packed token IDs."""
    # Metadata packs only complete non-padding blocks across all documents.
    slots_G = block_indices_GR[:, 0] // ratio
    query_BTHK = query_THK.unflatten(0, (-1, seq_len))
    keys_GK = key_GK.new_zeros(query_THK.size(0) // ratio, key_GK.size(-1))
    key_BGK = keys_GK.index_copy(0, slots_G, key_GK).unflatten(0, (-1, seq_len // ratio))
    blocks_BTJ = select(query_BTHK, key_BGK, topk=topk, ratio=ratio)
    if padding_mask_T is not None:
        # The native scorer already maps invalid block IDs to -inf.
        pad_BT1 = padding_mask_T.view(-1, seq_len, 1)
        blocks_BTJ = blocks_BTJ.masked_fill(pad_BT1, -1)
    # Match the native order and width, including short right-padded batches.
    sentinel = key_BGK.size(1)
    blocks_BTJ = blocks_BTJ.masked_fill(blocks_BTJ < 0, sentinel).sort(-1).values
    blocks_BTJ = blocks_BTJ[..., : key_GK.size(0)]
    blocks_BTJ = blocks_BTJ.masked_fill(blocks_BTJ == sentinel, -1)
    scores_TJ = torch.cat(
        [
            score(q_THK, k_GK, ids_TJ.long(), chunk_size=chunk_size)
            for q_THK, k_GK, ids_TJ in zip(query_BTHK, key_BGK, blocks_BTJ, strict=True)
        ]
    )
    starts_B = (
        torch.arange(blocks_BTJ.size(0), dtype=torch.int32, device=blocks_BTJ.device) * seq_len
    )
    lanes_R = torch.arange(ratio, dtype=torch.int32, device=blocks_BTJ.device)
    first_BTJ = starts_B[:, None, None] + blocks_BTJ * ratio
    tokens_BTJR = (first_BTJ[..., None] + lanes_R).masked_fill_(blocks_BTJ[..., None] < 0, -1)
    tokens_TJ = tokens_BTJR.flatten(0, 1).flatten(1)
    return torch.cat((tokens_TJ, tail_indices_TR.int()), -1), scores_TJ


def attend_documents(
    query_THK,
    key_THK,
    value_THV,
    selected_indices_TJ,
    *,
    scale,
    padding_mask_T,
    seq_len,
    budget,
    ratio,
):
    """Run masked attention independently for each right-padded document."""
    import torch_npu
    from fsdp_turbo.ops.qsa_id2mask.qsa_id2mask_triton import qsa_id2mask

    mask_B1TT = qsa_id2mask(
        mask_blocks(
            selected_indices_TJ,
            seq_len=seq_len,
            budget=budget,
            ratio=ratio,
        ),
        query_length=seq_len,
        kv_length=seq_len,
        token_budget=budget,
        compress_ratio=ratio,
        dtype=torch.bool,
    ).logical_not_()
    output_THV = torch_npu.npu_fusion_attention(
        query_THK.unflatten(0, (-1, seq_len)).contiguous(),
        key_THK.unflatten(0, (-1, seq_len)).contiguous(),
        value_THV.unflatten(0, (-1, seq_len)).contiguous(),
        query_THK.size(1),
        "BSND",
        atten_mask=mask_B1TT,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=2,
        next_tockens=0,
    )[0].flatten(0, 1)
    if padding_mask_T is not None:
        output_THV = output_THV.masked_fill(padding_mask_T[:, None, None], 0)
    return output_THV


def selected_attention(query_THK, key_THK, value_THV, selected_indices_TJ, *, scale):
    """Use only complete visible keys, with a safe slot for all-masked rows."""
    import torch_npu

    num_tokens, num_heads = query_THK.shape[:2]
    rows = torch.arange(num_tokens, device=query_THK.device)[:, None]
    causal_ids = selected_indices_TJ.masked_fill(selected_indices_TJ > rows, -1)
    blocked, empty = selected_key_mask(causal_ids, num_keys=key_THK.size(0))
    output = torch_npu.npu_fusion_attention(
        query_THK.transpose(0, 1).unsqueeze(0).contiguous(),
        key_THK.transpose(0, 1).unsqueeze(0).contiguous(),
        value_THV.transpose(0, 1).unsqueeze(0).contiguous(),
        num_heads,
        "BNSD",
        atten_mask=blocked.contiguous(),
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=2,
    )[0]
    output = output.squeeze(0).transpose(0, 1)
    return output.masked_fill(empty[:, None, None], 0)


def block_logits(query_QHK, key_GK, blocks_QB, *, scale):
    """Indexer logits of the selected blocks; -inf marks unused slots.

    One dense Q x G GEMM, then a gather. Gathering Q x B keys instead turns the
    backward into a scatter-add into key_GK.
    Compiled, the fp32 Q x H x G scores are not written back for the ReLU,
    head sum and gather.
    """
    scores_QHG = torch.einsum("qhk,gk->qhg", query_QHK, key_GK)
    scores_QG = scores_QHG.relu().sum(1) * scale
    return scores_QG.gather(-1, blocks_QB.clamp_min(0)).masked_fill(blocks_QB < 0, -torch.inf)


@torch.no_grad()
def teacher(
    query_THK,
    key_THK,
    selected_indices_TJ,
    num_blocks,
    *,
    scale,
    ratio,
    chunk_size,
    num_global_heads,
    reduce_heads=None,
):
    """Compute the QSA teacher over all selected tokens, pooling complete blocks.

    Include the tail in the softmax denominator. A distributed caller reduces
    partial head sums before the nonlinear max pool. Each call sees one query
    chunk to bound the size of the gathered keys and logits.
    """
    from torch.nn import functional as F

    if ratio <= 0 or chunk_size <= 0 or num_global_heads <= 0:
        raise ValueError("ratio, chunk_size and num_global_heads must be positive")
    if num_blocks < 0 or num_blocks * ratio > selected_indices_TJ.shape[-1]:
        raise ValueError("selected indices must include all complete blocks")
    if key_THK.shape[1] == 0 or query_THK.shape[1] % key_THK.shape[1]:
        raise ValueError("query heads must be divisible by the number of KV heads")
    if query_THK.size(0) == 0 or num_blocks == 0:
        return query_THK.new_zeros(
            (query_THK.size(0), num_blocks),
            dtype=torch.promote_types(query_THK.dtype, torch.float32),
        )
    # Pad J to a multiple of 8 with masked slots.
    selected_indices_TJ = F.pad(
        selected_indices_TJ, (0, -selected_indices_TJ.shape[1] % 8), value=-1
    )
    num_tokens, num_heads = query_THK.shape[:2]
    num_kv_heads, num_selected = key_THK.shape[1], selected_indices_TJ.shape[1]
    group_size = num_heads // num_kv_heads
    logits_dtype = torch.promote_types(query_THK.dtype, torch.float32)
    query_THK, key_THK = query_THK.to(logits_dtype), key_THK.to(logits_dtype)
    query_TGRK = query_THK.unflatten(1, (num_kv_heads, group_size))
    valid_TJ = selected_indices_TJ >= 0
    mask_T1J = (
        torch.zeros_like(valid_TJ, dtype=logits_dtype)
        .masked_fill_(~valid_TJ, torch.finfo(logits_dtype).min)
        .unsqueeze(1)
    )
    key_indices_TJ = selected_indices_TJ.clamp_min(0)
    teacher_blocks = []
    for start in range(0, num_tokens, chunk_size):
        stop = min(start + chunk_size, num_tokens)
        keys_QJGK = key_THK[key_indices_TJ[start:stop]]
        logits_GQRJ = mask_T1J.new_empty(num_kv_heads, stop - start, group_size, num_selected)
        for g in range(num_kv_heads):
            torch.baddbmm(
                mask_T1J[start:stop],
                query_TGRK[start:stop, g],
                keys_QJGK[:, :, g].transpose(1, 2),
                alpha=scale,
                out=logits_GQRJ[g],
            )
        teacher_QJ = logits_GQRJ.softmax(-1).sum((0, 2)) / num_global_heads * valid_TJ[start:stop]
        teacher_QJ = teacher_QJ[:, : num_blocks * ratio]
        if reduce_heads is not None:
            # Each TP rank holds a slice of the query heads; reduce the
            # probability sums before max-pooling so the KL target matches
            # the global-head target.
            teacher_QJ = reduce_heads(teacher_QJ)
        teacher_blocks.append(teacher_QJ.unflatten(-1, (num_blocks, ratio)).amax(-1))
    return torch.cat(teacher_blocks)
