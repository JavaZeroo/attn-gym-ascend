# SPDX-License-Identifier: BSD-3-Clause
"""Packed TND FlashAttention with empty spans, autograd and fake kernels."""

from itertools import pairwise

import torch

_INT_MAX = 2147483647


def _ends(cu, total, maximum):
    offsets = cu.cpu().tolist()
    lengths = [b - a for a, b in pairwise(offsets)]
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != total
        or any(n < 0 or n > maximum for n in lengths)
    ):
        raise ValueError(
            "NPU varlen_attn requires nondecreasing offsets covering all tokens within max_q/max_k"
        )
    return offsets[1:]


def _sequence_ends(q, k, cu_q, cu_k, max_q, max_k):
    ends_q = _ends(cu_q, q.shape[0], max_q)
    ends_k = (
        ends_q
        if cu_q is cu_k and q.shape[0] == k.shape[0] and max_q == max_k
        else _ends(cu_k, k.shape[0], max_k)
    )
    if len(ends_q) != len(ends_k):
        raise ValueError("NPU varlen_attn Q/K must have the same number of sequences")
    # TorchTitan pads fixed-capacity metadata with empty document slots. Drop
    # only paired empty Q/K documents, retaining every real boundary.
    active_q, active_k = [], []
    start_q = start_k = 0
    for end_q, end_k in zip(ends_q, ends_k, strict=True):
        empty_q, empty_k = end_q == start_q, end_k == start_k
        if empty_q != empty_k:
            raise NotImplementedError("NPU varlen_attn requires empty Q/K sequences to be paired")
        if not empty_q:
            active_q.append(end_q)
            active_k.append(end_k)
        start_q, start_k = end_q, end_k
    if not active_q:
        raise ValueError("NPU varlen_attn requires at least one non-empty sequence")
    return active_q, active_k


def _mask_args(q, left, right):
    mode = 4 if left >= 0 else (3 if right == 0 else 0)
    # Construct on the caller's stream; no cross-stream cached-tensor dependency.
    mask = (
        None if mode == 0 else torch.ones((2048, 2048), dtype=torch.bool, device=q.device).triu(1)
    )
    return {
        "atten_mask": mask,
        "sparse_mode": mode,
        "pre_tockens": _INT_MAX if left == -1 else left,
        "next_tockens": _INT_MAX if right == -1 else 0,
        "gen_mask_parallel": False,
        "sync": True,
    }


def _lse(smax, ssum, heads, ends):
    # TND softmax statistics are head-major within each document.
    values = smax.reshape(-1, 8)[:, 0] + ssum.reshape(-1, 8)[:, 0].log()
    pieces, start = [], 0
    for end in ends:
        pieces.append(values[start * heads : end * heads].reshape(heads, end - start))
        start = end
    return torch.cat(pieces, dim=1)


@torch.library.custom_op("attn_gym_ascend::varlen_attention", mutates_args=())
def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    scale: float,
    left: int,
    right: int,
    return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu

    if not torch.backends.cuda.flash_sdp_enabled():
        raise NotImplementedError("NPU varlen_attn patch requires FLASH_ATTENTION enabled")
    ends_q, ends_k = _sequence_ends(q, k, cu_q, cu_k, max_q, max_k)
    out, smax, ssum, *_ = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.shape[1],
        "TND",
        scale=scale,
        actual_seq_qlen=ends_q,
        actual_seq_kvlen=ends_k,
        **_mask_args(q, left, right),
    )
    lse = _lse(smax, ssum, q.shape[1], ends_q) if return_lse else smax.new_empty((0,))
    return out, lse, smax, ssum


@attention.register_fake
def _(q, k, v, cu_q, cu_k, max_q, max_k, scale, left, right, return_lse=True):
    return (
        q.new_empty((q.shape[0], q.shape[1], v.shape[-1])),
        q.new_empty((q.shape[1], q.shape[0]) if return_lse else (0,), dtype=torch.float32),
        q.new_empty((*q.shape[:2], 8), dtype=torch.float32),
        q.new_empty((*q.shape[:2], 8), dtype=torch.float32),
    )


@torch.library.custom_op("attn_gym_ascend::varlen_attention_backward", mutates_args=())
def backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    smax: torch.Tensor,
    ssum: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    scale: float,
    left: int,
    right: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu

    ends_q, ends_k = _sequence_ends(q, k, cu_q, cu_k, max_q, max_k)
    dq, dk, dv, *_ = torch_npu.npu_fusion_attention_grad(
        q,
        k,
        v,
        grad_out.contiguous(),
        q.shape[1],
        "TND",
        scale_value=scale,
        softmax_max=smax,
        softmax_sum=ssum,
        attention_in=out,
        actual_seq_qlen=ends_q,
        actual_seq_kvlen=ends_k,
        **_mask_args(q, left, right),
    )
    return dq, dk, dv


@backward.register_fake
def _(q, k, v, out, grad_out, smax, ssum, cu_q, cu_k, max_q, max_k, scale, left, right):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v, cu_q, cu_k, *ctx.params = inputs[:-1]
    out, lse, smax, ssum = output
    ctx.save_for_backward(q, k, v, out, smax, ssum, cu_q, cu_k)
    ctx.mark_non_differentiable(lse, smax, ssum)


def _backward(ctx, grad_out, _dlse, _dsmax, _dssum):
    q, k, v, out, smax, ssum, cu_q, cu_k = ctx.saved_tensors
    grads = backward(q, k, v, out, grad_out, smax, ssum, cu_q, cu_k, *ctx.params)
    return (*grads, None, None, None, None, None, None, None, None)


attention.register_autograd(_backward, setup_context=_setup_context)


def varlen_attn(
    query,
    key,
    value,
    cu_seq_q,
    cu_seq_k,
    max_q,
    max_k,
    *,
    return_aux=None,
    scale=None,
    window_size=(-1, -1),
    enable_gqa=False,
    seqused_k=None,
    block_table=None,
    num_splits=None,
):
    if seqused_k is not None or block_table is not None:
        raise NotImplementedError(
            "NPU varlen_attn patch does not support seqused_k or block_table"
        )
    # The CANN training path does not split KV across separate attention calls.
    if num_splits not in (None, 1):
        raise NotImplementedError("NPU varlen_attn patch only supports num_splits=None or 1")
    if any(t.dim() != 3 for t in (query, key, value)):
        raise ValueError("NPU varlen_attn requires packed 3D Q/K/V tensors")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("NPU varlen_attn requires float16 or bfloat16")
    if any(t.dtype != query.dtype or t.device != query.device for t in (key, value)):
        raise ValueError("NPU varlen_attn requires matching Q/K/V dtype and device")
    if key.shape[:2] != value.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError("NPU varlen_attn requires compatible Q/K/V shapes")
    hq, hk = query.shape[1], key.shape[1]
    if hk == 0 or hq == 0 or hq % hk or (hq != hk and not enable_gqa):
        raise ValueError("NPU varlen_attn requires enable_gqa=True for grouped query heads")
    for cu in (cu_seq_q, cu_seq_k):
        if cu is None or cu.ndim != 1 or cu.dtype not in (torch.int32, torch.int64):
            raise ValueError("NPU varlen_attn requires 1D integer cumulative lengths")
        if cu.device != query.device:
            raise ValueError("NPU varlen_attn cumulative lengths must be on the query device")
    left, right = window_size
    if left < -1 or right not in (-1, 0):
        raise NotImplementedError(
            "NPU varlen_attn supports full, causal and left-window attention"
        )
    return_lse = return_aux is not None and return_aux.lse
    out, lse, _, _ = attention(
        query,
        key,
        value,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
        query.shape[-1] ** -0.5 if scale is None else scale,
        left,
        right,
        return_lse,
    )
    return (out, lse) if return_lse else out
