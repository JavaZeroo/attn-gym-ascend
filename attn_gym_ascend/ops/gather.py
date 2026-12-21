# SPDX-License-Identifier: BSD-3-Clause
"""Document-local training gathers on flat pools, including grouped K/V and MLA."""

import torch

from .sparse import document_ids

_INPUTS = (
    "Tensor q, Tensor? qr, Tensor k, Tensor? v, Tensor ids, Tensor first, "
    "Tensor end, Tensor left, Tensor? sink, float scale"
)


def _contiguous(*xs):
    return tuple(x.contiguous() if x is not None else None for x in xs)


@torch.library.custom_op(
    "attn_gym_ascend::gather_fwd",
    mutates_args=(),
    schema=f"({_INPUTS}) -> (Tensor, Tensor)",
)
def _forward(q, qr, k, v, ids, first, end, left, sink, scale):
    if not k.size(0):
        out, lse = _forward_fake(q, qr, k, v, ids, first, end, left, sink, scale)
        if sink is None:
            lse.fill_(-torch.inf)
        else:
            lse.copy_(sink)
        return out.zero_(), lse
    from ._paged_attention import gather_forward

    return gather_forward(*_contiguous(q, qr, k, v, ids, first, end, left, sink), scale)


@_forward.register_fake
def _forward_fake(q, qr, k, v, ids, first, end, left, sink, scale):
    return q.new_empty(q.shape), q.new_empty(q.shape[:2], dtype=torch.float32)


@torch.library.custom_op(
    "attn_gym_ascend::gather_bwd",
    mutates_args=(),
    schema=(f"({_INPUTS}, Tensor lse, Tensor dy) -> (Tensor, Tensor?, Tensor, Tensor?, Tensor?)"),
)
def _backward(q, qr, k, v, ids, first, end, left, sink, scale, lse, dy):
    if not k.size(0):
        return tuple(x.new_zeros(x.shape) if x is not None else None for x in (q, qr, k, v, sink))
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Ascend sparse gather backward requires FP32 atomic accumulation")
    from ._paged_attention import gather_backward

    return gather_backward(
        *_contiguous(q, qr, k, v, ids, first, end, left, sink),
        scale,
        lse.contiguous(),
        dy.contiguous(),
    )


@_backward.register_fake
def _backward_fake(q, qr, k, v, ids, first, end, left, sink, scale, lse, dy):
    return tuple(x.new_empty(x.shape) if x is not None else None for x in (q, qr, k, v, sink))


def _save(ctx, inputs, output):
    *tensors, ctx.scale = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*tensors, output[1])


def _grad(ctx, dy, _dlse):
    *tensors, lse = ctx.saved_tensors
    dq, dr, dk, dv, dsink = _backward(*tensors, ctx.scale, lse, dy)
    return dq, dr, dk, dv, None, None, None, None, dsink, None


_forward.register_autograd(_grad, setup_context=_save)


def _bounds(q, prefix, pool_size, window, cu, cu_k):
    batch, _, tokens, _ = q.shape
    pos = torch.arange(batch * tokens, device=q.device, dtype=torch.int64)
    if cu is None:
        doc = pos // tokens
        start = doc * tokens
        first = prefix + doc * pool_size
        end = first + pool_size
    else:
        doc = document_ids(cu, pos.int()).long()
        start = cu.index_select(0, doc).long().clamp_min(0)
        first = prefix + cu_k.index_select(0, doc).long().clamp(0, pool_size)
        next_doc = (doc + 1).clamp_max(cu_k.numel() - 1)
        end = prefix + cu_k.index_select(0, next_doc).long().clamp(0, pool_size)
        # Never visit local padding rows or use them to accumulate sink gradients.
        start = torch.where(doc < cu.numel() - 1, start, pos + 1)
    left = torch.maximum(pos + 1 - min(tokens, window), start).minimum(pos + 1)
    return first, end, left


def _flat(tensor):
    b, h, t, d = tensor.shape
    return tensor.transpose(1, 2).reshape(b * t, h, d)


def _pool(local, sparse):
    if local is None:
        return _flat(sparse)
    return torch.cat((_flat(local), _flat(sparse)))


def _split(x):
    return x if isinstance(x, tuple) else (x, None)


def gather(query, local, sparse, ids, sink, window, cu, cu_k, scale, local_v, sparse_v):
    """Inputs have passed the public gather_attn metadata checks."""
    q, qr = _split(query)
    lk, lr = _split(local)
    sk, sr = _split(sparse)
    b, h, t, d = q.shape
    if d not in (64, 128, 256, 512):
        raise ValueError("Ascend gather_attn requires D=64, 128, 256 or 512")
    if qr is not None:
        if qr.size(-1) != 64 or sk.size(1) != 1 or d not in (128, 512) or sparse_v is not None:
            raise ValueError(
                "Ascend MLA requires one shared 128/512 latent head and 64 RoPE lanes"
            )
        v = _pool(lr, sr)
    elif sparse_v is not None:
        if sparse_v.size(-1) != d:
            raise ValueError("Ascend gather_attn requires equal key and value dimensions")
        v = _pool(local_v, sparse_v)
    else:
        v = None
    bounds = _bounds(q, 0 if lk is None else b * t, sk.size(2), window, cu, cu_k)
    out, lse = _forward(
        _flat(q),
        None if qr is None else _flat(qr),
        _pool(lk, sk),
        v,
        ids.reshape(b * t, ids.size(-1)),
        *bounds,
        sink,
        float(scale),
    )
    return out.view(b, t, h, d).transpose(1, 2), lse.view(b, t, h).transpose(1, 2)
