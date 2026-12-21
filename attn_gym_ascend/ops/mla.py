# SPDX-License-Identifier: BSD-3-Clause
"""MLA projection boundary for ComplexRoPE.

B = batch, L = length, T = B * L, H = heads, P = non-rotary dimensions,
R = positional width, F = R / 2, V = value width. V stays a projection view.
"""

import torch

from .rotary_mul import rotary_mul


@torch.library.custom_op("attn_gym_ascend::mla_rope", mutates_args=())
def _assemble(prefix: torch.Tensor, tail: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    from ._vision_rope_triton import rotate

    return rotate(tail.expand(*prefix.shape[:2], -1), coeff, False, prefix=prefix)


@_assemble.register_fake
def _fake(prefix, tail, coeff):
    return prefix.new_empty((*prefix.shape[:2], prefix.size(-1) + tail.size(-1)))


def _setup(ctx, inputs, output):
    prefix, tail, coeff = inputs
    ctx.save_for_backward(coeff)
    ctx.width = prefix.shape[-1]
    ctx.shared = tail.shape[1] == 1 and prefix.shape[1] != 1


def _backward(ctx, grad):
    (coeff,) = ctx.saved_tensors
    tail = grad[..., ctx.width :]
    if ctx.shared:
        # Expansion backward rounds the head sum before the FP32 rotation.
        tail = tail.float().sum(1, keepdim=True).to(grad.dtype)
    dx = rotary_mul(tail, None, torch.view_as_complex(coeff), inverse=True, allow_fused=True)
    return grad[..., : ctx.width], dx, None


_assemble.register_autograd(_backward, setup_context=_setup)


def _rotate(prefix_BLHP, tail_BLHR, cache_MF, positions):
    batch, length, _heads, width = prefix_BLHP.shape
    dim = tail_BLHR.size(-1)
    if not 0 < dim <= 8192 or not 0 <= width <= 8192 or dim % 2:
        raise ValueError("Expected a positive even rotary width and widths up to 8192")
    if prefix_BLHP.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError("MLA projections require BF16, FP16 or FP32")
    if tail_BLHR.dtype != prefix_BLHP.dtype or tail_BLHR.device != prefix_BLHP.device:
        raise ValueError("Projection and positional data must have matching dtype and device")
    if (
        cache_MF.ndim != 2
        or cache_MF.size(-1) != dim // 2
        or cache_MF.device != prefix_BLHP.device
        or cache_MF.dtype != torch.complex64
        or cache_MF.requires_grad
    ):
        raise ValueError("Expected a frozen complex64 [positions, R/2] cache on the input device")
    phase = torch.view_as_real(cache_MF.resolve_conj().resolve_neg())
    if positions is None:
        if length > phase.size(0):
            raise ValueError("Sequence exceeds the rotary cache")
        phase = phase[:length].expand(batch, -1, -1, -1)
    else:
        if (
            positions.shape not in ((length,), (1, length), (batch, length))
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.device != prefix_BLHP.device
        ):
            raise ValueError("Expected integer positions [L], [1,L] or [B,L] on the input device")
        ids = positions.expand(batch, -1).reshape(-1)
        phase = phase.index_select(0, ids)
    coeff = phase.reshape(batch * length, 1, dim // 2, 2).contiguous()
    out = _assemble(prefix_BLHP.flatten(0, 1), tail_BLHR.flatten(0, 1), coeff)
    return out.unflatten(0, (batch, length))


def fused_mla_q(q, rope_cache, positions, q_nope_dim):
    """Copy the non-positional prefix and rotate Q in one kernel."""
    if q.ndim != 4 or not 0 <= q_nope_dim < q.size(-1):
        raise ValueError("Expected query [B,L,H,P+R] with P < P+R")
    return _rotate(q[..., :q_nope_dim], q[..., q_nope_dim:], rope_cache, positions)


def fused_mla_kv(kv, k_pe, rope_cache, positions, q_nope_dim):
    """Fuse shared K expansion with RoPE and leave the V slice unmodified."""
    if kv.ndim != 4 or k_pe.ndim != 3 or kv.shape[:2] != k_pe.shape[:2]:
        raise ValueError("Expected packed KV [B,L,H,P+V] and shared K [B,L,R]")
    if not 0 <= q_nope_dim < kv.size(-1):
        raise ValueError("Expected P < P+V")
    k = _rotate(kv[..., :q_nope_dim], k_pe.unsqueeze(2), rope_cache, positions)
    return k, kv[..., q_nope_dim:]
