# SPDX-License-Identifier: BSD-3-Clause
"""Interleaved vision RoPE with fused and prepared FP32 execution paths."""

from __future__ import annotations

import torch

__all__ = [
    "apply_prepared_vision_rope",
    "prepare_vision_rope",
    "rotary_mul",
]

# T = packed tokens, H = heads, K = head dim.

# A head must fit in one tile. Ascend Triton cannot compile the next tile size.
_MAX_ROTATION_WIDTH = 8192


class _FusedVisionRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff, inverse):
        from ._vision_rope_triton import rotate

        ctx.save_for_backward(coeff)
        ctx.inverse = inverse
        return rotate(x, coeff, inverse)

    @staticmethod
    def backward(ctx, grad):
        (coeff,) = ctx.saved_tensors
        # The transpose of a 2D rotation negates its sine term.
        return _FusedVisionRotation.apply(grad, coeff, not ctx.inverse), None, None


def _supports_rotation(x, device, cache_shape):
    if (
        type(x) not in (torch.Tensor, torch.nn.Parameter)
        or x.layout != torch.strided
        or x.device != device
        or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or x.ndim != 3
    ):
        return False
    tokens, heads, width = x.shape
    cache_tokens, cache_heads, cache_pairs = cache_shape
    return (
        width <= _MAX_ROTATION_WIDTH
        and width % 2 == 0
        and cache_tokens in (1, tokens)
        and cache_heads in (1, heads)
        and cache_pairs in (1, width // 2)
    )


def _can_fuse(q, k, cache):
    # Inductor uses the existing registered NPU operator.
    if (
        torch.compiler.is_compiling()
        or type(cache) not in (torch.Tensor, torch.nn.Parameter)
        or cache.layout != torch.strided
        or cache.dtype != torch.complex64
        or cache.ndim > 3
        or (cache.requires_grad and torch.is_grad_enabled())
    ):
        return False
    device = cache.device
    # Match PyTorch's right-aligned broadcasting over tokens, heads and pairs.
    cache_shape = (1,) * (3 - cache.ndim) + cache.shape
    return (
        device.type == "npu"
        and _supports_rotation(q, device, cache_shape)
        and (k is None or _supports_rotation(k, device, cache_shape))
    )


def _rotary_mul_from_cos_sin(q_THK, k_THK, *, cos_T1K, sin_T1K):
    import torch_npu

    q_THK = torch_npu.npu_rotary_mul(
        q_THK.float(), cos_T1K, sin_T1K, rotary_mode="interleave"
    ).type_as(q_THK)
    if k_THK is None:
        return q_THK
    k_THK = torch_npu.npu_rotary_mul(
        k_THK.float(), cos_T1K, sin_T1K, rotary_mode="interleave"
    ).type_as(k_THK)
    return q_THK, k_THK


def prepare_vision_rope(rope_cache: torch.Tensor) -> torch.Tensor:
    """Pack contiguous cos/sin planes into one per-forward (2, T, 1, K) tensor."""
    cos_T1K = rope_cache.real.repeat_interleave(2, dim=-1).contiguous()
    sin_T1K = rope_cache.imag.repeat_interleave(2, dim=-1).contiguous()
    return torch.stack((cos_T1K, sin_T1K), dim=0)


def apply_prepared_vision_rope(
    q_THK: torch.Tensor,
    k_THK: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply a prepared cache through the existing FP32 interleaved NPU route."""
    cos_T1K = rope_cache[0]
    sin_T1K = rope_cache[1]
    if inverse:
        sin_T1K = -sin_T1K
    return _rotary_mul_from_cos_sin(q_THK, k_THK, cos_T1K=cos_T1K, sin_T1K=sin_T1K)


def rotary_mul(q_THK, k_THK, rope_cache, *, inverse=False, allow_fused=False):
    """Rotate using compact complex coefficients and restore each input's dtype."""
    if allow_fused and _can_fuse(q_THK, k_THK, rope_cache):
        if rope_cache.is_conj() or rope_cache.is_neg():
            rope_cache = rope_cache.resolve_conj().resolve_neg()
        coeff = torch.view_as_real(rope_cache)
        q_THK = _FusedVisionRotation.apply(q_THK, coeff, inverse)
        if k_THK is None:
            return q_THK
        return q_THK, _FusedVisionRotation.apply(k_THK, coeff, inverse)

    if inverse:
        rope_cache = rope_cache.conj().resolve_conj()
    cos_T1K = rope_cache.real.repeat_interleave(2, dim=-1).contiguous()
    sin_T1K = rope_cache.imag.repeat_interleave(2, dim=-1).contiguous()
    return _rotary_mul_from_cos_sin(q_THK, k_THK, cos_T1K=cos_T1K, sin_T1K=sin_T1K)
