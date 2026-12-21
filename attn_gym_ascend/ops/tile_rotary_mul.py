# SPDX-License-Identifier: BSD-3-Clause
"""TileKernels interleaved RoPE for Kimi vision attention."""

from importlib import import_module

import torch

# T = packed patches, H = heads, K = head dim.


def _rotate(q_THK, k_THK, cache_TK, *, conjugate):
    from tile_kernels.transform.rope_kernel import apply_rotary

    # The kernel writes in place. Preserve the shared QKV projection and grad outputs.
    q_THK = q_THK.clone(memory_format=torch.contiguous_format)
    if k_THK is not None:
        k_THK = k_THK.clone(memory_format=torch.contiguous_format)
    apply_rotary(q_THK, cache_TK, key=k_THK, interleaved=True, conjugate=conjugate)
    return q_THK, k_THK


class TileVisionRoPE(torch.autograd.Function):
    @staticmethod
    def require_backend() -> None:
        import_module("tile_kernels")

    @staticmethod
    def forward(ctx, q_THK, k_THK, rope_cache, inverse):
        cache_TK = torch.cat((rope_cache.real, rope_cache.imag), dim=-1).squeeze(1)
        ctx.save_for_backward(cache_TK)
        ctx.inverse = inverse
        return _rotate(q_THK, k_THK, cache_TK, conjugate=inverse)

    @staticmethod
    def backward(ctx, dq_THK, dk_THK):
        (cache_TK,) = ctx.saved_tensors
        dq_THK, dk_THK = _rotate(dq_THK, dk_THK, cache_TK, conjugate=not ctx.inverse)
        return dq_THK, dk_THK, None, None

    @staticmethod
    def apply_rotary_emb(query, key, rope_cache, *, inverse=False):
        q_out, k_out = TileVisionRoPE.apply(query, key, rope_cache, inverse)
        return q_out if key is None else (q_out, k_out)
