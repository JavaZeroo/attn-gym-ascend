# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Real caches with adjacent pairs or split-half rotary layout."""

import torch


def _rotary_kernel(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mode: str
) -> torch.Tensor:
    """``npu_rotary_mul`` needs 4-D input and computes in the input dtype (bf16 rounding)."""
    from torch_npu import npu_rotary_mul

    return npu_rotary_mul(
        x.unsqueeze(0),
        cos.to(x.dtype).unsqueeze(0),
        sin.to(x.dtype).unsqueeze(0),
        rotary_mode=mode,
    ).squeeze(0)


def rotate_pairs(
    query: torch.Tensor,
    key: torch.Tensor | None,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """(a + ib)(c + is) = (ac - bs) + i(as + bc) on adjacent (even, odd) pairs."""
    cos = rope_cache[..., 0]
    sin = rope_cache[..., 1]
    if inverse:
        sin = -sin

    if query.ndim == 3 and not inverse:
        cos2 = cos.repeat_interleave(2, dim=-1)
        sin2 = sin.repeat_interleave(2, dim=-1)
        if key is None:
            return _rotary_kernel(query, cos2, sin2, "interleave")
        return (
            _rotary_kernel(query, cos2, sin2, "interleave"),
            _rotary_kernel(key, cos2, sin2, "interleave"),
        )

    def rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float().reshape(*x.shape[:-1], -1, 2)
        a, b = xf[..., 0], xf[..., 1]
        out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        return out.flatten(-2).type_as(x)

    if key is None:
        return rot(query)
    return rot(query), rot(key)


def rotate_halves(query, key, rope_cache):
    head_dim = query.shape[-1]
    cos = rope_cache[..., :head_dim]
    sin = rope_cache[..., head_dim:]
    query_out = _rotary_kernel(query, cos, sin, "half")
    if key is None:
        return query_out
    return query_out, _rotary_kernel(key, cos, sin, "half")
