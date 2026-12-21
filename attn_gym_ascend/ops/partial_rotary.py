# SPDX-License-Identifier: BSD-3-Clause
"""CANN partial rotary operators, loaded at module construction."""

import torch


class InplacePartialRotary(torch.autograd.Function):
    """Rotate the trailing channels of ``x`` ``[1, T, H, D]`` in place."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
        from cann_ops_transformer import ops

        ctx.save_for_backward(r1, r2)
        ctx.mark_dirty(x)
        ops.inplace_partial_rotary_mul(
            x,
            r1,
            r2,
            rotary_mode="interleave",
            partial_slice=[x.shape[-1] - r1.shape[-1], x.shape[-1]],
        )
        return x

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        from cann_ops_transformer import ops

        r1, r2 = ctx.saved_tensors
        # The kernel is in place: rotate a private copy so the upstream grad buffer
        # keeps its values. The same coefficients apply the transposed rotation.
        grad_x = grad_x.clone(memory_format=torch.contiguous_format)
        ops.inplace_partial_rotary_mul_backward(
            grad_x,
            r1,
            r2,
            rotary_mode="interleave",
            partial_slice=[grad_x.shape[-1] - r1.shape[-1], grad_x.shape[-1]],
        )
        return grad_x, None, None


def partial_rotary_mul(x: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    """Rotate the trailing ``r1.shape[-1]`` channels of ``x`` ``[T, N, D]``.

    ``r1`` and ``r2`` are the interleaved cos/sin rows ``[T, 1, rd]`` of the
    rotation to apply. ``x`` is a strided view of the attention output: the
    in-place kernel needs a contiguous buffer, so it runs on a private copy
    and leaves ``x`` untouched for its own backward.
    """
    return InplacePartialRotary.apply(
        x.clone(memory_format=torch.contiguous_format).unsqueeze(0),
        r1.to(x.dtype).unsqueeze(0),
        r2.to(x.dtype).unsqueeze(0),
    ).squeeze(0)
