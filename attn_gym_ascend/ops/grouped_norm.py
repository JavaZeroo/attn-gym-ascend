# SPDX-License-Identifier: BSD-3-Clause
"""Per-stream RMSNorm with a learned zero-centered gamma and FP32 reductions."""

import torch

from .._common import require_a5


def _execute(x, weight, width, eps, **kwargs):
    require_a5(x.device)
    from ._grouped_norm_triton import launch

    return launch(x, weight, width, eps, **kwargs)


@torch.library.custom_op("attn_gym_ascend::grouped_offset_rms_fwd", mutates_args=())
def _forward(
    x: torch.Tensor, weight: torch.Tensor, width: int, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _execute(x, weight, width, eps)


@_forward.register_fake
def _fake_forward(x, weight, width, eps):
    return torch.empty_like(x), x.new_empty((x.size(0), x.size(1) // width), dtype=torch.float32)


@torch.library.custom_op("attn_gym_ascend::grouped_offset_rms_bwd", mutates_args=())
def _backward(
    x: torch.Tensor, weight: torch.Tensor, inv: torch.Tensor, grad: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _execute(x, weight, width, 0.0, grad=grad.contiguous(), inv=inv)


@_backward.register_fake
def _fake_backward(x, weight, inv, grad, width):
    return torch.empty_like(x), torch.empty_like(weight)


def _setup(ctx, inputs, output):
    x, w, ctx.width, _ = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, w, output[1])


def _grad(ctx, dy, _):
    dx, dw = _backward(*ctx.saved_tensors, dy, ctx.width)
    return dx, dw, None, None


_forward.register_autograd(_grad, setup_context=_setup)


def grouped_offset_rms_norm(x, weight, *, eps, group_size):
    """Apply (1 + weight) in FP32 before a single cast back to x.dtype."""
    if x.ndim < 1 or group_size < 1:
        raise ValueError("grouped offset RMSNorm requires positive group_size")
    channels = x.size(-1)
    if channels < 1 or channels % group_size or weight.shape != (channels,):
        raise ValueError("weight and full groups must span the last dimension")
    if x.device != weight.device or any(
        t.dtype not in (torch.bfloat16, torch.float32) for t in (x, weight)
    ):
        raise ValueError("expected local BF16 or FP32 input and weight on the same device")
    if group_size > 8192:
        # Retain the CANN path for wider streams.
        from .norm import grouped_rms_norm

        return grouped_rms_norm(x, 1 + weight.float(), eps, group_size=group_size)
    if x.numel() == 0:
        return x * (1 + weight.float()).to(x.dtype)
    if x.numel() // channels >= 2**31 or channels // group_size >= 2**31:
        raise ValueError("row and group counts must fit in int32")
    result, _ = _forward(
        x.reshape(-1, channels).contiguous(), weight.contiguous(), group_size, eps
    )
    return result.view_as(x)
