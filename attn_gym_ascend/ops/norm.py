# SPDX-License-Identifier: BSD-3-Clause
"""Ascend RMS normalization. The two gated functions use different rounding points."""

import torch


def rmsnorm_forward(x, weight, eps):
    """Keep the original parameter, epsilon, and output shape."""
    import torch_npu

    # CANN requires FP32 gamma when the input is FP32.
    if x.dtype == torch.float32:
        weight = weight.float()
    epsilon = eps if eps is not None else torch.finfo(x.dtype).eps
    return torch_npu.npu_rms_norm(x, weight, epsilon=epsilon)[0]


def gated_rms_norm(x, gate, weight, eps, activation):
    value = rmsnorm_forward(x.float(), weight, eps)
    return (value * activation(gate.float())).to(x.dtype)


def input_dtype_gated_norm(x, gate, weight, eps, activation):
    """Round the normalized input before applying scale and sigmoid or SiLU."""
    from fsdp_turbo.ops.rms_norm_gated.rms_norm_gated_triton import rms_norm_gated_triton

    return rms_norm_gated_triton(
        x.contiguous(), gate.contiguous(), weight, eps=eps, activation=activation
    )


def grouped_rms_norm(x, weight, eps, *, group_size):
    """Normalize each group separately, with an independent learned scale."""
    groups = x.split(group_size, dim=-1)
    scales = weight.split(group_size)
    return torch.cat(
        [
            rmsnorm_forward(group.contiguous(), scale, eps)
            for group, scale in zip(groups, scales, strict=True)
        ],
        dim=-1,
    )


class _TileRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_D, eps):
        from tile_kernels.quant.norm_forward_kernel import norm_forward

        x_TD = x.reshape(-1, x.size(-1))
        if x_TD.stride(-1) != 1 or x_TD.stride(0) % 16 != 0:
            x_TD = x_TD.clone(memory_format=torch.contiguous_format)
        y_TD, rstd_T, norm_input_TD = norm_forward(x_TD, weight_D, eps, with_rstd=True)
        ctx.save_for_backward(norm_input_TD, weight_D, rstd_T)
        return y_TD.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        from tile_kernels.quant.norm_backward_kernel import norm_backward

        x_TD, weight_D, rstd_T = ctx.saved_tensors
        dx_TD, dw_D = norm_backward(grad.contiguous().view_as(x_TD), x_TD, weight_D, rstd_T)
        return dx_TD.view_as(grad), dw_D, None


def tile_rms_norm(input, weight, eps=None, *, normalized_shape):
    supported_dtypes = (torch.bfloat16, torch.float32)
    if input.device.type != "npu":
        raise ValueError("TileKernels RMSNorm requires a local NPU input tensor.")
    if input.shape[-1:] != normalized_shape:
        raise ValueError(
            f"Expected trailing dimension {normalized_shape}, got {tuple(input.shape)}."
        )
    if input.dtype not in supported_dtypes:
        raise ValueError(f"TileKernels RMSNorm requires BF16 or FP32 input, got {input.dtype}.")
    if input.dtype == torch.bfloat16 and input.size(-1) > 32768:
        raise ValueError("TileKernels RMSNorm requires BF16 width at most 32768.")
    if weight is not None and (
        input.device != weight.device
        or weight.dtype not in supported_dtypes
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "TileKernels RMSNorm requires contiguous local BF16 or FP32 weight "
            "on the same NPU as the input."
        )
    eps = torch.finfo(input.dtype).eps if eps is None else eps
    return _TileRMSNorm.apply(input, weight, eps)
