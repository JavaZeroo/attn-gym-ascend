# SPDX-License-Identifier: BSD-3-Clause
"""Local MXFP4 projections with BF16 backward and straight-through gradients."""

import torch
from torch.nn import functional as F


def quantize_mxfp4(weight):
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(weight.contiguous(), dst_type=torch_npu.float4_e2m1fn_x2)


def mxfp4_matmul(inputs, packed, scale):
    import torch_npu

    activations, activation_scale = torch_npu.npu_dynamic_mx_quant(
        inputs.contiguous(), dst_type=torch.float8_e4m3fn
    )
    return torch_npu.npu_quant_matmul(
        activations,
        packed.transpose(-1, -2),
        scale.transpose(-3, -2),
        pertoken_scale=activation_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32],
        x2_dtype=torch_npu.float4_e2m1fn_x2,
    )


class MXFP4Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight):
        ctx.save_for_backward(inputs, weight)
        padded = F.pad(inputs, (0, 0, 0, (-len(inputs)) % 16))
        return mxfp4_matmul(padded, *quantize_mxfp4(weight))[: len(inputs)]

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        grad = grad.to(torch.bfloat16)
        dx = grad @ weight.bfloat16() if ctx.needs_input_grad[0] else None
        dw = grad.T @ inputs.bfloat16() if ctx.needs_input_grad[1] else None
        return dx, dw


class StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, projected):
        ctx.master_dtype = master.dtype
        return projected

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.master_dtype), None
