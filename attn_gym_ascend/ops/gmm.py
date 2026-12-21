# SPDX-License-Identifier: BSD-3-Clause
"""Local grouped projections and weight gradients. No expert or rank communication."""

import torch


def _k_split(left, right, groups, *, by_count):
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        [left.t()],
        [right],
        bias=None,
        group_list=groups,
        split_item=3,
        group_type=2,
        group_list_type=1 if by_count else 0,
    )[0]


def weight_grad_by_counts(input_rows, grad_output_rows, counts):
    """X.T @ dY in [group, in, out] order, using per-expert row counts."""
    return _k_split(input_rows, grad_output_rows, counts, by_count=True)


def weight_grad(grad_output_rows, input_rows, group_end_offsets, *, direct=False):
    """Contract tokens in one K-split GEMM, returning [group, out, in]."""

    # dY.T @ X produces the target order directly. Keep X.T @ dY for
    # callers that rely on the original layout and arithmetic.
    left, right = (grad_output_rows, input_rows) if direct else (input_rows, grad_output_rows)
    result = _k_split(left, right, group_end_offsets.to(torch.int64), by_count=False)
    return result if direct else result.transpose(-2, -1)


def _rows_mm(rows, weight, offsets, *, packed=False):
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        [rows],
        [weight],
        bias=None,
        group_list=offsets,
        split_item=3 if packed else 2,
        group_type=0,
        group_list_type=0,
    )[0]


def mapped_rows_mm(input_rows, weight_projection, group_end_offsets, *, transpose=True):
    """Read mapped home/slot rows; unmapped remote experts have zero tokens."""
    full_projection, group_indices = weight_projection
    group_token_counts = group_end_offsets.diff(prepend=group_end_offsets.new_zeros(1)).to(
        torch.int64
    )
    full_group_end_offsets = (
        group_token_counts.new_zeros(full_projection.shape[0])
        .scatter_(0, group_indices, group_token_counts)
        .cumsum(0)
    )
    weight = full_projection.transpose(-2, -1) if transpose else full_projection
    return _rows_mm(input_rows, weight, full_group_end_offsets)


class GroupedMatmul(torch.autograd.Function):
    """Read [E,O,I] weights. Optionally pack the transposed weights for split_item=3."""

    @staticmethod
    def forward(ctx, rows, weight, offsets, direct, packed):
        ctx.direct, ctx.packed = direct, packed
        ctx.save_for_backward(rows, weight, offsets)
        transposed = weight.transpose(-2, -1)
        if packed:
            transposed = transposed.contiguous()
        return _rows_mm(rows, transposed, offsets, packed=packed)

    @staticmethod
    def backward(ctx, grad):
        rows, weight, offsets = ctx.saved_tensors
        grad = grad.contiguous()
        d_rows = (
            _rows_mm(grad, weight, offsets, packed=ctx.packed) if ctx.needs_input_grad[0] else None
        )
        d_weight = (
            weight_grad(grad, rows, offsets, direct=ctx.direct)
            if ctx.needs_input_grad[1]
            else None
        )
        return d_rows, d_weight, None, None, None


def grouped_linear(input_RI, weight_EOI, offsets_E, *, direct_weight_grad=False, packed=False):
    """Differentiate a grouped linear projection, retaining gradients for empty input."""
    if input_RI.device.type != "npu" or input_RI.dtype != torch.bfloat16:
        raise ValueError("Ascend grouped linear requires BF16 Ascend activations.")
    if input_RI.size(0) == 0:
        return _empty_rows(input_RI, weight_EOI)
    weight = weight_EOI.bfloat16()
    offsets = offsets_E.to(device=input_RI.device, dtype=torch.int64)
    if packed:
        weight, offsets = weight.contiguous(), offsets.contiguous()
    return GroupedMatmul.apply(input_RI.contiguous(), weight, offsets, direct_weight_grad, packed)


def _empty_rows(x, weight):
    # Empty receive ranks still need both edges for the dispatch backward.
    zero = x.sum() + weight[:0].sum()
    return x.new_empty((0, weight.size(1))) + zero.to(x.dtype)


def quantized_grouped_linear(
    x, weight, offsets, *, backend, format_name, in_features, out_features=None, config=None
):
    """Adapt [E,O,I] expert weights to TorchAO-Ascend's two local GMM contracts."""
    if format_name == "W4A8":
        if x.ndim != 2 or x.size(1) != in_features:
            raise ValueError("W4A8 requires input [R, I]")
        if (
            weight.ndim != 3
            or weight.size(0) == 0
            or weight.shape[1:] != (out_features, in_features)
        ):
            raise ValueError("W4A8 requires flattened native weight [E, O, I]")
    elif format_name == "MXFP8":
        if x.ndim != 2 or x.size(1) != in_features or x.dtype != torch.bfloat16:
            raise ValueError("MXFP8 grouped linear requires BF16 input [R, I]")
    else:
        raise ValueError(f"Unsupported grouped quantization format: {format_name}")
    if (
        offsets.ndim != 1
        or offsets.numel() != weight.size(0)
        or offsets.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"{format_name} requires one integer cumulative end-offset per expert")
    if not x.size(0):
        return _empty_rows(x, weight)
    if format_name == "W4A8":
        # The native dispatch expects EIO, even for square projections.
        return backend(
            x=x,
            weight=weight.bfloat16().transpose(-2, -1),
            group_list=offsets.to(device=x.device, dtype=torch.int64),
            block_size=32,
        )
    return backend(
        x=x,
        weight=weight.bfloat16(),
        group_list=offsets.to(torch.int64),
        config=config,
        grad_enabled=torch.is_grad_enabled(),
        group_list_type=0,
        weight_layout="EOI",
    )
