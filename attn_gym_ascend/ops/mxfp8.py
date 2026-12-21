# SPDX-License-Identifier: BSD-3-Clause
"""Batched MXFP8 projections with a shared row order and exponents for W and W.T.

T: tokens, K: selected experts per token, R: routed rows, E: active experts,
B: experts in a bucket, P: padded rows, I/O: input/output widths, D: width.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

import torch


@dataclass(frozen=True)
class _Bucket:
    positions: tuple[int, ...]
    sizes: tuple[int, ...]
    expert_indices: torch.Tensor  # [B]
    source_indices: torch.Tensor  # [B, P]
    padding_mask: torch.Tensor  # [B, P]

    def gather(self, x_RD):
        rows = x_RD.index_select(0, self.source_indices.flatten())
        return rows.view(*self.source_indices.shape, -1).masked_fill(
            self.padding_mask.unsqueeze(-1), 0
        )


def buckets(counts, *, device):
    # Rows have already been sorted by expert. Limit temporary weight
    # storage and pad the reduction dimension of dW to whole G32 groups.
    by_size = defaultdict(list)
    offset = 0
    for position, size in enumerate(counts):
        by_size[(size + 31) // 32].append((position, size, offset))
        offset += size
    for blocks, group in sorted(by_size.items()):
        columns_P = torch.arange(32 * blocks, device=device)
        for start in range(0, len(group), 16):
            positions, sizes, offsets = zip(*group[start : start + 16], strict=True)
            pad_BP = columns_P >= torch.tensor(sizes, device=device)[:, None]
            indices_BP = columns_P + torch.tensor(offsets, device=device)[:, None]
            yield _Bucket(
                positions,
                sizes,
                torch.tensor(positions, device=device),
                indices_BP.masked_fill(pad_BP, 0),
                pad_BP,
            )


def pack_weight(weight_BOI):
    """One E8M0 exponent per square tile, shared by W and its transpose."""
    if weight_BOI.dtype != torch.float32:
        raise TypeError("MXFP8 requires FP32 expert weights before packing")
    batch, rows, cols = weight_BOI.shape
    if rows % 64 or cols % 64:
        raise ValueError("Both projection widths must contain pairs of G32 groups")
    tiles = weight_BOI.reshape(batch, rows // 32, 32, cols // 32, 32)
    # Keep zero tiles away from subnormal divisors on the device.
    peak = tiles.abs().amax(dim=(2, 4)).clamp_min(2.0**-120)
    exponent = (peak / 448.0).log2().ceil().clamp(-100, 127)
    values = tiles / exponent.exp2()[:, :, None, :, None]
    codes_BOI = values.reshape_as(weight_BOI).clamp(-448, 448).to(torch.float8_e4m3fn)
    scale = (exponent.to(torch.int32) + 127).to(torch.uint8)
    pairs = scale[:, :, None, :].expand(-1, -1, 32, -1)
    return codes_BOI, pairs.reshape(batch, rows, cols // 64, 2).contiguous()


def _pack_rows(x, *, dy=False):
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(), dst_type=torch.float8_e4m3fn, scale_alg=1 if dy else 0
    )


def _matmul(left, right, *, output_dtype):
    """Compute a batched A @ B.T with adjacent G32 scales paired."""
    import torch_npu

    for codes, scale in (left, right):
        expected = (*codes.shape[:-1], (codes.size(-1) + 63) // 64, 2)
        if (
            codes.dtype != torch.float8_e4m3fn
            or scale.dtype not in (torch.uint8, torch_npu.float8_e8m0fnu)
            or scale.shape != expected
        ):
            raise ValueError("Expected E4M3 data and paired E8M0 scales")
    a, a_scale = left
    b, b_scale = right
    return torch_npu.npu_quant_matmul(
        a,
        b.transpose(-2, -1),
        b_scale.transpose(-3, -2),
        pertoken_scale=a_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
        output_dtype=output_dtype,
    )


def rotate(x_BDP):
    # Identical orthogonal transforms on both operands preserve dY.T @ X
    # before quantization. Use the token dimension, never the expert axis.
    batch, width, length = x_BDP.shape
    result_BDP = x_BDP.float()
    for stride in (1, 2, 4, 8, 16):
        pairs = result_BDP.reshape(batch, width, -1, 2, stride)
        a, b = pairs.unbind(dim=-2)
        result_BDP = torch.cat([a + b, a - b], -1).reshape(batch, width, length)
    return (result_BDP * (1.0 / sqrt(32))).to(x_BDP.dtype)


class OrderedRows(torch.autograd.Function):
    """Accumulate the K contributions to each input in slot order."""

    @staticmethod
    def forward(ctx, hidden_TI, order_R, num_choices):
        ctx.save_for_backward(order_R)
        ctx.num_choices = num_choices
        return hidden_TI.index_select(0, order_R // num_choices)

    @staticmethod
    def backward(ctx, grad_RI):
        (order_R,) = ctx.saved_tensors
        # Each assignment has its own slot. Avoid repeated-index BF16 adds.
        slots_RI = torch.empty_like(grad_RI).index_copy(0, order_R, grad_RI)
        slots_TKI = slots_RI.view(-1, ctx.num_choices, grad_RI.size(-1))
        total_TI = slots_TKI[:, 0].float()
        for i in range(1, ctx.num_choices):
            total_TI = total_TI + slots_TKI[:, i].float()
        return total_TI.to(grad_RI.dtype), None, None


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_RI, weight_EOI, groups, bf16_backward):
        ctx.save_for_backward(x_RI, weight_EOI)
        ctx.groups = groups
        ctx.bf16_backward = bf16_backward
        outputs = [None] * weight_EOI.size(0)
        for group in groups:
            x_BPI = group.gather(x_RI)
            w_BOI = weight_EOI.index_select(0, group.expert_indices)
            y_BPO = _matmul(_pack_rows(x_BPI), pack_weight(w_BOI), output_dtype=torch.bfloat16)
            for i, position in enumerate(group.positions):
                outputs[position] = y_BPO[i, : group.sizes[i]]
        return torch.cat(outputs)

    @staticmethod
    def backward(ctx, dy_RO):
        x_RI, weight_EOI = ctx.saved_tensors
        dy_RO = dy_RO.bfloat16()
        need_x, need_w = ctx.needs_input_grad[:2]
        dx = [None] * weight_EOI.size(0)
        dw_EOI = torch.empty_like(weight_EOI) if need_w else None
        for group in ctx.groups:
            dy_BPO = group.gather(dy_RO)
            if need_x:
                w_BOI = weight_EOI.index_select(0, group.expert_indices)
                if ctx.bf16_backward:
                    dx_BPI = torch.bmm(dy_BPO, w_BOI.bfloat16())
                else:
                    dx_BPI = _matmul(
                        _pack_rows(dy_BPO, dy=True),
                        pack_weight(w_BOI.transpose(-2, -1).contiguous()),
                        output_dtype=torch.bfloat16,
                    )
                for i, position in enumerate(group.positions):
                    dx[position] = dx_BPI[i, : group.sizes[i]]
            if dw_EOI is not None:
                x_BPI = group.gather(x_RI)
                dy_BOP = dy_BPO.transpose(-2, -1)
                if ctx.bf16_backward:
                    dw_BOI = torch.bmm(dy_BOP, x_BPI).float()
                else:
                    dw_BOI = _matmul(
                        _pack_rows(rotate(dy_BOP.contiguous()), dy=True),
                        _pack_rows(rotate(x_BPI.transpose(-2, -1).contiguous())),
                        output_dtype=torch.float32,
                    )
                dw_EOI.index_copy_(0, group.expert_indices, dw_BOI)
        return torch.cat(dx) if need_x else None, dw_EOI, None, None


def make_mxfp8_linear(mx_mm, config):
    """Bind the explicit-weight functional equivalent of TorchAO's jit_quant handler."""
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    def linear(input: torch.Tensor, *, weight: torch.Tensor) -> torch.Tensor:
        # Match the TorchAO-Ascend MXFP8LinearConfig jit_quant handler. The
        # plugin has no functional wrapper that takes an explicit weight.
        return mx_mm.apply(
            input,
            weight,
            config.get_key_dtype("inputs"),
            config.get_key_dtype("weight"),
            config.get_key_dtype("grads"),
            config.block_size,
            KernelPreference.AUTO,
            None,
            None,
            ScaleCalculationMode.FLOOR,
            False,
            None,
            config.quant_mode,
        )

    return linear
