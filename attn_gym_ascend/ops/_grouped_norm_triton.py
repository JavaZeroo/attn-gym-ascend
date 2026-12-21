# SPDX-License-Identifier: BSD-3-Clause
"""One grid spans all residual streams. T = rows, G = streams, D = stream width."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _dot(
    X,
    W,
    Grad,
    Inv,
    Mean,
    rows,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    PARTS: tl.constexpr,
):
    # An 8192-element backward does not fit the A5 fused reduction.
    # Reduce each row in smaller tiles, then write dx and dw in parallel.
    pid = tl.program_id(0)
    group = pid % G
    part = pid // G
    for row in range(part.to(tl.int64), rows, PARTS):
        total = tl.full((BLOCK,), 0.0, tl.float32)
        for b in range(tl.cdiv(D, BLOCK)):
            lane = b * BLOCK + tl.arange(0, BLOCK)
            col = group.to(tl.int64) * D + lane
            offset = row * (G * D) + col
            x = tl.load(X + offset, lane < D, other=0.0).to(tl.float32)
            dy = tl.load(Grad + offset, lane < D, other=0.0).to(tl.float32)
            gamma = 1.0 + tl.load(W + col, lane < D, other=0.0).to(tl.float32)
            total += dy * gamma * x
        index = row * G + group
        tl.store(Mean + index, tl.sum(total, axis=0) * tl.load(Inv + index) / D)


@triton.jit(do_not_specialize=["rows"])
def _grouped_norm(
    X,
    Weight,
    Y,
    Rstd,
    DY,
    DW,
    Mean,
    rows,
    eps,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    PARTS: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid % G
    part = pid // G
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    channel = group.to(tl.int64) * D + lane
    gamma = tl.load(Weight + channel, mask=lane < D, other=0).to(tl.float32) + 1.0
    if BACKWARD:
        dw = tl.full((BLOCK,), 0, tl.float32)
    for start in range(part.to(tl.int64) * R, rows, PARTS * R):
        row = start + tl.arange(0, R).to(tl.int64)
        offset = row[:, None] * (G * D) + channel[None, :]
        mask = (row[:, None] < rows) & (lane[None, :] < D)
        x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
        stat = Rstd + row * G + group
        if BACKWARD:
            inv = tl.load(stat, mask=row < rows, other=0.0)
            dy = tl.load(DY + offset, mask, other=0.0).to(tl.float32)
            norm = x * inv[:, None]
            dz = dy * gamma[None, :]
            if D > BLOCK:
                mean = tl.load(Mean + row * G + group, mask=row < rows, other=0.0)
            else:
                mean = tl.sum(dz * norm, axis=1) / D
            result = inv[:, None] * (dz - norm * mean[:, None])
            dw += tl.sum(dy * norm, axis=0)
        else:
            inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            tl.store(stat, inv, mask=row < rows)
            result = (x * inv[:, None]) * gamma[None, :]
        if Y.dtype.element_ty != tl.float32:
            result = result.to(Y.dtype.element_ty, fp_downcast_rounding="rtne")
        tl.store(Y + offset, result, mask)
    if BACKWARD:
        tl.store(DW + part.to(tl.int64) * (G * D) + channel, dw, mask=lane < D)


def launch(x, weight, width, eps, *, grad=None, inv=None):
    rows, channels = x.shape
    groups = channels // width
    block = max(16, triton.next_power_of_2(width))
    if grad is not None and width > 4096:
        block = 2048
    tile = max(1, min(16, 4096 // block))
    parts = max(1, min(256 // groups, triton.cdiv(rows, tile)))
    backward = grad is not None
    with torch.npu.device(x.device):
        output = torch.empty_like(x)
        if backward:
            partial = torch.empty((parts, channels), device=x.device, dtype=torch.float32)
        else:
            partial = None
            inv = torch.empty((rows, groups), device=x.device, dtype=torch.float32)
        mean = None
        tiles = triton.cdiv(width, block)
        if backward and tiles > 1:
            mean = torch.empty_like(inv)
            _dot[(groups * parts,)](x, weight, grad, inv, mean, rows, groups, width, block, parts)
        _grouped_norm[(groups * parts, tiles)](
            x,
            weight,
            output,
            inv,
            grad,
            partial,
            mean,
            rows,
            eps,
            groups,
            width,
            block,
            tile,
            parts,
            backward,
        )
        if backward:
            return output, partial.sum(0).to(weight.dtype)
        return output, inv
