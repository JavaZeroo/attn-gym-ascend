# SPDX-License-Identifier: BSD-3-Clause
"""Fused sigmoid-gated RMSNorm with FP32 intermediates."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_row_stats(
    X,
    Z,
    W,
    DY,
    RSTD,
    STATS,
    rows,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GRID: tl.constexpr,
    EPS: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    lane = tl.arange(0, BLOCK_D)
    for row in range(tl.program_id(0), rows, GRID):
        total = tl.full((BLOCK_D,), 0, tl.float32)
        rstd = tl.load(RSTD + row) if BACKWARD else 1.0
        for chunk in range(tl.cdiv(D, BLOCK_D)):
            col = chunk * BLOCK_D + lane
            off = row.to(tl.int64) * D + col
            live = col < D
            x = tl.load(X + off, mask=live, other=0).to(tl.float32)
            if BACKWARD:
                z = tl.load(Z + off, mask=live, other=0).to(tl.float32)
                w = tl.load(W + col, mask=live, other=0).to(tl.float32)
                dy = tl.load(DY + off, mask=live, other=0).to(tl.float32)
                total += (x * rstd) * (dy * tl.sigmoid(z) * w)
            else:
                total += x * x
        mean = tl.sum(total, axis=0) / D
        stat = mean if BACKWARD else tl.rsqrt(mean + EPS)
        tl.store(STATS + row, stat)


@triton.jit
def _gate_fwd(
    X,
    Z,
    W,
    Y,
    RSTD,
    rows,
    tiles,
    EPS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    if D > BLOCK_D:
        col += tl.program_id(1) * BLOCK_D
    lane = tl.arange(0, R)
    w = tl.load(W + col, mask=col < D, other=0).to(tl.float32)
    for t in range(pid, tiles, GRID):
        row = t * R + lane.to(tl.int64)
        off = row[:, None] * D + col[None, :]
        live = (row[:, None] < rows) & (col[None, :] < D)
        x = tl.load(X + off, mask=live, other=0).to(tl.float32)
        z = tl.load(Z + off, mask=live, other=0).to(tl.float32)
        if D > BLOCK_D:
            rstd = tl.load(RSTD + row, mask=row < rows, other=0)
        else:
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
            tl.store(RSTD + row, rstd, mask=row < rows)
        gate = tl.sigmoid(z)
        y = (x * rstd[:, None]) * w[None, :] * gate
        tl.store(Y + off, y, mask=live)


@triton.jit
def _gate_bwd(
    X,
    Z,
    W,
    RSTD,
    ROW_MEAN,
    DY,
    DX,
    DZ,
    PARTIAL,
    rows,
    tiles,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    if D > BLOCK_D:
        col += tl.program_id(1) * BLOCK_D
    lane = tl.arange(0, R)
    w = tl.load(W + col, mask=col < D, other=0).to(tl.float32)
    dw = tl.full((R, BLOCK_D), 0, tl.float32)
    for t in range(pid, tiles, GRID):
        row = t * R + lane.to(tl.int64)
        off = row[:, None] * D + col[None, :]
        live = (row[:, None] < rows) & (col[None, :] < D)
        x = tl.load(X + off, mask=live, other=0).to(tl.float32)
        z = tl.load(Z + off, mask=live, other=0).to(tl.float32)
        dy = tl.load(DY + off, mask=live, other=0).to(tl.float32)
        rstd = tl.load(RSTD + row, mask=row < rows, other=0)
        gate = tl.sigmoid(z)
        xhat = x * rstd[:, None]
        dnorm = dy * gate
        dxhat = dnorm * w[None, :]
        if D > BLOCK_D:
            mean = tl.load(ROW_MEAN + row, mask=row < rows, other=0)
        else:
            mean = tl.sum(xhat * dxhat, axis=1) / D
        dx = rstd[:, None] * (dxhat - xhat * mean[:, None])
        dz = (dy * (xhat * w[None, :])) * gate * (1.0 - gate)
        dw += dnorm * xhat
        tl.store(DX + off, dx, mask=live)
        tl.store(DZ + off, dz, mask=live)
    tl.store(PARTIAL + pid.to(tl.int64) * D + col, tl.sum(dw, 0), mask=col < D)


class SigmoidGatedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, weight, eps):
        x, z = x.contiguous(), z.contiguous()
        width = x.size(-1)
        rows = x.numel() // width
        block_width = min(1024, max(16, triton.next_power_of_2(width)))
        rows_per_tile = min(16, 2048 // block_width)
        tiles = triton.cdiv(rows, rows_per_tile)
        grid = min(128, tiles)
        chunks = triton.cdiv(width, block_width)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        y = torch.empty_like(x)
        if chunks > 1:
            stats_grid = min(128, rows)
            _gate_row_stats[(stats_grid,)](
                x,
                z,
                weight,
                None,
                rstd,
                rstd,
                rows,
                width,
                block_width,
                stats_grid,
                eps,
                False,
            )
        _gate_fwd[(grid, chunks)](
            x,
            z,
            weight,
            y,
            rstd,
            rows,
            tiles,
            eps,
            width,
            rows_per_tile,
            block_width,
            grid,
        )
        ctx.save_for_backward(x, z, weight, rstd)
        ctx.schedule = rows, tiles, width, rows_per_tile, block_width, grid, chunks
        return y

    @staticmethod
    def backward(ctx, dy):
        x, z, weight, rstd = ctx.saved_tensors
        rows, tiles, width, rows_per_tile, block_width, grid, chunks = ctx.schedule
        dx, dz = torch.empty_like(x), torch.empty_like(z)
        dy = dy.contiguous()
        row_mean = rstd
        if chunks > 1:
            row_mean = torch.empty_like(rstd)
            stats_grid = min(128, rows)
            _gate_row_stats[(stats_grid,)](
                x,
                z,
                weight,
                dy,
                rstd,
                row_mean,
                rows,
                width,
                block_width,
                stats_grid,
                0.0,
                True,
            )
        partial = torch.empty((grid, width), dtype=torch.float32, device=x.device)
        _gate_bwd[(grid, chunks)](
            x,
            z,
            weight,
            rstd,
            row_mean,
            dy,
            dx,
            dz,
            partial,
            rows,
            tiles,
            width,
            rows_per_tile,
            block_width,
            grid,
        )
        # Each program accumulated a disjoint set of rows in FP32.
        return dx, dz, partial.sum(dim=0).to(weight.dtype), None


def sigmoid_gated_rms_norm(input, gate, weight, eps=None):
    if input.device.type != "npu" or gate.device != input.device or weight.device != input.device:
        raise ValueError("Triton gated RMSNorm requires input, gate, and weight on the same NPU.")
    if input.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError("Triton gated RMSNorm requires BF16 input and gate.")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Triton gated RMSNorm requires BF16 or FP32 weight.")
    if input.shape != gate.shape or input.shape[-1:] != weight.shape:
        raise ValueError(
            "Triton gated RMSNorm requires matching input and gate shapes "
            f"with trailing dimension {tuple(weight.shape)}."
        )
    if input.numel() == 0:
        raise ValueError("Triton gated RMSNorm requires nonempty input and gate.")
    if input.numel() // input.size(-1) >= 2**31 or input.size(-1) >= 2**31:
        raise ValueError("Triton gated RMSNorm rows and width must fit in int32.")
    return SigmoidGatedRMS.apply(
        input,
        gate,
        weight.contiguous(),
        eps if eps is not None else torch.finfo(torch.float32).eps,
    )
