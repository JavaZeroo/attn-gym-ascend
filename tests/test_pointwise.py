# SPDX-License-Identifier: BSD-3-Clause
"""Independent CPU oracles for local layout, precision and gradients."""

import itertools
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from attn_gym_ascend.ops.activation import swiglu
from attn_gym_ascend.ops.norm import gated_rms_norm, grouped_rms_norm
from attn_gym_ascend.ops.rope import rotate_halves, rotate_pairs
from attn_gym_ascend.short_conv import dilated_conv1d


def compare(out, ref, inputs):
    torch.testing.assert_close(out, ref)
    grad = torch.randn_like(ref)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, grad, retain_graph=True),
        torch.autograd.grad(ref, inputs, grad),
    )


@pytest.mark.parametrize("dilation,length", [(1, 5), (2, 8), (3, 7), (8, 3)])
def test_dilated_convolution(dilation, length):
    def convolve(rows, weight, offsets, *, fused_silu_grad):
        assert fused_silu_grad

        def phase(x):
            return F.conv1d(F.pad(x.T, (weight.size(-1) - 1, 0)), weight, groups=rows.size(-1)).T

        return F.silu(torch.cat([phase(rows[a:b]) for a, b in itertools.pairwise(offsets)]))

    x = torch.randn(2, length, 4, dtype=torch.double, requires_grad=True)
    w = torch.randn(4, 1, 3, dtype=torch.double, requires_grad=True)
    y = dilated_conv1d(x.flatten(0, 1), w, seq_len=length, dilation=dilation, convolution=convolve)
    ref = F.silu(
        F.conv1d(F.pad(x.transpose(1, 2), (2 * dilation, 0)), w, dilation=dilation, groups=4)
    )
    compare(y, ref.transpose(1, 2).reshape_as(y), (x, w))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_swiglu_strided(monkeypatch, dtype):
    def fused(x, *, dim):
        assert x.is_contiguous() and dim == -1
        gate, up = x.chunk(2, dim)
        return F.silu(gate) * up

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_swiglu=fused))
    x = torch.randn(17, 9, 2, dtype=dtype).transpose(-1, -2).requires_grad_()
    compare(swiglu(x), F.silu(x[:, 0]) * x[:, 1], (x,))
    with pytest.raises(ValueError, match="gate/up"):
        swiglu(x[:, 0])


def test_rms_norm_rounding_and_independent_groups(monkeypatch):
    def rms(x, weight, *, epsilon):
        assert x.dtype == weight.dtype == torch.float32
        return (F.rms_norm(x, (x.shape[-1],), weight, epsilon),)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=rms))
    x = torch.randn(5, 24, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    w = torch.randn(24, dtype=x.dtype, requires_grad=True)
    y = gated_rms_norm(x, gate, w, 1e-5, torch.sigmoid)
    ref = F.rms_norm(x.float(), (24,), w.float(), 1e-5) * gate.float().sigmoid()
    compare(y, ref.to(x.dtype), (x, gate, w))
    y = grouped_rms_norm(x.float(), w, 1e-5, group_size=8)
    ref = F.rms_norm(x.float().view(5, 3, 8), (8,), eps=1e-5).view_as(x) * w.float()
    compare(y, ref, (x, w))


@pytest.mark.parametrize("halves, inverse", [(True, False), (False, True), (False, False)])
def test_rotary_layout_and_inverse(monkeypatch, halves, inverse):
    def kernel(x, cos, sin, *, rotary_mode):
        assert x.ndim == cos.ndim == sin.ndim == 4
        assert x.dtype == cos.dtype == sin.dtype
        if rotary_mode == "half":
            a, b = x.chunk(2, -1)
            r = torch.cat((-b, a), dim=-1)
        else:
            assert rotary_mode == "interleave"
            a, b = x[..., 0::2], x[..., 1::2]
            r = torch.stack((-b, a), dim=-1).flatten(-2)
        return x * cos + r * sin

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=kernel))
    angle = torch.randn(7, 1, 8)
    cache = torch.polar(torch.ones_like(angle), angle)
    x = torch.randn(7, 3, 16, requires_grad=True)
    if halves:
        y = rotate_halves(
            x,
            None,
            torch.cat([angle.cos(), angle.sin()], dim=-1)
            .unflatten(-1, (2, 8))
            .repeat(1, 1, 1, 2)
            .flatten(-2),
        )
        ref = torch.complex(*x.chunk(2, -1)) * cache
        ref = torch.cat([ref.real, ref.imag], -1)
    else:
        y = rotate_pairs(x, None, torch.view_as_real(cache), inverse=inverse)
        ref = torch.view_as_complex(x.view(7, 3, 8, 2)) * (cache.conj() if inverse else cache)
        ref = torch.view_as_real(ref).flatten(-2)
    compare(y, ref, (x,))
