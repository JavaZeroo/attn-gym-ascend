# SPDX-License-Identifier: BSD-3-Clause
"""Exercise mutation-free fake schemas, first-order gradients and the A/B oracle."""

from pathlib import Path

import pytest
import torch

from attn_gym_ascend.ops import grouped_norm as norm


@pytest.fixture
def simulate(monkeypatch):
    def run(x, w, width, eps, *, grad=None, inv=None):
        grouped = x.float().view(x.size(0), -1, width)
        gamma = 1 + w.float()
        if grad is None:
            inv = (grouped.square().mean(-1) + eps).rsqrt()
            return ((grouped * inv[..., None]).view_as(x) * gamma).to(x), inv
        normalized = grouped * inv[..., None]
        dz = (grad.float() * gamma).view_as(grouped)
        dx = (dz - normalized * (dz * normalized).mean(-1, keepdim=True)) * inv[..., None]
        return dx.view_as(x).to(x), (grad.float() * normalized.view_as(x)).sum(0).to(w)

    monkeypatch.setattr(norm, "_execute", run)


def test_schema(simulate):
    x = torch.randn(6, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)
    torch.library.opcheck(norm._forward, (x, w, 16, 1e-5))
    torch.library.opcheck(
        norm._backward, (x.detach(), w.detach(), torch.rand(6, 4), torch.randn_like(x), 16)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_noncontiguous_inputs_and_gradient(simulate, dtype):
    def f(x, w):
        return norm.grouped_offset_rms_norm(x, w, group_size=15, eps=1e-5)

    compiled = torch.compile(f, backend="eager", dynamic=True, fullgraph=True)
    for rows in (5, 11):
        x = torch.randn(3, rows, 45, dtype=dtype, requires_grad=True).transpose(0, 1)
        w = torch.randn(90, requires_grad=True)[::2]
        result = compiled(x, w)
        values = x.float().unflatten(-1, (-1, 15))
        inv = (values.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        ref = ((values * inv).reshape_as(x) * (1 + w)).to(x)
        torch.testing.assert_close(result, ref)
        dy = torch.randn_like(result)
        torch.testing.assert_close(
            torch.autograd.grad(result, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)
        )


def test_contract():
    f = norm.grouped_offset_rms_norm
    x = torch.empty(2, 6, device="meta")
    w = x.new_empty(6)
    assert f(x, w, group_size=3, eps=1e-5).shape == x.shape
    for group in (0, 4, 8193):
        with pytest.raises(ValueError):
            f(x, w, group_size=group, eps=1e-5)
    with pytest.raises(ValueError, match="weight"):
        f(x, w[:3], group_size=3, eps=1e-5)


def test_comparison_uses_equal_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from local_cases import grouped_cases

    for a, b in zip(grouped_cases(42), grouped_cases(42, fused=False), strict=True):
        assert a.name == b.name
        for name in a.inputs:
            assert torch.equal(a.inputs[name], b.inputs[name])
