"""CPU checks for the installed handlers, including the FLA backward ABI."""

import sys
from types import SimpleNamespace

import pytest
import torch
from attn_gym.linear import chunk_gdn, gate_transform

from attn_gym_ascend import _native, gdn, primitives, short_conv


@pytest.fixture
def cpu_handlers(monkeypatch, route_npu):
    for module in (gdn, primitives, short_conv):
        monkeypatch.setattr(module, "require_a5", lambda device: None)
    return route_npu


@pytest.mark.parametrize("shape", [(1, 9, 2), (1, 9, 2, 16)])
@pytest.mark.parametrize("kind,bound", [("bounded", -3.0), ("softplus", None)])
def test_gate_math_and_gradients(cpu_handlers, shape, kind, bound):
    cpu_handlers("gate_transform", primitives.gate_transform)
    raw = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(2, requires_grad=True)
    bias = torch.randn(shape[2:], requires_grad=True)
    inputs = (raw, a, bias)
    out = gate_transform(*inputs, kind=kind, lower_bound=bound)
    ref = gate_transform(*inputs, kind=kind, lower_bound=bound, impl="reference")
    grad = torch.randn_like(ref)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, grad),
        torch.autograd.grad(ref, inputs, grad),
        atol=0,
        rtol=0,
    )


def test_l2norm_on_noncontiguous_rows(cpu_handlers):
    cpu_handlers("l2norm", primitives.l2norm)
    from attn_gym.linear import l2norm

    x = torch.randn(1, 2, 5, 8, requires_grad=True).transpose(1, 2)
    offsets = torch.tensor([0, 1, 1, 5], dtype=torch.int32)
    actual = l2norm(x, 0.02, cu_seqlens=offsets)
    expected = x / (x.square().sum(-1, keepdim=True) + 0.02).sqrt()
    grad = torch.randn_like(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad), torch.autograd.grad(expected, x, grad)
    )
    with pytest.raises(ValueError, match="kernel options"):
        l2norm(x, kernel_options={"vendor_option": True})


def test_gdn_call_and_gradient_slots(cpu_handlers, monkeypatch):
    cpu_handlers("chunk_gdn", gdn.chunk_gdn)
    offsets = torch.tensor([0, 65, 65, 68], dtype=torch.int32)
    q, k = (torch.randn(1, 68, 1, 128, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    v = torch.randn(1, 68, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, 68, 2, requires_grad=True)
    beta = torch.randn_like(g, dtype=torch.bfloat16, requires_grad=True)
    inputs = q, k, v, g, beta
    expected = {
        "layout": "BSND",
        "chunk_size": 64,
        "cu_seqlens": [0, 65, 68],
        "chunk_indices": (0, 0, 0, 1, 1, 0),
        "use_qk_l2norm_in_kernel": False,
    }
    inverse = torch.ones(1)
    cumulative = g.detach() * 2

    def forward(q_arg, k_arg, v_arg, gate, b, *, scale, **kwargs):
        assert scale == 0.125 and kwargs == expected
        assert b.dtype == torch.float32
        torch.testing.assert_close((q_arg, k_arg, v_arg, gate, b), (*inputs[:4], beta.float()))
        return torch.zeros_like(v), None, cumulative, inverse, None, None, q, k, None, None

    def backward(q_arg, k_arg, v_arg, cumsum, b, a, dy, scale, **kwargs):
        assert scale == 0.125 and kwargs == expected
        assert dy.is_contiguous() and a is inverse and cumsum is cumulative
        return tuple(
            torch.full_like(t, i)
            for t, i in zip((q_arg, k_arg, v_arg, b, g), (1, 2, 3, 5, 4), strict=True)
        )

    ops = SimpleNamespace(chunk_gated_delta_rule_fwd=forward, chunk_gated_delta_rule_bwd=backward)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))
    out, state = chunk_gdn(
        *inputs, scale=0.125, cu_seqlens=offsets, kernel_options={"backend": "fused"}
    )
    assert state is None
    out.sum().backward()
    for i, x in enumerate(inputs, 1):
        torch.testing.assert_close(x.grad, torch.full_like(x, i))
    with pytest.raises(ValueError, match="recurrent state"):
        chunk_gdn(*inputs, output_final_state=True)
    with pytest.raises(ValueError, match="backend"):
        chunk_gdn(*inputs, kernel_options={"backend": "warpdrive"})


@pytest.mark.parametrize("activation", [None, "silu"])
def test_short_conv_layout_and_gradients(cpu_handlers, monkeypatch, activation):
    cpu_handlers("causal_conv1d", short_conv.causal_conv1d)
    from attn_gym.linear import causal_conv1d

    offsets = torch.tensor([0, 2, 2, 7], dtype=torch.int32)
    x = torch.randn(1, 7, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(16, 4, dtype=torch.bfloat16, requires_grad=True)
    raw = torch.randn_like(x[0])
    dw = torch.randn_like(weight)

    def forward(t, w, *, cu_seqlens):
        torch.testing.assert_close((t, w), (x[0], weight.T))
        assert cu_seqlens == [0, 2, 7] and w.is_contiguous()
        return raw

    def backward(t, y, w, grad, *, query_start_loc, activation, input_layout):
        assert query_start_loc == [0, 2, 7] and grad.is_contiguous()
        assert input_layout == "TND"
        assert activation == int(y is not None)
        torch.testing.assert_close(grad, torch.ones_like(raw))
        if y is not None:
            torch.testing.assert_close(y, raw)
            grad = torch.ops.aten.silu_backward(grad, y)
        return grad, dw.T

    monkeypatch.setattr(_native, "causal_conv1d_fwd", forward)
    ops = SimpleNamespace(causal_conv1d_bwd=backward)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))
    out = causal_conv1d(x, weight, activation=activation, cu_seqlens=offsets)
    expected = torch.nn.functional.silu(raw) if activation else raw
    torch.testing.assert_close(out[0], expected)
    out.sum().backward()
    torch.testing.assert_close(weight.grad, dw)
    dx = torch.ones_like(raw)
    torch.testing.assert_close(
        x.grad[0], torch.ops.aten.silu_backward(dx, raw) if activation else dx
    )
    with pytest.raises(ValueError, match="recurrent state"):
        causal_conv1d(x, weight, return_final_state=True)
