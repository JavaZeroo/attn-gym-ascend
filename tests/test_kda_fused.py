# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Raw projections, rank-local scan and FX boundary contracts."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from attn_gym_ascend.ops.kda import fused_kda
from attn_gym_ascend.ops.kda_scan import KDAStateScan, chunk_table


def inputs():
    base = (1, 9, 3)
    shapes = [(*base, 128)] * 4 + [base, (3,), (3, 128)]
    return [torch.randn(shape, dtype=torch.bfloat16).requires_grad_() for shape in shapes]


def test_graph_retains_runtime_boundaries(monkeypatch):
    boundaries = torch.tensor([0, 4, 4, 9])
    tensors = inputs()
    calls = []

    def forward(q, k, v, g, beta, **opts):
        assert opts["A_log"].dtype == opts["dt_bias"].dtype == torch.float32
        assert opts["lower_bound"] == -5 and opts["layout"] == "TND"
        calls.append(opts["cu_seqlens"])
        opts["q_hat_out"].copy_(q.transpose(0, 1))
        opts["k_hat_out"].copy_(k.transpose(0, 1))
        opts["beta_eff_out"].copy_(beta.float().T.sigmoid())
        return v.clone(), None, *(torch.zeros_like(q) for _ in range(10))

    def backward(q, k, v, beta, *cache, **opts):
        assert q.shape == k.shape == (3, 9, 128)
        assert v.shape == (9, 3, 128)
        calls.append(opts["cu_seqlens"])
        return (
            q.transpose(0, 1).contiguous(),
            k.transpose(0, 1).contiguous(),
            cache[-2].clone(),
            torch.ones_like(beta),
            opts["raw_g"].clone(),
            None,
            opts["A_log"].clone(),
            opts["dt_bias"].clone(),
        )

    ops = SimpleNamespace(npu_chunk_kda_fwd=forward, npu_chunk_kda_bwd=backward)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))

    def run(ends, *args):
        output = fused_kda(*args, cu_seqlens=ends, lower_bound=-5.0)
        return (output, *torch.autograd.grad(output.sum(), args))

    graph = make_fx(run, tracing_mode="symbolic")(boundaries, *tensors)
    assert calls == []
    assert "attn_gym_ascend.kda_fwd" in graph.code and "attn_gym_ascend.kda_bwd" in graph.code
    q, k, v, gate, beta, a_log, bias = tensors
    b = beta.float().sigmoid()
    expected = (v, q, k, torch.ones_like(v), gate, (b * (1 - b)).to(beta), a_log, bias)
    for ends in (boundaries, torch.tensor([0, 1, 3, 9])):
        actual = graph(ends, *tensors)
        torch.testing.assert_close(actual, expected)
    assert calls == [[0, 4, 9]] * 2 + [[0, 1, 3, 9]] * 2


@pytest.mark.parametrize("n", [2, 4, 6])
def test_scan_boundary_directions_and_gradients(monkeypatch, n):
    tensors = inputs()
    q, k, v, g, b, a, bias = tensors
    offsets = [0, n, 9]
    assert chunk_table([0, 65, 65, 66]) == [0, 0, 0, 1, 2, 0]
    schedule = chunk_table(offsets)
    assert schedule == [0, 0, 1, 0]
    directions = []

    def prepare(q, k, v, g, beta, scale, **kwargs):
        assert kwargs["chunk_indices"] == schedule and kwargs["cu_seqlens"] == offsets
        assert kwargs["layout"] == "TND"
        qt, kt, vt = (x.transpose(0, 1) for x in (q, k, v))
        return (
            qt.float(),
            qt,
            kt,
            kt,
            vt,
            qt,
            kt,
            qt,
            qt,
            kt,
            qt[..., 0],
            kt[..., 0],
            beta.float().sigmoid().T,
        )

    def summary(*args, cu_seqlens, **kwargs):
        assert cu_seqlens == ([0, n] if directions else [n, 9])
        shape = (3, 128, 256) if directions else (1, 3, 128, 256)
        return torch.full(shape, len(directions) + 1.0)

    def exchange(x, *, forward):
        assert x.shape == (1, 3, 128, 256)
        assert torch.all(x == (1 if forward else 2))
        directions.append(forward)
        return x.new_full((2, 3, 128, 128), 3 if forward else 4)

    def fwd_h(kg, w, u, *, initial_state, **kwargs):
        assert torch.all(initial_state == 3)
        return initial_state.unsqueeze(0), u, None

    def dhu(*args, dht, **kwargs):
        assert torch.all(dht == 4) and dht.dtype == q.dtype
        return dht.unsqueeze(0), None, args[3]

    def finalize(q, k, v, gk, raw, beta, a, bias, akk, val, h, dh, dv, *args, **kwargs):
        assert kwargs["output_layout"] == "TND"
        return (
            q.transpose(0, 1),
            k.transpose(0, 1),
            dv.transpose(0, 1),
            torch.ones_like(beta.T),
            raw.transpose(0, 1),
            a,
            bias,
        )

    ops = SimpleNamespace(
        npu_chunk_kda_fwd_prepare=prepare,
        npu_pre_process_fwd_kernel_merged=summary,
        npu_chunk_fwd_h=fwd_h,
        npu_chunk_kda_fwd_finalize=lambda qt, aqk, val, *a, **kw: val.transpose(0, 1),
        npu_chunk_kda_bwd_prepare=lambda aqk, val, dy, *a, **kw: (aqk, val, dy),
        npu_pre_process_bwd_kernel_merged=summary,
        npu_chunk_gated_delta_rule_bwd_dhu=dhu,
        npu_chunk_kda_bwd_finalize=finalize,
    )
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))
    y = KDAStateScan.apply(*tensors, -5.0, offsets, schedule, exchange)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, tensors, dy)
    assert directions == [True, False]
    b_eff = b.float().sigmoid()
    torch.testing.assert_close(y, v)
    torch.testing.assert_close(grads, (q, k, dy, g, (b_eff * (1 - b_eff)).to(b), a, bias))


@pytest.mark.parametrize("bound", [-5.25, -100, 0, float("nan")])
def test_raw_and_cp_kda_reject_unsafe_gate_before_calling_fla(monkeypatch, bound):
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=SimpleNamespace()))
    args = inputs()
    with pytest.raises(ValueError, match="lower_bound"):
        fused_kda(*args, lower_bound=bound)
    with pytest.raises(ValueError, match="lower_bound"):
        KDAStateScan.apply(*args, bound, [0, 9], [0, 0], None)


def test_raw_softplus_rejects_excessive_decay(monkeypatch):
    monkeypatch.setattr("attn_gym_ascend.kda.require_a5", lambda _: None)
    args = inputs()
    with torch.no_grad():
        args[3].fill_(8)
        args[5].zero_()
        args[6].zero_()
    with pytest.raises(ValueError, match="log gates"):
        fused_kda(*args, lower_bound=None, normalize=False)


@pytest.mark.parametrize(
    "bound, value", [(None, 88), (None, -90), (-3.5, 90), (-3.5, -90), (-5.0, float("nan"))]
)
def test_reject_unsafe_gain_before_prepare_or_exchange(monkeypatch, bound, value):
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=SimpleNamespace()))
    args = inputs()
    args[5].detach()[1] = value
    with pytest.raises(RuntimeError, match="A_log"):
        fused_kda(*args, lower_bound=bound)
    if bound is not None:
        with pytest.raises(RuntimeError, match="A_log"):
            KDAStateScan.apply(*args, bound, [0, 9], [0, 0], None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward_gate_handles_overflow_without_clipping_cancellation(dtype):
    from attn_gym_ascend._common import bounded_kda_limits, kda_backward_gate

    big = float(torch.tensor(2e38, dtype=dtype))
    raw = torch.tensor([[[big, -big, 0.25]], [[-big, big, -0.5]]], dtype=dtype)
    bias = torch.tensor([big, -big, 0.125])
    gain_bounds = torch.tensor([-80.0])
    limits = bounded_kda_limits(gain_bounds, bias)
    assert limits.device.type == "cpu"
    adjusted, corrected = kda_backward_gate(raw, bias, limits)
    assert adjusted.isfinite().all()
    assert torch.count_nonzero(corrected) == 0
    for log_gain in (-80.0, 0.0, 80.0):
        gain = torch.tensor(log_gain, dtype=torch.float64).exp()
        ref = (gain * (raw.double() + bias.double())).sigmoid()
        torch.testing.assert_close((gain * adjusted.double()).sigmoid(), ref)
    assert not adjusted[1, 0, :2].count_nonzero()
    other = torch.full_like(bias, 2.0**101)
    unchanged, same = kda_backward_gate(raw, other, bounded_kda_limits(gain_bounds, other))
    assert unchanged is raw and same is other


@pytest.mark.parametrize("normalize,sigmoid", [(False, False), (True, True)])
def test_unbounded_gate_uses_transformed_npu_backward(monkeypatch, normalize, sigmoid):
    from attn_gym_ascend import kda, primitives

    monkeypatch.setattr(primitives, "require_a5", lambda _: None)
    seen = []

    def run(q, k, v, g, b, initial, **options):
        seen.append(options)
        assert g.dtype == b.dtype == torch.float32
        assert initial is None
        return ((q.float() + k.float() + v.float() + g) * b.unsqueeze(-1)).to(v.dtype), None

    monkeypatch.setattr(kda, "chunk_kda", run)
    q, k, v, g, b, a, bias = inputs()
    g, b, a, bias = [t.detach().float().requires_grad_() for t in (g, b, a, bias)]
    with torch.no_grad():
        a.copy_(torch.tensor([64.0, 0.0, -64.0]))
        g[..., 0, :].fill_(-88.0)
        g[..., 2, :].fill_(6.2e27)
        bias.zero_()
    args = (q, k, v, g, b, a, bias)
    ends = torch.tensor([0, 2, 2, 9])
    y = fused_kda(*args, cu_seqlens=ends, normalize=normalize, sigmoid=sigmoid)
    assert len(seen) == 1 and seen[0]["cu_seqlens"] is ends
    gate = (
        -a.double().exp()[:, None] * torch.nn.functional.softplus(g.double() + bias.double())
    ).float()
    q0, k0 = q, k
    if normalize:
        q0, k0 = [primitives.l2norm(x, 1e-6, cu_seqlens=ends, kernel_options=None) for x in (q, k)]
    ref = run(q0, k0, v, gate, b.sigmoid() if sigmoid else b, None)[0]
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(y)
    actual, expected = (torch.autograd.grad(t, args, dy) for t in (y, ref))
    for grad, control in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, control, rtol=2e-4, atol=1e-15)


@pytest.mark.parametrize("ends", [[0, 9], [0, 2, 7, 9]])
def test_transformed_grad_has_only_fresh_starts_zeroed(monkeypatch, ends):
    from attn_gym_ascend import _native, kda

    q, k, v, g, b = inputs()[:5]
    gate, beta = g.float(), b.float()

    def forward(q, k, v, g, beta, **kwargs):
        return v.transpose(0, 1).contiguous(), None, *[q] * 9

    def backward(q, k, v, beta, *cache, **kwargs):
        return q, k, v, beta, torch.full_like(gate[0], 1.5e-8)

    monkeypatch.setattr(_native, "chunk_kda_fwd", forward)
    monkeypatch.setattr(_native, "chunk_kda_bwd", backward)
    out = kda.AscendChunkKDA.apply(q, k, v, gate, beta, 1.0, ends, 64)
    (dg,) = torch.autograd.grad(out.sum(), gate)
    expected = torch.full_like(gate, 1.5e-8)
    expected[:, ends[:-1]] = 0
    torch.testing.assert_close(dg, expected, atol=0, rtol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_raw_and_summary_reject_nonfinite_bias_before_launch(monkeypatch, value):
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=SimpleNamespace()))
    args = inputs()
    args[-1].detach()[0, 0] = value
    with pytest.raises(RuntimeError, match="dt_bias"):
        fused_kda(*args, lower_bound=-5.0)
    with pytest.raises(RuntimeError, match="dt_bias"):
        KDAStateScan.apply(*args, -5.0, [0, 9], [0, 0], None)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "gain,value,exponent",
    [
        (-64, 6.2e27, 38),
        (40, -40, 74),
        (64, -64, 84),
        (-40, 2.4e17, 80),
        (-64, -24, 120),
        (-64, -40, 120),
        (-64, -88, 120),
    ],
)
def test_large_softplus_cotangent_stays_finite(monkeypatch, dtype, gain, value, exponent):
    def recurrent(q, k, v, log_gate, beta, state, **kwargs):
        # e0 at token 0, retained by the second token's gate.
        return log_gate.exp(), None

    monkeypatch.setattr("attn_gym_ascend.kda.chunk_kda", recurrent)
    q = torch.zeros(1, 2, 2, 128, dtype=torch.bfloat16)
    raw = torch.full_like(q, value, dtype=dtype, requires_grad=True)
    a = torch.full((2,), float(gain), requires_grad=True)
    bias = torch.zeros(2, 128, requires_grad=True)
    out = fused_kda(q, q, q, raw, q[..., 0], a, bias, normalize=False, sigmoid=False)
    grad = float(2**exponent)
    actual = torch.autograd.grad(out[0, 1, :, 0].sum() * grad, (raw, a, bias))

    x, scale, b = [t.double().detach().requires_grad_() for t in (raw, a, bias)]
    gate = -scale.exp()[:, None] * torch.nn.functional.softplus(x + b)
    target = torch.autograd.grad(gate.exp()[0, 1, :, 0].sum() * grad, (x, scale, b))
    for got, expected in zip(actual, target, strict=True):
        assert got.isfinite().all()
        torch.testing.assert_close(
            got.double(), expected, rtol=torch.finfo(torch.bfloat16).eps, atol=0
        )
