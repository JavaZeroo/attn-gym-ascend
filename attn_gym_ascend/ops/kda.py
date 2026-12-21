# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) 2026 Tianjin University
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Packed KDA with the raw gate, Q/K normalization and sigmoid fused in FLA.

The public Attention Gym handler takes transformed gates. This entry takes the
projection and its parameters and must propagate all seven gradients instead.
Only the two graph operators below convert runtime boundaries to host lists.
"""

import torch
from torch.autograd.function import once_differentiable

from .._common import (
    bounded_kda_limits,
    check_kda_bound,
    check_kda_gain,
    host_offsets,
    kda_backward_gate,
)

_CHUNK = 64


@torch.library.custom_op(
    "attn_gym_ascend::kda_fwd",
    mutates_args=(),
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor A_log, Tensor dt_bias, "
        "Tensor? cu_seqlens, float scale, float? lower_bound, bool normalize, bool sigmoid) "
        "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
        "Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor)"
    ),
)
def _forward(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, scale, lower_bound, normalize, sigmoid):
    from fla_npu.ops import ascendc

    check_kda_bound(lower_bound)
    limits = bounded_kda_limits(A_log, dt_bias)
    # The optimized TND path exports NTD caches. Allocate output buffers inside
    # the operator so functionalization sees no mutations of the inputs.
    tokens, heads, width = q.shape
    q_hat = q.new_empty((heads, tokens, width)) if normalize else None
    k_hat = k.new_empty((heads, tokens, width)) if normalize else None
    q_rstd = q.new_empty((heads, tokens), dtype=torch.float32) if normalize else None
    k_rstd = k.new_empty((heads, tokens), dtype=torch.float32) if normalize else None
    beta_eff = beta.new_empty((heads, tokens), dtype=torch.float32) if sigmoid else None
    out, _, gk, aqk, akk, w, _, qg, kg, v_new, h, _ = ascendc.npu_chunk_kda_fwd(
        q,
        k,
        v,
        g,
        beta,
        layout="TND",
        cu_seqlens=host_offsets(cu_seqlens, tokens),
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        disable_recompute=True,
        scale=scale,
        chunk_size=_CHUNK,
        use_qk_l2norm_in_kernel=normalize,
        use_beta_sigmoid_in_kernel=sigmoid,
        use_exp2=True,
        q_hat_out=q_hat,
        k_hat_out=k_hat,
        q_rstd_out=q_rstd,
        k_rstd_out=k_rstd,
        beta_eff_out=beta_eff,
    )
    return out, gk, aqk, akk, w, qg, kg, v_new, h, q_hat, k_hat, q_rstd, k_rstd, beta_eff, limits


@_forward.register_fake
def _fake_forward(
    q, k, v, g, beta, A_log, dt_bias, cu_seqlens, scale, lower_bound, normalize, sigmoid
):
    tokens, heads, width = q.shape
    chunks = (
        (tokens + _CHUNK - 1) // _CHUNK
        if cu_seqlens is None
        else torch.library.get_ctx().new_dynamic_size()
    )
    key = (heads, tokens, width)
    mat = (heads, tokens, _CHUNK)
    row = (heads, tokens)
    return (
        q.new_empty(v.shape),
        q.new_empty(key, dtype=torch.float32),
        q.new_empty(mat),
        q.new_empty(mat),
        q.new_empty(key),
        q.new_empty(key),
        q.new_empty(key),
        v.new_empty((heads, tokens, v.shape[-1])),
        q.new_empty((chunks, heads, width, v.shape[-1])),
        q.new_empty(key) if normalize else None,
        k.new_empty(key) if normalize else None,
        q.new_empty(row, dtype=torch.float32) if normalize else None,
        k.new_empty(row, dtype=torch.float32) if normalize else None,
        beta.new_empty(row, dtype=torch.float32) if sigmoid else None,
        torch.empty(2, device="cpu", dtype=torch.float32),
    )


@torch.library.custom_op(
    "attn_gym_ascend::kda_bwd",
    mutates_args=(),
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor g, Tensor A_log, Tensor dt_bias, "
        "Tensor limits, Tensor? cu_seqlens, Tensor? gk, Tensor? aqk, Tensor? akk, Tensor? w, Tensor? qg, "
        "Tensor? kg, Tensor? v_new, Tensor? h, Tensor? q_rstd, Tensor? k_rstd, "
        "Tensor dy, float scale, float? lower_bound) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
)
def _backward(
    q,
    k,
    v,
    beta,
    g,
    A_log,
    dt_bias,
    limits,
    cu_seqlens,
    gk,
    aqk,
    akk,
    w,
    qg,
    kg,
    v_new,
    h,
    q_rstd,
    k_rstd,
    dy,
    scale,
    lower_bound,
):
    from fla_npu.ops import ascendc

    raw, bias = kda_backward_gate(g, dt_bias, limits)
    dq, dk, dv, db, dg, _, dA, dbias = ascendc.npu_chunk_kda_bwd(
        q,
        k,
        v,
        beta,
        gk,
        aqk,
        akk,
        w,
        qg,
        kg,
        v_new,
        h,
        dy,
        scale,
        raw_g=raw,
        A_log=A_log,
        dt_bias=bias.reshape(v.shape[1], q.shape[-1]),
        chunk_size=_CHUNK,
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        cu_seqlens=host_offsets(cu_seqlens, v.shape[0]),
        disable_recompute=True,
        use_exp2=True,
        state_v_first=False,
        implementation="optimized",
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        layout="TND",
    )
    return dq, dk, dv, dg.to(g.dtype), db, dA, dbias


@_backward.register_fake
def _fake_backward(
    q,
    k,
    v,
    beta,
    g,
    A_log,
    dt_bias,
    limits,
    cu_seqlens,
    gk,
    aqk,
    akk,
    w,
    qg,
    kg,
    v_new,
    h,
    q_rstd,
    k_rstd,
    dy,
    scale,
    lower_bound,
):
    # The Q/K caches can be head-major. Their gradients are always token-major.
    tokens, heads = v.shape[:2]
    return (
        q.new_empty((tokens, heads, q.shape[-1])),
        k.new_empty((tokens, heads, k.shape[-1])),
        v.new_empty(v.shape),
        g.new_empty(g.shape),
        beta.new_empty(beta.shape),
        A_log.new_empty(A_log.shape),
        dt_bias.new_empty((heads, q.shape[-1])),
    )


class FusedKDA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, g, beta, A_log, dt_bias, cu_seqlens, scale, lower_bound, normalize, sigmoid
    ):
        out, *cache, q_hat, k_hat, q_rstd, k_rstd, beta_eff, limits = _forward(
            q, k, v, g, beta, A_log, dt_bias, cu_seqlens, scale, lower_bound, normalize, sigmoid
        )
        ctx.save_for_backward(
            q_hat if normalize else q,
            k_hat if normalize else k,
            v,
            beta_eff if sigmoid else beta,
            g,
            A_log,
            dt_bias,
            limits,
            cu_seqlens,
            *cache,
            q_rstd,
            k_rstd,
        )
        ctx.scale, ctx.lower_bound, ctx.sigmoid = scale, lower_bound, sigmoid
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, beta, *cache = ctx.saved_tensors
        if ctx.sigmoid:
            beta = beta.T.contiguous()
        dq, dk, dv, dg, db, dA, dbias = _backward(
            q, k, v, beta, *cache, grad_output.contiguous(), ctx.scale, ctx.lower_bound
        )
        if ctx.sigmoid:
            db = db.float() * beta * (1 - beta)
        return dq, dk, dv, dg, db, dA, dbias.reshape(-1), None, None, None, None, None


class _SoftplusDecay(torch.autograd.Function):
    """Form the decay derivative before scaling it by an upstream gradient."""

    @staticmethod
    def forward(ctx, logits, log_gain):
        # Keep exp(x + A) in the normal range even if exp(x) would flush to
        # zero. In this tail the next term in softplus is below one FP32 ulp.
        gate = -torch.where(
            logits < -40.0,
            (logits.clamp_max(-40.0) + log_gain).exp(),
            log_gain.exp() * torch.nn.functional.softplus(logits),
        )
        ctx.save_for_backward(logits, log_gain, gate)
        return gate

    @staticmethod
    def backward(ctx, dy):
        logits, log_gain, gate = ctx.saved_tensors
        # dy * softplus(logits) and dy * exp(log_gain) can each overflow
        # even though both final derivatives are finite.
        # The reverse problem occurs in the negative tail. The decay itself
        # can flush to zero before a large dy brings the result back into
        # range. There softplus and sigmoid both equal exp(x) to FP32
        # precision. Split the exponent so the product stays representable.
        tail = logits < -20.0
        root = ((logits.clamp_max(-20.0) + log_gain) * 0.5).exp()
        small = -(dy * root) * root
        slope = -log_gain.exp() * logits.sigmoid()
        dx = torch.where(tail, small, dy * slope)
        da = torch.where(tail, small, dy * gate)
        return dx, da.sum_to_size(log_gain.shape)


def _softplus_kda(q, k, v, raw, beta, gain, bias, offsets, scale, normalize, sigmoid):
    # A5 V2 raw backward only accepts a bounded sigmoid. The plugin also
    # ships an NPU backward for transformed log gates, including d_gate.
    from ..kda import chunk_kda as transformed
    from ..primitives import l2norm

    check_kda_gain(gain, bounded=False)
    logits = raw.float() + bias.float().reshape(raw.shape[-2:])
    a = gain.float()[:, None]
    gate = _SoftplusDecay.apply(logits, a)
    if normalize:
        q, k = (l2norm(t, 1e-6, cu_seqlens=offsets, kernel_options=None) for t in (q, k))
    beta = beta.float().sigmoid() if sigmoid else beta.float()
    return transformed(
        q,
        k,
        v,
        gate,
        beta,
        None,
        cu_seqlens=offsets,
        scale=scale,
        output_final_state=False,
        fastmath=True,
        kernel_options=None,
    )[0]


def fused_kda(
    q,
    k,
    v,
    raw_gate,
    beta,
    A_log,
    dt_bias,
    *,
    cu_seqlens=None,
    scale=None,
    lower_bound=None,
    normalize=True,
    sigmoid=True,
):
    """Run local raw-gate KDA on [1,T,H,128] tensors. No recurrent state."""
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128:
        raise ValueError("fused_kda expects packed [1, T, H, 128] inputs")
    if (
        k.shape != q.shape
        or v.shape != q.shape
        or raw_gate.shape != q.shape
        or beta.shape != q.shape[:-1]
    ):
        raise ValueError("KDA requires matching Q/K/V, gate and beta token/head dimensions")
    if A_log.shape != (q.shape[2],) or dt_bias.numel() != q.shape[2] * q.shape[3]:
        raise ValueError("KDA requires one A_log per head and one bias per channel")
    if lower_bound is not None:
        check_kda_bound(lower_bound)
    if cu_seqlens is not None and not isinstance(cu_seqlens, torch.Tensor):
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int64, device="cpu")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if lower_bound is None:
        return _softplus_kda(
            q, k, v, raw_gate, beta, A_log, dt_bias, cu_seqlens, scale, normalize, sigmoid
        )
    packed = [x[0].contiguous() for x in (q, k, v, raw_gate, beta)]
    # Keep parameter casts and reshapes outside the Function. Autograd restores
    # their original shapes and dtypes, including BF16 checkpoint parameters.
    return FusedKDA.apply(
        *packed,
        A_log.float(),
        dt_bias.float().reshape(-1),
        cu_seqlens,
        scale,
        lower_bound,
        normalize,
        sigmoid,
    ).unsqueeze(0)


def chunk_kda(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    lower_bound=None,
    chunk_size=64,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    cp_context=None,
    *,
    A_log=None,
    dt_bias=None,
    **kwargs,
):
    """Compatibility entry for explicit FLA callers. Return (output, None)."""
    if kwargs:
        raise ValueError(f"unsupported arguments: {', '.join(sorted(kwargs))}")
    if cp_context is not None:
        raise ValueError("KDA does not accept cp_context")
    if allow_neg_eigval:
        raise ValueError("KDA does not support allow_neg_eigval")
    if (
        initial_state is not None
        or output_final_state
        or return_intermediate_states
        or state_v_first
    ):
        raise ValueError("KDA training does not support recurrent or intermediate states")
    if chunk_size != _CHUNK or disable_recompute:
        raise ValueError("KDA requires chunk_size=64 and default recompute policy")
    if cu_seqlens_cpu is not None:
        cu_seqlens = cu_seqlens_cpu
    if not use_gate_in_kernel:
        if (
            A_log is not None
            or dt_bias is not None
            or use_qk_l2norm_in_kernel
            or use_beta_sigmoid_in_kernel
        ):
            raise ValueError("Use the raw-gate path for fused normalization and sigmoid")
        from attn_gym.linear import chunk_kda as dispatch

        return dispatch(q, k, v, g, beta, scale=scale, cu_seqlens=cu_seqlens)
    if A_log is None or dt_bias is None:
        raise ValueError("Raw gate KDA requires A_log and dt_bias")
    if safe_gate != (lower_bound is not None):
        raise ValueError("Set safe_gate and lower_bound together")
    return fused_kda(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        scale=scale,
        lower_bound=lower_bound,
        normalize=use_qk_l2norm_in_kernel,
        sigmoid=use_beta_sigmoid_in_kernel,
    ), None
