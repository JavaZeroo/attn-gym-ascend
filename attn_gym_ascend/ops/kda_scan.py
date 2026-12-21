# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local preparation, summary and finalization kernels for chunked KDA."""

import torch

from .._common import bounded_kda_limits, check_kda_bound, chunk_indices, kda_backward_gate

_CHUNK_SIZE = 64


def chunk_table(offsets):
    """Flat (document, chunk) pairs in packed sequence order."""
    return list(chunk_indices(tuple(offsets), _CHUNK_SIZE))


def merge_summaries(state, summaries, count, index, *, forward):
    """Compose neighboring affine maps into one caller-provided state."""
    from fla_npu.ops import ascendc

    ascendc.npu_merge_fwd_bwd_kernel(
        state, summaries, count, index, forward=forward, state_v_first=False
    )


class KDAStateScan(torch.autograd.Function):
    """Rank-local state scan. The caller supplies both boundary conditions.

    exchange(summary, forward=...) consumes a single [1,H,K,V+K] affine map
    for the outgoing document. It returns [N,H,K,V] initial states in forward
    and terminal cotangents in backward, including zeros for local documents.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        offsets,
        chunk_indices,
        exchange,
    ):
        from fla_npu.ops import ascendc

        check_kda_bound(lower_bound)
        limits = bounded_kda_limits(A_log, dt_bias)
        ctx.input_dtypes = [x.dtype for x in (q, k, v, raw_g, raw_beta, A_log, dt_bias)]
        ctx.bias_shape = dt_bias.shape
        q, k, v, raw_g, raw_beta = (x.squeeze(0).contiguous() for x in (q, k, v, raw_g, raw_beta))
        A_log, dt_bias = A_log.float(), dt_bias.float().reshape(-1)
        scale = q.shape[-1] ** -0.5
        (
            gk,
            aqk,
            akk,
            w,
            u,
            qg,
            kg,
            qg_scaled,
            q_hat,
            k_hat,
            q_rstd,
            k_rstd,
            beta_eff,
        ) = ascendc.npu_chunk_kda_fwd_prepare(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            scale,
            layout="TND",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_exp2=True,
            backward_mode="save",
        )
        # KDA summaries consume the already gated key, as does ChunkFwdH.
        summary = ascendc.npu_pre_process_fwd_kernel_merged(
            kg.unsqueeze(0),
            w.unsqueeze(0),
            u.unsqueeze(0),
            gk=gk.unsqueeze(0),
            cu_seqlens=offsets[-2:],
            chunk_size=_CHUNK_SIZE,
        )
        initial_state = exchange(summary, forward=True)
        h, v_new, _ = ascendc.npu_chunk_fwd_h(
            kg.unsqueeze(0),
            w.unsqueeze(0),
            u.unsqueeze(0),
            gk=gk.unsqueeze(0),
            initial_state=initial_state,
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
            use_exp2=True,
            state_v_first=False,
            save_new_value=True,
        )
        h, v_new = h.squeeze(0), v_new.squeeze(0)
        output = ascendc.npu_chunk_kda_fwd_finalize(
            qg_scaled,
            aqk,
            v_new,
            # Forward Finalize retains B even for packed NTD token inputs.
            h.unsqueeze(0),
            output_layout="TND",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            state_v_first=False,
        )
        ctx.save_for_backward(
            q_hat,
            k_hat,
            v,
            raw_g,
            beta_eff,
            A_log,
            dt_bias,
            limits,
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
        )
        ctx.offsets, ctx.chunk_indices, ctx.exchange = offsets, chunk_indices, exchange
        ctx.scale, ctx.lower_bound = scale, lower_bound
        return output.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        from fla_npu.ops import ascendc

        (
            q,
            k,
            v,
            raw_g,
            beta_eff,
            A_log,
            dt_bias,
            limits,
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
        ) = ctx.saved_tensors
        offsets = ctx.offsets
        chunk_indices = ctx.chunk_indices
        # Prepare, the boundary summary and DHU share the head-major output gradient.
        do = grad_output.squeeze(0).transpose(0, 1).contiguous()
        d_aqk, dv_local, dq_raw = ascendc.npu_chunk_kda_bwd_prepare(
            aqk,
            v_new,
            do,
            h,
            scale=ctx.scale,
            layout="NTD",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
        )
        # This summary API requires the vector gate in the token input dtype.
        summary = ascendc.npu_pre_process_bwd_kernel_merged(
            qg.unsqueeze(0),
            kg.unsqueeze(0),
            w.unsqueeze(0),
            do.unsqueeze(0),
            dv_local.unsqueeze(0),
            ctx.scale,
            _CHUNK_SIZE,
            gk=gk.to(qg.dtype).unsqueeze(0),
            cu_seqlens=offsets[:2],
        )
        dht = ctx.exchange(summary.unsqueeze(0), forward=False)
        dh, _, dv_scan = ascendc.npu_chunk_gated_delta_rule_bwd_dhu(
            qg.unsqueeze(0),
            kg.unsqueeze(0),
            w.unsqueeze(0),
            do.unsqueeze(0),
            dv_local.unsqueeze(0),
            ctx.scale,
            _CHUNK_SIZE,
            gK=gk.unsqueeze(0),
            # The caller propagates boundary dh0. DHU requires BF16 dht.
            dht=dht.to(qg.dtype),
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            use_exp2=True,
            transpose_state_layout=False,
        )
        raw_g, dt_bias = kda_backward_gate(raw_g, dt_bias, limits)
        # Finalize accepts head-major saved inputs and emits token-major gradients.
        dq, dk, dv, db, dg, dA, dbias = ascendc.npu_chunk_kda_bwd_finalize(
            q,
            k,
            v.transpose(0, 1).contiguous(),
            gk,
            raw_g.transpose(0, 1).contiguous(),
            beta_eff,
            A_log,
            dt_bias.reshape(q.shape[0], 128),
            akk,
            v_new,
            h,
            dh.squeeze(0),
            dv_scan.squeeze(0),
            d_aqk,
            dq_raw,
            scale=ctx.scale,
            lower_bound=ctx.lower_bound,
            output_layout="TND",
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
        )
        beta_TH = beta_eff.transpose(0, 1)
        db = db.float() * beta_TH * (1 - beta_TH)
        gradients = [
            *(x.unsqueeze(0) for x in (dq, dk, dv, dg, db)),
            dA,
            dbias.reshape(ctx.bias_shape),
        ]
        return (
            *[x.to(dtype) for x, dtype in zip(gradients, ctx.input_dtypes, strict=True)],
            None,
            None,
            None,
            None,
        )
