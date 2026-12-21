from collections.abc import Mapping

import torch

from ._common import check_kda_gate, host_offsets, require_a5, validate_chunk_options


def _to_ntd(x):
    return x.squeeze(0).transpose(0, 1).contiguous()


def _from_ntd(x):
    return x.transpose(0, 1).unsqueeze(0).contiguous()


class AscendChunkKDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, beta, scale, cu_seqlens, chunk_size):
        from ._native import chunk_kda_fwd

        q_ntd, k_ntd, v_ntd, gate_ntd, beta_ntd = map(_to_ntd, (q, k, v, gate, beta))
        (
            output,
            _,
            gate_cumsum,
            Aqk,
            Akk,
            w,
            _,
            qg,
            kg,
            v_new,
            h,
        ) = chunk_kda_fwd(
            q_ntd,
            k_ntd,
            v_ntd,
            gate_ntd,
            beta_ntd,
            cu_seqlens=cu_seqlens,
            scale=float(scale),
            chunk_size=chunk_size,
        )
        ctx.save_for_backward(
            gate, beta, q_ntd, k_ntd, v_ntd, gate_cumsum, Aqk, Akk, w, qg, kg, v_new, h
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        return output.unsqueeze(0).type_as(q)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        from ._native import chunk_kda_bwd

        gate, beta, q, k, v, gk, Aqk, Akk, w, qg, kg, v_new, h = ctx.saved_tensors
        dq, dk, dv, db, dg = chunk_kda_bwd(
            q,
            k,
            v,
            beta[0].contiguous(),
            gk,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            grad_output[0].contiguous(),
            gate[0].contiguous(),
            cu_seqlens=ctx.cu_seqlens,
            scale=ctx.scale,
            chunk_size=ctx.chunk_size,
        )
        # Each packed document starts with a zero state. Its first gate
        # multiplies that zero, but the reverse scan can leave cancellation
        # noise. Clear only the fresh starts before differentiating the raw
        # gate, where even a tiny residual can be amplified by exp(A_log).
        if dg.size(0):
            if len(ctx.cu_seqlens) == 2:
                dg[0].zero_()
            else:
                starts = dg.new_tensor(ctx.cu_seqlens[:-1], dtype=torch.long)
                dg.index_fill_(0, starts, 0.0)
        return (
            _from_ntd(dq),
            _from_ntd(dk),
            _from_ntd(dv),
            dg.unsqueeze(0),
            db.unsqueeze(0),
            None,
            None,
            None,
        )


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    output_final_state: bool,
    fastmath: bool,
    kernel_options: Mapping[str, object] | None,
) -> tuple[torch.Tensor, None]:
    require_a5(q.device)
    validate_chunk_options("chunk_kda", initial_state, output_final_state, kernel_options)
    if q.shape[0] != 1 or q.shape[-1] != 128 or v.shape[-1] != 128:
        raise ValueError("Ascend chunk_kda currently requires [1, T, H, 128] inputs")
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v)):
        raise TypeError("Ascend chunk_kda currently requires BF16 Q/K/V")
    if gate.dtype != torch.float32 or beta.dtype != torch.float32:
        raise TypeError("Ascend chunk_kda currently requires FP32 gate and beta")
    if not fastmath:
        raise ValueError("Ascend chunk_kda currently requires fastmath=True")
    check_kda_gate(gate)
    output = AscendChunkKDA.apply(
        q, k, v, gate, beta, scale, host_offsets(cu_seqlens, q.shape[1]), 64
    )
    return output, None
