# SPDX-License-Identifier: BSD-3-Clause
"""Local gated residual mixing and injection, without a stream mixing matrix."""


def gated_residual(
    x_TC, gamma, down, up, inject_weight, *, streams, dim, eps, seq_len, triton_mix
):
    if triton_mix:
        from fsdp_turbo.ops.text_gated_residual.text_gated_residual_triton import (
            text_gated_residual_triton,
        )

        output = text_gated_residual_triton(
            x_TC.unflatten(0, (-1, seq_len)),
            gamma,
            down,
            up,
            inject_weight,
            streams,
            dim,
            eps,
        )
    else:
        from cann_ops_transformer_custom.ops.mhc.text_gated_residual import (
            text_gated_residual,
        )

        output = text_gated_residual(
            x_TC.unsqueeze(0).contiguous(),
            down,
            up,
            inject_weight,
            channels=streams,
            gamma=gamma.float(),
            eps=eps,
        )
    if inject_weight is None:
        return output.flatten(0, 1)
    mixed_BLD, inject_BLS = output
    return mixed_BLD.flatten(0, 1), x_TC, inject_BLS.flatten(0, 1)


def update_residuals(update_TD, residual_TC, write_TS, *, seq_len):
    import torch_npu

    # QHC scales each stream independently, so there is no mixing matrix.
    return torch_npu.npu_mhc_post(
        residual_TC.view(-1, seq_len, write_TS.size(-1), update_TD.size(-1)),
        None,
        update_TD.unflatten(0, (-1, seq_len)),
        write_TS.float().unflatten(0, (-1, seq_len)),
    ).view_as(residual_TC)
