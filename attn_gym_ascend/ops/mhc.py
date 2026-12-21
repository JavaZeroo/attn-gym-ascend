# SPDX-License-Identifier: BSD-3-Clause
"""CANN mHC operators loaded at module construction."""

from __future__ import annotations

from typing import Any

import torch


def _ops():
    from cann_ops_transformer import ops

    return ops


def require_mhc_pre() -> None:
    """Require the paired training operators before touching a pre-mix input."""
    for name in ("mhc_pre_sinkhorn", "mhc_pre_sinkhorn_backward_v2"):
        if getattr(_ops(), name, None) is None:
            raise RuntimeError(
                f"Fused mHC pre training requires cann_ops_transformer.ops.{name} "
                "with pre_mix and its gradient. The older pre operator cannot propagate "
                "cross-layer gradients."
            )


class MhcPreSinkhorn(torch.autograd.Function):
    """Autograd bridge for the fused NPU mHC pre mixing operator."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        phi: torch.Tensor,
        alpha: torch.Tensor,
        bias: torch.Tensor,
        premix: torch.Tensor,
        hc_mult: int,
        num_iters: int,
        hc_eps: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        require_mhc_pre()
        # Mainline contract: scalars precede the training flag and the
        # optional ``pre_mix`` trails; HF32 follows the global
        # ``torch_npu.npu.aclnn.allow_hf32`` switch inside the dispatch layer.
        (
            h_in,
            h_post,
            h_res,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = _ops().mhc_pre_sinkhorn(
            x,
            phi,
            alpha,
            bias,
            hc_mult,
            num_iters,
            hc_eps,
            norm_eps,
            True,
            premix,
        )
        ctx.save_for_backward(
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        )
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return h_in, h_post, h_res, h_pre

    @staticmethod
    def backward(
        ctx: Any,
        grad_h_in: torch.Tensor | None,
        grad_h_post: torch.Tensor | None,
        grad_h_res: torch.Tensor | None,
        grad_h_pre: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:

        (
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = ctx.saved_tensors
        hc = h_pre.shape[-1]
        if grad_h_in is None:
            grad_h_in = torch.zeros_like(x.select(-2, 0))
        if grad_h_post is None:
            grad_h_post = torch.zeros_like(h_pre)
        if grad_h_res is None:
            grad_h_res = torch.zeros(
                *h_pre.shape[:-1], hc * hc, dtype=h_pre.dtype, device=h_pre.device
            )
        if grad_h_pre is None:
            grad_h_pre = torch.zeros_like(h_pre)
        # The backward operator handles the collapse gradient and the
        # cross-layer gradient of h_pre together; its h_res contract is
        # [B, S, N, N] while the forward returns [B, S, N * N].  The v2
        # backward takes ``pre_mix`` / ``grad_pre`` / ``hc_eps`` as
        # keyword-only arguments after the 12 positional tensors.
        (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
        ) = _ops().mhc_pre_sinkhorn_backward_v2(
            grad_h_in.contiguous(),
            grad_h_post.contiguous(),
            grad_h_res.unflatten(-1, (hc, hc)).contiguous(),
            x,
            phi,
            alpha,
            bias,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
            pre_mix=premix,
            grad_pre=grad_h_pre.contiguous(),
            hc_eps=ctx.hc_eps,
        )
        return (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
            None,
            None,
            None,
            None,
        )


def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int,
    num_iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused NPU mHC pre mixing.

    ``x`` is [B, S, N, D], ``phi`` is [N * N + 2 * N, N * D], ``alpha`` is
    [3], ``bias`` is [N * N + 2 * N] and ``premix`` is [B, S, N]. Returns
    ``(h_in, h_pre, h_post, h_res)``: ``h_in`` keeps ``x.dtype``, the
    coefficients are FP32 and ``h_res`` is [B, S, N * N].
    """
    if x.device.type != "npu":
        raise RuntimeError(f"mhc_pre_sinkhorn requires NPU tensors; got {x.device.type}.")
    h_in, h_post, h_res, h_pre = MhcPreSinkhorn.apply(
        x.contiguous(),
        phi.float().contiguous(),
        alpha.float().contiguous(),
        bias.float().contiguous(),
        premix.float().contiguous(),
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
    )
    return h_in, h_pre, h_post, h_res


class MhcPost(torch.autograd.Function):
    """Autograd bridge for the fused NPU mHC post operator."""

    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        comb: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(residual, comb, x, post)
        return _ops().mhc_post(residual, comb, x, post)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        residual, comb, x, post = ctx.saved_tensors
        grad_residual, grad_comb, grad_x, grad_post = _ops().mhc_post_backward(
            grad_output.contiguous(), residual, comb, x, post
        )
        return grad_residual, grad_comb, grad_x, grad_post
