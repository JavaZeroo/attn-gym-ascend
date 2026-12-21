"""Exercise FLA ABI contracts on CPU without loading a hardware backend."""

import sys
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from attn_gym_ascend import _native
from attn_gym_ascend.gdn import fused_gdn, turbo_gdn
from attn_gym_ascend.short_conv import packed_conv1d


@pytest.mark.parametrize("head_first", [True, False])
def test_fused_gdn_backward_uses_normalized_cache(monkeypatch, head_first):
    shape = (2, 3, 7, 128) if head_first else (7, 3, 128)
    gates = (2, 7, 3) if head_first else (7, 3)
    q, k, v, g, b = (
        torch.randn(size, requires_grad=True) for size in (shape, shape, shape, gates, gates)
    )
    offsets = None if head_first else torch.tensor([0, 2, 2, 7])
    seen = {}

    def forward(q_, k_, v_, gate, beta, *, scale, **opts):
        assert opts["layout"] == ("BNSD" if head_first else "BSND")
        assert opts["cu_seqlens"] == (None if head_first else [0, 2, 7])
        assert opts["chunk_indices"] == (None if head_first else (0, 0, 1, 0))
        assert opts["use_qk_l2norm_in_kernel"]
        assert scale == 128**-0.5
        if not head_first:
            assert q_.shape == (1, *shape)
        q_hat, k_hat, q_rstd, k_rstd = q_ + 4, k_ + 2, gate + 3, gate + 1
        seen.update(q=q_hat, k=k_hat, q_rstd=q_rstd, k_rstd=k_rstd, opts=opts)
        out = v_.transpose(1, 2) if head_first else v_
        return out.contiguous(), None, gate, beta, None, None, q_hat, k_hat, q_rstd, k_rstd

    def backward(q_, k_, v_, gate, beta, inv, dy, scale, *, q_rstd, k_rstd, **opts):
        assert opts == seen["opts"] and dy.is_contiguous()
        assert all(
            seen[key] is value
            for key, value in zip(
                ("q", "k", "q_rstd", "k_rstd"), (q_, k_, q_rstd, k_rstd), strict=True
            )
        )
        return q_, k_, dy.transpose(1, 2) if head_first else dy, beta, gate

    ops = SimpleNamespace(chunk_gated_delta_rule_fwd=forward, chunk_gated_delta_rule_bwd=backward)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))
    out = fused_gdn(q, k, v, g, b, cu_seqlens=offsets, head_first=head_first)
    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v, g, b), dy)
    torch.testing.assert_close(out, v.transpose(1, 2) if head_first else v)
    torch.testing.assert_close(
        grads, (q + 4, k + 2, dy.transpose(1, 2) if head_first else dy, g, b)
    )
    with pytest.raises(ValueError, match="BNSD"):
        fused_gdn(q, k, v, g, b, head_first=True, cu_seqlens=torch.tensor([0, 7]))


def test_turbo_gdn_dense_layout(monkeypatch):
    def run(q, k, v, g, b, **kwargs):
        assert q.shape == k.shape == v.shape == (2, 7, 3, 128)
        assert g.shape == b.shape == (2, 7, 3)
        assert g.dtype == b.dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"]
        return v, None

    module = "fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(chunk_gated_delta_rule_ascendc=run))
    x = torch.randn(2, 3, 7, 128)
    y = torch.randn(2, 7, 3, dtype=torch.bfloat16)
    torch.testing.assert_close(turbo_gdn(x, x, x, y, y, head_first=True), x.transpose(1, 2))


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("graph", [True, False])
def test_packed_conv_matches_reference(monkeypatch, fused, graph):
    def reference(x, w, ends):
        return torch.cat(
            [
                F.conv1d(part.T, w, padding=w.shape[-1] - 1, groups=w.shape[0])[:, : len(part)].T
                for i, j in pairwise(ends)
                if (part := x[i:j]).numel()
            ]
        )

    def forward(x, w, *, cu_seqlens):
        assert w.is_contiguous()
        assert cu_seqlens == [0, 3, 4, 9]
        return reference(x, w.T.unsqueeze(1), cu_seqlens)

    def backward(x, w, dy, *, cu_seqlens, preactivation):
        assert (preactivation is not None) == fused
        if fused:
            dy = torch.ops.aten.silu_backward(dy, preactivation)
        # Inside a custom op the dispatcher excludes autograd. Accumulate
        # the causal adjoint explicitly and compare it to PyTorch below.
        dx, dw = torch.zeros_like(x), torch.zeros_like(w)
        for start, end in pairwise(cu_seqlens):
            for offset in range(min(end - start, len(w))):
                t = len(w) - offset - 1
                dx[start : end - offset] += dy[start + offset : end] * w[t]
                dw[t] += (dy[start + offset : end] * x[start : end - offset]).sum(0)
        return dx, dw

    monkeypatch.setattr(_native, "causal_conv1d_fwd", forward)
    monkeypatch.setattr(_native, "causal_conv1d_bwd", backward)
    x = torch.randn(9, 4, requires_grad=True)
    w = torch.randn(4, 1, 4, requires_grad=True)
    ends = [0, 3, 4, 9]
    out = packed_conv1d(x, w, ends, fused_silu_grad=fused, graph_capture=graph)
    expected = F.silu(reference(x, w, ends))
    grad = torch.randn_like(out)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(
        torch.autograd.grad(out, (x, w), grad), torch.autograd.grad(expected, (x, w), grad)
    )
