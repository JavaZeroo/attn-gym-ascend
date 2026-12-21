# SPDX-License-Identifier: BSD-3-Clause
"""Keep mHC pre-mix gradients mandatory without blocking the post operator."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def mhc(monkeypatch):
    ops = SimpleNamespace(mhc_post=lambda r, c, x, p: r + x)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    name = "attn_gym_ascend.ops.mhc"
    monkeypatch.delitem(sys.modules, name, raising=False)
    import attn_gym_ascend.ops as package

    monkeypatch.setattr(package, "mhc", None, raising=False)
    try:
        yield importlib.import_module(name), ops
    finally:
        sys.modules.pop(name, None)


def test_old_pre_api_rejected_before_launch(mhc):
    module, ops = mhc
    x = torch.tensor(3.0)
    with pytest.raises(RuntimeError, match="ops.mhc_pre_sinkhorn "):
        module.require_mhc_pre()
    ops.mhc_pre_sinkhorn = lambda *args: pytest.fail("old pre must not run")
    with pytest.raises(RuntimeError, match="mhc_pre_sinkhorn_backward_v2"):
        module.MhcPreSinkhorn.apply(x, x, x, x, x, 4, 20, 1e-6, 1e-6)
    assert module.MhcPost.apply(x, x, x, x).item() == 6


@pytest.mark.parametrize("loss_slot", range(4))
def test_pre_cross_layer_gradient_and_missing_output_grads(mhc, loss_slot):
    module, ops = mhc
    x = torch.randn(2, 3, 4, 16, requires_grad=True)
    p = torch.randn(2, 3, 4, requires_grad=True)
    phi = torch.randn(24, 64, requires_grad=True)
    alpha = torch.randn(3, requires_grad=True)
    bias = torch.randn(24, requires_grad=True)

    def forward(*args):
        assert args[-1] is p and args[-2] is True
        return x[..., 0, :], p, x[..., 1, :], p, x, x, x, x

    def backward(d_in, d_post, d_res, *saved, pre_mix, grad_pre, hc_eps):
        assert pre_mix is p and hc_eps == 1e-6 and len(saved) == 9
        assert d_res.shape == (2, 3, 4, 4)
        for slot, grad in enumerate((d_in, d_post, d_res, grad_pre)):
            assert grad.is_contiguous()
            assert (grad == int(slot == loss_slot)).all()
        return None, None, None, None, 2 * grad_pre

    ops.mhc_pre_sinkhorn = forward
    ops.mhc_pre_sinkhorn_backward_v2 = backward
    outputs = module.MhcPreSinkhorn.apply(x, phi, alpha, bias, p, 4, 20, 1e-6, 1e-6)
    outputs[loss_slot].sum().backward()
    torch.testing.assert_close(p.grad, torch.full_like(p, 2 * int(loss_slot == 3)))
