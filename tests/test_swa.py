"""Verify TorchTitan's pure window shapes and the SparseFlashMLA ABI on CPU."""

import sys
from types import SimpleNamespace

import pytest
import torch
from attn_gym.sparse import AuxRequest, gather_attn

from attn_gym_ascend import swa


@pytest.fixture
def inputs(monkeypatch, route_npu):
    monkeypatch.setattr(swa, "require_a5", lambda device: None)
    route_npu("gather_attn", swa.gather_attn)
    return (
        torch.randn(1, 8, 12, 512, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(1, 1, 12, 512, dtype=torch.bfloat16, requires_grad=True),
        torch.empty(1, 1, 0, 512, dtype=torch.bfloat16),
        torch.empty(1, 12, 0, dtype=torch.int32),
    )


@pytest.mark.parametrize("packed", [True, False])
def test_window_layout_and_gradient_slots(inputs, monkeypatch, packed):
    q, kv, sparse, _ = inputs
    sparse.requires_grad_()
    sink = torch.randn(8, requires_grad=True)
    cu = torch.tensor([0, 3, 3, 11], dtype=torch.int32) if packed else None
    cu_k = torch.zeros_like(cu) if packed else None
    kwargs = {
        "attention_sink": sink,
        "sliding_window_size": 5,
        "cu_seqlens": cu,
        "cu_seqlens_k": cu_k,
    }
    lse = torch.randn(1, 12, 8)

    def metadata(**opts):
        assert opts["num_heads_q"] == 8 and opts["num_heads_kv"] == 1
        assert opts["has_ori_kv"] and not opts["has_cmp_kv"]
        assert opts["ori_mask_mode"] == 4 and opts["ori_win_left"] == 4
        assert opts["ori_win_right"] == 0 and opts["cmp_ratio"] == 1
        assert opts["cu_seqlens_q"].tolist() == ([0, 3, 3, 11, 12] if packed else [0, 12])
        return object()

    def fwd(query, **opts):
        torch.testing.assert_close(query, q[0].transpose(0, 1))
        torch.testing.assert_close(opts["ori_kv"], kv[0].transpose(0, 1))
        assert opts["sinks"] is sink and opts["return_softmax_lse"]
        assert opts["softmax_scale"] == 512**-0.5
        return torch.zeros_like(query), lse.clone()

    def bwd(query, grad, out, saved_lse, **opts):
        torch.testing.assert_close(saved_lse, lse)
        torch.testing.assert_close(grad, torch.ones_like(query))
        assert grad.is_contiguous() and opts["softmax_scale"] == 512**-0.5
        return grad, torch.full_like(opts["ori_kv"], 2), None, torch.full_like(sink, 3)

    ops = SimpleNamespace(
        sparse_flash_mla_metadata=metadata,
        sparse_flash_mla_grad_metadata=metadata,
        sparse_flash_mla=fwd,
        sparse_flash_mla_grad=bwd,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    result, aux = gather_attn(*inputs, **kwargs, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(aux.lse, lse.transpose(1, 2))
    assert not aux.lse.requires_grad and result.shape == q.shape
    result.sum().backward()
    torch.testing.assert_close(sparse.grad, torch.empty_like(sparse))
    for i, value in enumerate((q, kv, sink), start=1):
        torch.testing.assert_close(value.grad, torch.full_like(value, i))
    assert gather_attn(*inputs, **kwargs, return_aux=AuxRequest())[1].lse is None
    assert gather_attn(*inputs, **kwargs).shape == q.shape


def test_reject_cuda_options_before_launch(inputs):
    with pytest.raises(ValueError, match="kernel options"):
        gather_attn(*inputs, attention_sink=torch.randn(8), kernel_options={"backend": "triton"})
