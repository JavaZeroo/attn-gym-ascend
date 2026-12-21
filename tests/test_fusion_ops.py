"""Device-independent mask, padding, graph and autograd contracts."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from attn_gym_ascend.ops import fusion, qsa, varlen


@pytest.mark.parametrize("window,mode", [((-1, -1), 0), ((-1, 0), 3), ((4, 0), 4)])
@pytest.mark.parametrize("lse", [True, False])
def test_tnd_empty_docs_and_statistics(monkeypatch, window, mode, lse):
    def fwd(q, k, v, heads, layout, **kw):
        assert layout == "TND" and heads == 2 and kw["sparse_mode"] == mode
        assert kw["actual_seq_qlen"] == [2, 5] and kw["actual_seq_kvlen"] == [3, 6]
        m = torch.arange(10.0).reshape(5, 2, 1).expand(-1, -1, 8).contiguous()
        return q.clone(), m, torch.ones_like(m)

    def bwd(q, k, v, dy, heads, layout, **kw):
        assert kw["actual_seq_qlen"] == [2, 5] and kw["actual_seq_kvlen"] == [3, 6]
        assert kw["sparse_mode"] == mode
        return dy.clone(), torch.full_like(k, 2), torch.full_like(v, 3)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fusion_attention=fwd, npu_fusion_attention_grad=bwd),
    )
    q, k, v = (torch.randn(n, 2, 16, dtype=torch.bfloat16, requires_grad=True) for n in (5, 6, 6))
    cu_q = torch.tensor([0, 2, 2, 5])
    cu_k = torch.tensor([0, 3, 3, 6])
    if not lse:
        monkeypatch.setattr(varlen, "_lse", lambda *a: pytest.fail("unrequested statistics"))
    result = varlen.varlen_attn(
        q, k, v, cu_q, cu_k, 3, 3, window_size=window, return_aux=SimpleNamespace(lse=lse)
    )
    if lse:
        y, aux = result
        assert aux.tolist() == [[0, 1, 4, 5, 6], [2, 3, 7, 8, 9]] and not aux.requires_grad
    else:
        y = result
    torch.testing.assert_close(y, q)
    grads = torch.autograd.grad(y.sum(), (q, k, v))
    for i, grad in enumerate(grads, 1):
        assert torch.all(grad == i)


def test_varlen_rejects_unpaired_empty_spans():
    x = torch.empty(4, 2, 128)
    with pytest.raises(NotImplementedError, match="paired"):
        varlen._sequence_ends(x, x, torch.tensor([0, 0, 4]), torch.tensor([0, 2, 4]), 4, 4)


@pytest.mark.parametrize("saved", [True, False])
def test_bnsd_projection_layout_and_backward(monkeypatch, saved):
    q, k, v = (torch.randn(6, 2, width, requires_grad=True) for width in (16, 16, 8))
    mask = torch.ones(6, 6, dtype=torch.bool).triu(1)

    def fwd(q, k, v, *, head_num, input_layout, atten_mask, **kw):
        assert input_layout == "BNSD" and atten_mask is mask
        assert q.shape == k.shape == v.shape == (1, 2, 6, 16)
        assert not v[..., 8:].any() and head_num == 2
        return q + k + v, q.new_zeros(1), q.new_ones(1)

    def bwd(q, k, v, dy, **kw):
        assert saved and kw["atten_mask"] is mask and dy.is_contiguous()
        return dy, dy, dy

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_fusion_attention=fwd, npu_fusion_attention_grad=bwd),
    )
    y = fusion.fusion_attention(q, k, v, mask, cpu_offload=saved)
    ref = (q + k)[..., :8] + v
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(ref)
    torch.testing.assert_close(
        torch.autograd.grad(y, (q, k, v), dy), torch.autograd.grad(ref, (q, k, v), dy)
    )


def test_selected_attention_keeps_finite_empty_rows(monkeypatch):
    x = torch.randn(4, 1, 8)
    ids = torch.tensor([[-1, 2], [1, 1], [0, -1], [2, 3]])

    def fwd(q, k, v, h, layout, *, atten_mask, **opts):
        assert layout == "BNSD"
        assert (~atten_mask).int().tolist() == [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 1, 1],
        ]
        return (q,)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=fwd))
    y = qsa.selected_attention(x, x, x, ids, scale=1)
    assert not y[0].any()
    torch.testing.assert_close(y[1:], x[1:])


@pytest.mark.parametrize("partial", [True, False])
def test_graph_attention_residual_shapes(partial):
    pytest.importorskip("triton")
    from attn_gym_ascend.ops import attention_residual as res

    res.register_graph_ops()
    res.register_graph_ops()
    blocks = torch.randn(4, 3, 128, requires_grad=True)
    weight = torch.ones(128, requires_grad=True)
    project = torch.randn(128, requires_grad=True)
    tensors = [blocks, weight, project]
    if partial:
        tensors.append(torch.randn(4, 128, requires_grad=True))

    def run(*inputs):
        x, w, p, *prefix = inputs
        y = res.GraphAttentionResidual.apply(prefix[0] if partial else None, x, w, p, 1e-6, 32)
        return y, *torch.autograd.grad(y.sum(), inputs)

    graph = make_fx(run, tracing_mode="fake")(*tensors)
    assert "attn_gym_ascend.attn_res_fwd" in graph.code
    assert "attn_gym_ascend.attn_res_bwd" in graph.code
