# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the public training route, data layout and custom op schemas without CANN."""

import sys
from types import SimpleNamespace

import pytest
import torch
from attn_gym.sparse import AuxRequest, gather_attn

from attn_gym_ascend import swa
from attn_gym_ascend.ops.gather import _backward, _forward

BF = torch.bfloat16


@pytest.fixture
def calls(monkeypatch, route_npu):
    route_npu("gather_attn", swa.gather_attn)
    monkeypatch.setattr(swa, "require_a5", lambda device: None)
    seen = []

    def fwd(q, qr, k, v, ids, first, end, left, sink, scale):
        seen.append((q, qr, k, v, ids, first, end, left, sink, scale))
        assert all(x.is_contiguous() for x in seen[-1][:-1] if x is not None)
        return q.clone(), q.new_zeros(q.shape[:2], dtype=torch.float32)

    def bwd(q, qr, k, v, ids, first, end, left, sink, scale, lse, dy):
        return tuple(
            None if z is None else torch.full_like(z, i)
            for i, z in enumerate((q, qr, k, v, sink), 1)
        )

    monkeypatch.setitem(
        sys.modules,
        "attn_gym_ascend.ops._paged_attention",
        SimpleNamespace(gather_forward=fwd, gather_backward=bwd),
    )
    return seen


def leaf(*shape):
    return torch.randn(shape, dtype=BF, requires_grad=True)


@pytest.mark.parametrize("pair", [False, True])
def test_packed_window_and_gradients(calls, pair):
    h = 1 if pair else 2
    q, local, sparse = leaf(1, 6, 7, 128), leaf(1, h, 7, 128), leaf(1, h, 8, 128)
    r = leaf(1, 6, 7, 64) if pair else None
    lv, sv = leaf(1, h, 7, 64 if pair else 128), leaf(1, h, 8, 64 if pair else 128)
    ids = torch.tensor([[[1, -1, 1]]] * 7).transpose(0, 1)
    sink = leaf(6)
    out, aux = gather_attn(
        (q, r) if pair else q,
        (local, lv) if pair else local,
        (sparse, sv) if pair else sparse,
        ids,
        sink,
        sliding_window_size=2,
        scale=0.3,
        return_aux=AuxRequest(lse=True),
        local_v=None if pair else lv,
        sparse_v=None if pair else sv,
        cu_seqlens=torch.tensor([0, 3, 3, 6], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 4, 5, 7], dtype=torch.int32),
    )
    assert torch.equal(out, q) and not aux.lse.requires_grad and aux.lse.shape == q.shape[:-1]
    _, _, k, v, sel, first, end, left, _, scale = calls[0]
    assert k.shape == (15, h, 128) and v.shape == (15, h, 64 if pair else 128)
    assert torch.equal(sel, ids[0]) and scale == 0.3
    assert first.tolist() == [7] * 3 + [12] * 3 + [14]
    assert end.tolist() == [11] * 3 + [14] * 4
    assert left.tolist() == [0, 0, 1, 3, 3, 4, 7]
    out.sum().backward()
    for i, group in enumerate(((q,), (r,), (local, sparse), (lv, sv), (sink,)), 1):
        for x in group:
            if x is not None:
                assert torch.equal(x.grad, torch.full_like(x, i))


@pytest.mark.parametrize("has_sink", [True, False])
def test_empty_pool(calls, has_sink):
    q = leaf(2, 3, 4, 64)
    k = leaf(2, 1, 0, 64)
    sink = leaf(3) if has_sink else None
    y, aux = gather_attn(
        q,
        None,
        k,
        torch.zeros(2, 4, 5, dtype=torch.int32),
        sink,
        sliding_window_size=0,
        return_aux=AuxRequest(lse=True),
    )
    assert not calls and torch.count_nonzero(y) == 0
    if has_sink:
        assert torch.equal(aux.lse, sink.float()[None, :, None].expand_as(aux.lse))
    else:
        assert aux.lse.isneginf().all()
    y.sum().backward()
    for x in (q, k, sink):
        if x is not None:
            assert torch.count_nonzero(x.grad) == 0


def test_batch_offsets_no_local_only_repeated_selections(calls):
    q, k = leaf(2, 3, 4, 64), leaf(2, 1, 5, 64)
    ids = torch.full((2, 4, 2), 2, dtype=torch.int64)
    y, aux = gather_attn(q, None, k, ids, sliding_window_size=0, return_aux=AuxRequest())
    assert torch.equal(y, q) and aux.lse is None
    assert calls[0][5].tolist() == [0] * 4 + [5] * 4
    assert calls[0][6].tolist() == [5] * 4 + [10] * 4
    assert calls[0][7].tolist() == list(range(1, 9))
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="atomic"):
            y.sum().backward()
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)


def test_unsupported_metadata(calls):
    q, k = leaf(1, 4, 4, 128), leaf(1, 2, 5, 128)
    ids = torch.zeros(1, 4, 2, dtype=torch.int32)
    with pytest.raises(ValueError, match="dimensions"):
        gather_attn(q, None, k, ids, sparse_v=leaf(1, 2, 5, 64), sliding_window_size=0)
    with pytest.raises(ValueError, match="MLA"):
        gather_attn((q, q), None, (k, k), ids, scale=1.0, sliding_window_size=0)
    with pytest.raises(ValueError, match="D=64"):
        gather_attn(q[..., :32], None, k[..., :32], ids, sliding_window_size=0)
    assert not calls


@pytest.mark.parametrize("permuted", [False, True])
def test_schema_and_compiled_grad(calls, permuted):
    def layout(x):
        return x.transpose(0, 1).contiguous().transpose(0, 1) if permuted else x

    q, k, v = layout(leaf(4, 4, 64)), layout(leaf(7, 2, 64)), layout(leaf(7, 2, 64))
    ids = layout(torch.ones(4, 2, dtype=torch.int32))
    first = torch.zeros(4, dtype=torch.int64)
    end = first + 7
    left = torch.arange(1, 5)
    args = (q, None, k, v, ids, first, end, left, leaf(4), 0.1)
    torch.library.opcheck(_forward, args)
    detached = tuple(x.detach() if isinstance(x, torch.Tensor) else x for x in args)
    torch.library.opcheck(
        _backward, (*detached, layout(torch.zeros(4, 4)), layout(torch.zeros_like(q)))
    )
    run = torch.compile(
        lambda *xs: _forward(*xs)[0], backend="aot_eager", fullgraph=True, dynamic=True
    )
    output = run(*args)
    torch.testing.assert_close(output, q)
    gradients = torch.autograd.grad(output.sum(), (q, k, v))
    for actual, i in zip(gradients, (1, 3, 4), strict=True):
        torch.testing.assert_close(actual, torch.full_like(actual, i))
