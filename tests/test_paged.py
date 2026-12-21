# SPDX-License-Identifier: BSD-3-Clause
"""CPU dispatch and state routing contracts for paged prefill."""

import sys
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend import paged


@pytest.fixture
def native(monkeypatch, fake_slots):
    def chunk(q, k, v, gate, beta, **opts):
        assert q.shape == k.shape == v.shape
        assert opts["output_final_state"] and opts["state_v_first"]
        assert gate.dtype == beta.dtype == torch.float32
        starts = opts["cu_seqlens"]
        assert all(a < z for a, z in pairwise(starts))
        assert opts["initial_state"].dtype == torch.float32
        if q.ndim == 4:
            assert opts["layout"] == "BSND" and opts["chunk_indices"]
        else:
            assert opts["layout"] == "TND" and not opts["use_gate_in_kernel"]
        return v + 1, opts["initial_state"] + 1

    def conv(x, w, bias, **opts):
        assert w.shape == (4, x.size(-1)) and bias is None
        starts, cache = opts["query_start_loc_cpu"], opts["conv_states"]
        for (a, z), i in zip(pairwise(starts), opts["cache_indices_cpu"], strict=True):
            assert a < z
            cache[i].add_(1)
        return x + 1

    ops = SimpleNamespace(
        npu_chunk_gated_delta_rule_fwd=chunk,
        npu_chunk_kda_fwd=chunk,
        npu_causal_conv1d_fn=conv,
    )
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=ops))
    return ops


def inputs(family, *, packed=True):
    b, t, h = (1, 9, 2) if packed else (6, 2, 2)
    slots = torch.tensor([5, 0, 2, -1, 1, 4], dtype=torch.int32)
    cu = torch.tensor([0, 2, 3, 3, 5, 5, 8], dtype=torch.int32) if packed else None
    initial = torch.tensor([True, True, True, False, False, False])
    if family == "conv":
        x = torch.ones(b, t, 48, dtype=torch.bfloat16)[..., :32]
        w = torch.ones(4, 32, dtype=x.dtype).T
        state = torch.full((7, 4, 32), 3.0, dtype=x.dtype)[:, :3]
        args = (x, w)
    else:
        v = torch.ones(b, t, h, 128, dtype=torch.bfloat16)
        q = v.clone() if family == "kda" else v[:, :, :1]
        beta = torch.ones(b, t, h)
        gate = -beta if family == "gdn" else -v.float()
        state = torch.full((7, h + 1, 128, 128), 3.0)[:, :h]
        args = (q, q.clone(), v, gate, beta)
    state[1].fill_(torch.nan)
    state[4].fill_(torch.nan)
    return (*args, state, slots), {"has_initial_state": initial, "cu_seqlens": cu}


def call(family, args, **kwargs):
    options = {"kernel_options": None, **kwargs}
    if family == "conv":
        return paged.paged_causal_conv1d(*args, activation="silu", **options)
    params = {"scale": 0.125, "replay_state": None, "state_checkpoints": None, "out": None}
    return paged._paged_chunk(*args, **{**params, **options})


@pytest.mark.parametrize("family", ["gdn", "kda", "conv"])
@pytest.mark.parametrize("packed", [True, False])
def test_paged_slots(native, family, packed):
    args, opts = inputs(family, packed=packed)
    state = args[-2]
    version = state._version
    if family != "conv":
        b, t, h, d = args[2].shape
        buf = torch.full((b, t, h + 1, d), -7.0, dtype=torch.bfloat16)
        opts["out"] = buf[:, :, :h]
    out = call(family, args, **opts)
    assert state._version > version
    if family != "conv":
        assert out is opts["out"]
        assert torch.all(buf[:, :, -1] == -7)
        if packed:
            assert torch.all(out[:, -1] == -7)
    else:
        assert out.is_contiguous()
        if packed:
            assert torch.all(out[:, -1] == 0)
    flat = out.flatten(0, 1)
    if packed:
        assert torch.all(flat[:2] == 2) and torch.all(flat[2:5] == 0) and torch.all(flat[5:8] == 2)
    else:
        assert torch.all(out[[0, 2, 4, 5]] == 2) and torch.all(out[[1, 3]] == 0)
    expected = [3, 0 if packed else 1, 3 if packed else 4, 3, 1, 4, 3]
    for slot, value in enumerate(expected):
        assert torch.all(state[slot] == value)


@pytest.mark.parametrize("family", ["gdn", "kda", "conv"])
def test_all_empty_only_resets_fresh_slots(native, family):
    args, opts = inputs(family)
    opts["cu_seqlens"].zero_()
    call(family, args, **opts)
    assert torch.all(args[-2][[1, 4]] == 0) and torch.all(args[-2][[0, 2, 3, 5, 6]] == 3)


@pytest.mark.parametrize("family", ["gdn", "kda", "conv"])
def test_invalid_requests_do_not_write(native, family):
    args, opts = inputs(family)
    state = args[-2]
    version, before = state._version, state.clone()
    for option in ({"backend": "warpdrive"}, {"batch_invariant": True}, {"unknown": 1}):
        with pytest.raises(ValueError, match="kernel_options"):
            call(family, args, **opts, kernel_options=option)
    if family != "conv":
        for opt in ("state_checkpoints", "replay_state"):
            with pytest.raises(NotImplementedError, match="checkpoints or replay"):
                call(family, args, **opts, **{opt: ()})
        with pytest.raises(ValueError, match="alias"):
            call(family, args, out=args[2], **opts)
    for end in (4, 100):
        opts["cu_seqlens"][-1] = end
        with pytest.raises(ValueError, match="offsets"):
            call(family, args, **opts)
    torch.testing.assert_close(state, before, equal_nan=True)
    assert state._version == version


@pytest.mark.parametrize("family", ["gdn", "kda", "conv"])
def test_operator_contract(native, family):
    args, opts = inputs(family)
    args[-2].zero_()
    slots = (opts["has_initial_state"], opts["cu_seqlens"])
    if family == "conv":
        torch.library.opcheck(paged._conv, (*args, *slots, "silu"))
    else:
        torch.library.opcheck(paged._chunk, (*args, *slots, torch.zeros_like(args[2]), 0.125))


@pytest.mark.parametrize("family", ["gdn", "kda", "conv"])
def test_public_paged_dispatch(route_npu, native, family):
    from attn_gym import linear

    name = "paged_causal_conv1d" if family == "conv" else f"paged_chunk_{family}"
    route_npu(name, getattr(paged, name))
    operation = getattr(linear, name)
    compiled = torch.compile(operation, fullgraph=True, dynamic=True, backend="eager")
    for packed in (False, True):
        args, opts = inputs(family, packed=packed)
        if family != "conv":
            opts["out"] = torch.empty_like(args[2])
        result = compiled(*args, **opts, kernel_options={"backend": "fused"})
        if family != "conv":
            assert result is opts["out"]
        assert torch.all(result[0, 0] == 2)
        assert torch.all(args[-2][4] == 1)


@pytest.mark.parametrize("name", ["conv", "conv_dense"])
def test_prefill_and_decode_conv_oracle(monkeypatch, name):
    from functools import partial
    from pathlib import Path

    from attn_gym import linear

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_prefill import check

    for op in ("paged_causal_conv1d", "causal_conv1d_decode"):
        monkeypatch.setattr(linear, op, partial(getattr(linear, op), impl="reference"))
    assert all(item["passed"] for item in check(name, 42, device="cpu").values())


@pytest.mark.parametrize("grouped", [True, False])
def test_prefill_oracle_matches_gym(monkeypatch, grouped):
    from math import e, log2
    from pathlib import Path

    from attn_gym.linear.kda.naive import naive_recurrent_kda

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_prefill import measure, sequence

    torch.manual_seed(2026)
    t, h, d = 65, 2, 16
    hk = 1 if grouped else h
    q, k = (
        torch.nn.functional.normalize(torch.randn(t, hk, d), dim=-1).bfloat16() for _ in range(2)
    )
    v, beta = torch.randn(t, h, d).bfloat16(), torch.rand(t, h)
    gate = -torch.rand(t, h) if grouped else -torch.rand(t, h, d)
    state = torch.randn(h, d, d)
    y, final = sequence((q, k, v, gate, beta), state, torch.float64, 0.17)
    expanded = gate[..., None].expand_as(v) if grouped else gate
    a, b = naive_recurrent_kda(
        q.double().repeat_interleave(h // hk, 1)[None],
        k.double().repeat_interleave(h // hk, 1)[None],
        v.double()[None],
        expanded.double()[None] * log2(e),
        beta.double()[None],
        scale=0.17,
        initial_state=state[None].double(),
        output_final_state=True,
    )
    torch.testing.assert_close(a[0], y, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(b[0], final, atol=1e-12, rtol=1e-12)
    assert measure(y.bfloat16(), y, y.float())["passed"]
    assert not measure(y.neg().bfloat16(), y, y.float())["passed"]


@pytest.mark.parametrize("family", ["kda", "gdn", "conv"])
def test_inference_pool_is_checked_before_prefill(native, family):
    args, opts = inputs(family)
    with torch.inference_mode():
        pool = args[-2].clone()
    modified = (*args[:-2], pool, args[-1])
    with torch.no_grad(), pytest.raises(RuntimeError, match="inference_mode"):
        call(family, modified, **opts)
    torch.testing.assert_close(args[-2], pool, equal_nan=True)
    with torch.inference_mode():
        call(family, modified, **opts)
    assert torch.all(pool[4] == 1)


@pytest.mark.parametrize("dlpack", [True, False])
@pytest.mark.parametrize("family", ["gdn", "conv"])
def test_compiled_alias_rejected_before_functionalization(native, route_npu, family, dlpack):
    from attn_gym import linear

    name = "paged_causal_conv1d" if family == "conv" else "paged_chunk_gdn"
    route_npu(name, getattr(paged, name))
    op = torch.compile(getattr(linear, name), fullgraph=True, dynamic=True, backend="aot_eager")
    ids = torch.ones(1, dtype=torch.int32)
    if family == "conv":
        pool = torch.ones(3, 3, 16, dtype=torch.bfloat16)
        x = pool[1, :2, :].view(1, 2, 16)
        args = [x, torch.ones(16, 4, dtype=x.dtype)]
    else:
        pool = torch.ones(3, 1, 128, 128)
        x = pool[1, 0, 0, :2].view(1, 2, 1)
        q = torch.ones(1, 2, 1, 128, dtype=torch.bfloat16)
        args = [q, q.clone(), q.clone(), x, x.clone()]
    if dlpack:
        args[0 if family == "conv" else 3] = torch.from_dlpack(x)
    with pytest.raises(ValueError, match="alias"):
        op(*args, pool, ids)
    assert torch.all(pool == 1)
    normal = [t.clone() for t in args]
    result = op(*normal, pool, ids)
    assert torch.all(result == 2) and torch.all(pool[1] == 2)


@pytest.mark.parametrize("value", [-5.25, -100.0, 0.01, float("nan")])
def test_out_of_range_kda_leaves_state_and_output_untouched(native, value):
    args, opts = inputs("kda")
    state, gate = args[-2], args[3]
    out = torch.full_like(args[2], -5)
    before, version = state.clone(), (state._version, out._version)
    gate[0, 1, 1, 7] = value
    with pytest.raises(ValueError, match="log gates"):
        call("kda", args, out=out, **opts)
    torch.testing.assert_close(before, state, equal_nan=True)
    assert (state._version, out._version) == version and torch.all(out == -5)
    gate[0, 1, 1, 7] = -5
    gate[0, -1].fill_(value)  # not part of the active prefix
    assert call("kda", args, out=out, **opts) is out


def test_prefill_state_checks_each_request_and_head(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_prefill import measure

    exact = torch.zeros(2, 2, 128, 128, dtype=torch.float64)
    exact[0, 0].fill_(2.5)
    exact[1, 0].fill_(0.001)
    exact[0, 1].fill_(0.001)

    def score(value):
        return measure(value, exact, exact.float(), state=True)

    assert score(exact)["passed"]
    exact[0, 0, 0, 0] = 0
    good = exact.clone()
    good[0, 0, 0, 0] = 0.01
    report = score(good)
    assert report["passed"] and report["fixed_atol_violations"] == 1
    assert not report["violations"] and not report["upstream_failures"]
    for req, head in ((1, 0), (0, 1), (1, 1)):
        bad = exact.clone()
        bad[req, head, 0, 0] += 0.0001
        report = score(bad)
        assert not report["passed"] and report["upstream_failures"]
        assert report["rel_l2"] < 1e-5 and not report["fixed_atol_violations"]
    # A uniform one-percent error is within the BF16 budgets but must
    # still fail the independent 0.6% per-head relative guard.
    bad = exact.clone()
    bad[1, 0] *= 1.01
    report = score(bad)
    assert not report["passed"] and not report["upstream_failures"]
    assert report["peak_head_rel_l2"] > report["limit"] > report["rel_l2"]
    bad = exact.clone()
    bad[0, 0, 0, 0] = 0.03
    report = score(bad)
    assert not report["passed"] and report["violations"] == 1


@torch.no_grad()
def test_repeated_compiled_writes_check_original_and_current_pool(native, route_npu):
    from attn_gym import linear

    route_npu("paged_causal_conv1d", paged.paged_causal_conv1d)

    def twice(x, second, weight, pool, ids):
        first = linear.paged_causal_conv1d(x, weight, pool, ids)
        if second is None:
            second = pool[1, :2].view_as(x)
        return first, linear.paged_causal_conv1d(second, weight, pool, ids)

    compiled = torch.compile(twice, fullgraph=True, dynamic=True, backend="aot_eager")
    w = torch.ones(16, 4, dtype=torch.bfloat16)
    ids = torch.ones(1, dtype=torch.int32)
    for source in ("valid", "input", "dlpack", "inside", "valid"):
        p = torch.ones(3, 3, 16, dtype=w.dtype)
        view = p[1, :2].view(1, 2, 16)
        x = view.clone()
        if source == "valid":
            a, b = compiled(x, x + 1, w, p, ids)
            assert torch.all(a == 2) and torch.all(b == 3) and torch.all(p[1] == 3)
            continue
        second = {"input": view, "dlpack": torch.from_dlpack(view), "inside": None}[source]
        with pytest.raises(ValueError, match="alias"):
            compiled(x, second, w, p, ids)
        assert not torch.any(p[1] == 3)
