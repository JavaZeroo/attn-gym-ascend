# SPDX-License-Identifier: BSD-3-Clause
"""State routing, mutation schemas, replay and explicit unsupported options on CPU."""

import sys
from types import SimpleNamespace

import pytest
import torch
from attn_gym import backends

from attn_gym_ascend import decode


@pytest.fixture
def kernels(monkeypatch, fake_slots):
    def step(v, state, slots):
        assert torch.equal(slots, torch.arange(1, len(v) + 1))
        state[1:].add_(1.0)
        return v + state[1:, :, :, 0].to(v)

    def gdn(q, k, v, state, **options):
        assert not options["use_gate_in_kernel"] and options["A_log"] is None
        assert options["dt_bias"] is None and options["g"].dtype == torch.float32
        assert torch.equal(options["actual_seq_lengths"], torch.tensor([0] + [1] * len(v)))
        return step(v, state, options["ssm_state_indices"])

    def kda(q, k, v, gate, beta, state, **options):
        if options["use_gate_in_kernel"]:
            assert options["safe_gate"] and -5 <= options["lower_bound"] < 0
        else:
            assert options["A_log"] is None and gate.dtype == torch.float32
            assert not options["safe_gate"] and options["lower_bound"] is None
        assert options["state_v_first"] and options["layout"] == "TND"
        return step(v, state, options["ssm_state_indices"]), state

    def conv(x, state, weight, **options):
        assert weight.shape == (4, x.size(1))
        result = state[1:, -1, :] + x
        state[1:, -1, :].copy_(x)
        return result

    fake = SimpleNamespace(
        causal_conv1d_update=conv, npu_recurrent_kda=kda, npu_recurrent_gated_delta_rule=gdn
    )
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=fake))


def inputs(kda=False, batch=4):
    hidden = torch.zeros(batch, 384, dtype=torch.bfloat16)
    gate = torch.zeros((1, batch, 1, 128) if kda else (1, batch, 1))
    beta = torch.zeros(1, batch, 1)
    state = torch.full((batch + 3, 1, 128, 128), 4.0)
    ids = torch.arange(1, batch + 1, dtype=torch.int32)
    initial = torch.ones(batch, dtype=torch.bool)
    bias = torch.zeros((1, 128) if kda else (1,))
    return hidden, gate, beta, torch.zeros(1), bias, state, ids, initial


@pytest.mark.parametrize("kind", ["gdn", "kda"])
def test_dead_and_fresh_slots_and_caller_buffer(kernels, kind):
    args = inputs(kind == "kda")
    state, ids, initial = args[-3:]
    initial[1] = False
    ids[2:] = torch.tensor([0, -2])
    state[2].fill_(float("nan"))
    out = torch.full((1, 4, 1, 128), -1, dtype=torch.bfloat16)
    previous = state._version
    if kind == "kda":
        result = decode.recurrent_kda_decode(*args, out, -5.0, True, 0.2, False)
    else:
        result = decode.recurrent_gdn_decode(*args, None, out, 0.2, False)
    assert result is out and state._version > previous
    torch.testing.assert_close(result[0, :, 0, 0], torch.tensor([5, 1, 0, 0], dtype=out.dtype))
    torch.testing.assert_close(
        state[:, 0, 0, 0], torch.tensor([4.0, 5.0, 1.0, 4.0, 4.0, 4.0, 4.0])
    )


def test_implicit_conv_uses_slot_zero_and_clears_recycled_slot(kernels):
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    w = torch.ones(128, 4, dtype=x.dtype)
    pool = torch.full((2, 3, 128), 2.0, dtype=x.dtype)
    pool[1].fill_(float("nan"))
    out = decode.causal_conv1d_decode(
        x,
        w,
        pool,
        state_indices=None,
        has_initial_state=torch.tensor([True, False]),
        activation="silu",
        kernel_options=None,
    )
    torch.testing.assert_close(out[:, 0], torch.tensor([3, 1], dtype=x.dtype))
    assert (pool[:, -1] == 1).all() and (pool[1, :2] == 0).all()


def test_invalid_requests_fail_before_mutation(kernels):
    args = inputs()
    out = torch.empty(1, 4, 1, 128, dtype=torch.bfloat16)
    before = args[5].clone()
    with pytest.raises(NotImplementedError, match="speculative"):
        decode.recurrent_gdn_decode(*args, (), out, 0.1, False)
    with pytest.raises(NotImplementedError, match="invariant"):
        decode.recurrent_gdn_decode(*args, None, out, 0.1, True)
    with pytest.raises(ValueError, match="alias"):
        decode.recurrent_gdn_decode(
            *args, None, args[0].reshape(-1)[:512].view_as(out), 0.1, False
        )
    with pytest.raises(ValueError, match="inference"):
        decode.recurrent_gdn_decode(args[0].requires_grad_(), *args[1:], None, out, 0.1, False)
    assert torch.equal(before, args[5])


@pytest.mark.parametrize("op", ["gdn", "kda", "conv"])
def test_mutating_operator_schema(kernels, op):
    if op == "conv":
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        state = torch.randn(6, 3, 64, dtype=x.dtype)
        args = (
            x,
            torch.randn(4, 64, dtype=x.dtype).T,
            state,
            torch.arange(4, dtype=torch.int32),
            None,
            "silu",
        )
        target = torch.ops.attn_gym_ascend.conv_decode.default
    else:
        values = inputs(op == "kda")
        out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
        args = (*values, out, 0.1, -5.0 if op == "kda" else None)
        target = torch.ops.attn_gym_ascend.decode_step.default
    torch.library.opcheck(target, args)


@pytest.mark.parametrize("kind", ["kda", "gdn", "conv"])
def test_public_decode_fullgraph(kernels, kind, monkeypatch):
    from attn_gym import linear

    name = "causal_conv1d_decode" if kind == "conv" else f"recurrent_{kind}_decode"
    if name not in getattr(backends, "SUPPORTED_OPS", ()):
        assert backends.get_device_backend(name, "npu") is None
        pytest.skip("optional Attention Gym one-token decode patch is absent")
    monkeypatch.setattr(backends, "_HANDLERS", backends._HANDLERS.copy())
    impl = backends.get_device_backend(name, "npu")
    assert impl is getattr(decode, name)
    backends.register_device_backend(name, "cpu", impl)
    op = getattr(linear, name)
    compiled = torch.compile(op, fullgraph=True, dynamic=True, backend="eager")
    for n in (4, 7):
        x, g, b, a, bias, cache, ids, initial = inputs(kind == "kda", n)
        if kind == "conv":
            base = (x, torch.ones(384, 4, dtype=x.dtype))
            pool = torch.randn(n + 1, 4, 384, dtype=x.dtype)[:, :3]
            options = {"state_indices": ids, "has_initial_state": initial}
            extra = ()
        else:
            base = (x, g, b, a, bias)
            pool = cache
            extra = (ids,)
            options = {"has_initial_state": initial}
        expected = pool.clone()
        ref = op(*base, expected, *extra, **options)
        result = compiled(*base, pool, *extra, **options)
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(pool, expected)


@pytest.mark.parametrize("kind", ["grouped", "bounded", "softplus"])
def test_decode_oracle_against_gyms_fp64_recurrence(monkeypatch, kind):
    from math import e, log2
    from pathlib import Path

    from attn_gym.linear.kda.naive import naive_recurrent_kda

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_decode import compare, reference

    torch.manual_seed(42)
    b, h, d = 5, 4, 16
    hk = 2 if kind == "grouped" else h
    q, k, v = (torch.randn(b, 1, count, d).bfloat16().double() for count in (hk, hk, h))
    packed = torch.cat([x.flatten(1) for x in (q, k, v)], 1).bfloat16()
    a = torch.randn(h)
    beta = torch.randn(1, b, h).bfloat16()
    bias = torch.randn(h) if kind == "grouped" else torch.randn(h, d)
    g = torch.randn(1, b, *bias.shape).bfloat16()
    cache = torch.randn(b, h, d, d)
    bound = -4.5 if kind == "bounded" else None
    output, state = reference(packed, g, beta, a, bias, cache, 0.13, bound, torch.float64)
    gate = (g.double() + bias).transpose(0, 1)
    if kind == "grouped":
        gate = gate[..., None].expand_as(v)
    rate = a.double().exp()[:, None]
    decay = (
        bound * torch.sigmoid(rate * gate)
        if bound is not None
        else -rate * torch.nn.functional.softplus(gate)
    )

    def prepare(x):
        return (x / (x.square().sum(-1, True) + 1e-6).sqrt()).repeat_interleave(h // hk, 2)

    out, new = naive_recurrent_kda(
        prepare(q),
        prepare(k),
        v,
        decay * log2(e),
        beta.double().sigmoid().transpose(0, 1),
        scale=0.13,
        initial_state=cache.double(),
        output_final_state=True,
    )
    torch.testing.assert_close(out[:, 0], output, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(new, state, atol=1e-12, rtol=1e-12)
    assert compare(output.bfloat16(), output, output.float())["passed"]
    assert not compare(-output.bfloat16(), output, output.float())["passed"]


@pytest.mark.parametrize("inference", [False, True])
def test_invalid_alias_preserves_prior_training_graph(kernels, inference):
    state = torch.ones(2, 3, 32, dtype=torch.bfloat16)
    parameter = torch.ones_like(state, requires_grad=True)
    loss = (state * parameter).sum()
    weight = torch.ones(32, 4, dtype=state.dtype)
    before = state._version
    opts = {
        "state_indices": None,
        "has_initial_state": None,
        "activation": None,
        "kernel_options": None,
    }
    with torch.inference_mode(inference), torch.no_grad():
        with pytest.raises(ValueError, match="alias"):
            decode.causal_conv1d_decode(state[:, 0], weight, state, **opts)
        assert state._version == before
        torch.autograd.grad(loss, parameter, retain_graph=True)
        decode.causal_conv1d_decode(torch.zeros_like(state[:, 0]), weight, state, **opts)
    assert state._version > before
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        loss.backward()


def test_invalid_alias_leaves_delta_versions_unchanged(kernels):
    args = inputs()
    out = args[0].view(-1)[:512].view(1, 4, 1, 128)
    before = args[5]._version, out._version
    with pytest.raises(ValueError, match="alias"):
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    assert before == (args[5]._version, out._version)


@pytest.mark.parametrize(
    "kind, bound", [("gdn", None), ("kda", None), ("kda", -6.0), ("kda", 0.0)]
)
def test_prepared_gate_is_stable_outside_vendor_domain(kernels, monkeypatch, kind, bound):
    args = inputs(kind == "kda")
    _, gate, _, a, _, _, _, _ = args
    a.fill_(20.0)
    gate.fill_(-20.0)
    out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    ascendc = sys.modules["fla_npu.ops"].ascendc
    name = "npu_recurrent_kda" if kind == "kda" else "npu_recurrent_gated_delta_rule"
    original = getattr(ascendc, name)

    def checked(*operands, **options):
        actual = operands[3] if kind == "kda" else options["g"]
        torch.testing.assert_close(actual, torch.full_like(actual, -1.0 if bound is None else 0.0))
        return original(*operands, **options)

    monkeypatch.setattr(ascendc, name, checked)
    if kind == "gdn":
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    else:
        decode.recurrent_kda_decode(*args, out, bound or 0.0, bound is not None, 0.1, False)


def test_vendor_shape_limits_before_dispatch(kernels):
    with pytest.raises(ValueError, match="multiple of 16"):
        decode.causal_conv1d_decode(
            torch.ones(2, 31, dtype=torch.bfloat16),
            torch.zeros(31, 4),
            torch.zeros(2, 3, 31),
            state_indices=None,
            has_initial_state=None,
            activation=None,
            kernel_options=None,
        )
    with torch.device("meta"):
        for heads, hk, name in [(17, 1, "16 value"), (257, 257, "256 heads")]:
            with pytest.raises(ValueError, match=name):
                decode._decode(
                    torch.empty(1, (heads + 2 * hk) * 128, dtype=torch.bfloat16),
                    torch.empty((1, 1, heads) if hk == 1 else (1, 1, heads, 128)),
                    torch.empty(1, 1, heads),
                    None,
                    None,
                    torch.empty(4, heads, 128, 128),
                    None,
                    None,
                    None,
                    0.1,
                    None,
                    False,
                )


@pytest.mark.parametrize("seed", [42, 2026, 1234])
def test_independent_bf16_trajectories(monkeypatch, seed):
    from pathlib import Path

    from attn_gym import linear

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_decode import check_case, reference

    def simulate(qkv, gate, beta, a, bias, state, slots, *, has_initial_state, scale, out):
        live = slots > 0
        start = state[slots.clamp_min(0).long()]
        if has_initial_state is not None:
            start[~has_initial_state] = 0
        y, s = reference(qkv, gate, beta, a, bias, start, scale, None, torch.float32)
        state[slots[live].long()] = s[live].to(state)
        out.zero_()
        out[0, live] = y[live].to(out)
        return out

    monkeypatch.setattr(linear, "recurrent_gdn_decode", simulate)
    records = check_case("gdn_bf16", seed, 128, device="cpu")
    assert all(r["passed"] for r in records)
    assert any(r["trajectory"]["state"]["fp32_rel_l2"] > 0 for r in records)


@pytest.mark.parametrize("name", ["conv_explicit", "conv_implicit"])
def test_convolution_decode_oracle_matches_gym(monkeypatch, name):
    from functools import partial
    from pathlib import Path

    from attn_gym import linear

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from check_decode import check_case

    monkeypatch.setattr(
        linear, "causal_conv1d_decode", partial(linear.causal_conv1d_decode, impl="reference")
    )
    records = check_case(name, 42, 4, device="cpu")
    assert all(r["passed"] for r in records)


@pytest.mark.parametrize("bound", [0.0, -1e-48, -3.5, -6.0])
def test_large_log_gain_and_zero_argument(kernels, monkeypatch, bound):
    args = inputs(True)
    args[3].fill_(90.0)
    out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    ascendc = sys.modules["fla_npu.ops"].ascendc
    original = ascendc.npu_recurrent_kda

    def checked(*operands, **options):
        actual = operands[3]
        if -1e-38 < bound <= 0:
            assert not options["use_gate_in_kernel"] and not torch.count_nonzero(actual)
        if options["use_gate_in_kernel"]:
            coeff = options["A_log"].exp()[:, None]
            actual = bound * torch.sigmoid(actual * coeff)
        torch.testing.assert_close(actual, torch.full_like(actual, bound / 2))
        return original(*operands, **options)

    monkeypatch.setattr(ascendc, "npu_recurrent_kda", checked)
    decode.recurrent_kda_decode(*args, out, bound, True, 0.1, False)


@pytest.mark.parametrize("field", ["pool", "out"])
def test_inference_buffers_are_rejected_before_any_write(kernels, field):
    args = list(inputs())
    out = torch.full((1, 4, 1, 128), 9.0, dtype=torch.bfloat16)
    with torch.inference_mode():
        if field == "pool":
            args[5] = args[5].clone()
        else:
            out = out.clone()
    ordinary = out if field == "pool" else args[5]
    before = ordinary._version
    with torch.no_grad(), pytest.raises(RuntimeError, match="inference_mode"):
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    assert ordinary._version == before
    assert torch.all(args[5] == 4) and torch.all(out == 9)
    with torch.inference_mode():
        assert decode.recurrent_gdn_decode(*args, None, out, 0.1, False) is out


def test_dlpack_rewrap_preserves_alias_checks(kernels):
    args = inputs()
    out = torch.from_dlpack(args[0].view(-1)[128:640]).view(1, 4, 1, 128)
    state = torch.ones(3, 3, 32, dtype=torch.bfloat16)
    x = torch.from_dlpack(state[1, :1])
    w = torch.randn(32, 4, dtype=state.dtype)
    before = (args[5]._version, state._version, out._version)
    with pytest.raises(ValueError, match="alias"):
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    with pytest.raises(ValueError, match="alias"):
        decode.causal_conv1d_decode(
            x,
            w,
            state,
            state_indices=torch.ones(1, dtype=torch.int32),
            has_initial_state=None,
            activation=None,
            kernel_options=None,
        )
    assert before == (args[5]._version, state._version, out._version)
    assert torch.all(args[5] == 4) and torch.all(state == 1) and not torch.count_nonzero(out)


@pytest.mark.parametrize("dlpack", [True, False])
def test_compiled_output_alias_does_not_commit_state(kernels, route_npu, dlpack):
    from attn_gym import linear

    route_npu("recurrent_gdn_decode", decode.recurrent_gdn_decode)
    op = torch.compile(
        linear.recurrent_gdn_decode, fullgraph=True, dynamic=True, backend="aot_eager"
    )
    args = inputs()
    out = args[0].view(-1)[:512].view(1, 4, 1, 128)
    if dlpack:
        out = torch.from_dlpack(out)
    with pytest.raises(ValueError, match="alias"):
        op(*args[:-1], out=out)
    assert torch.all(args[5] == 4) and not torch.count_nonzero(out)
    good = out.clone()
    assert op(*args[:-1], out=good) is good and torch.all(good == 5)


@pytest.mark.parametrize("kind", ["gdn", "softplus", "bounded"])
def test_small_gate_factor_and_large_opposite_term(kernels, monkeypatch, kind):
    args = inputs(kind != "gdn")
    _, gate, _, a, _, _, _, _ = args
    bounded = kind == "bounded"
    gate.fill_(-90.0 if bounded else 1e38)
    a.fill_(0.0 if bounded else -90.0)
    out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    ops = sys.modules["fla_npu.ops"].ascendc
    name = "npu_recurrent_gated_delta_rule" if kind == "gdn" else "npu_recurrent_kda"
    original = getattr(ops, name)

    def checked(*operands, **options):
        observed = options["g"] if kind == "gdn" else operands[3]
        torch.testing.assert_close(
            observed, torch.full_like(observed, -0.081940126), rtol=2e-6, atol=1e-8
        )
        return original(*operands, **options)

    monkeypatch.setattr(ops, name, checked)
    if kind == "gdn":
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    else:
        decode.recurrent_kda_decode(*args, out, -1e38, bounded, 0.1, False)


@pytest.mark.parametrize("field", ["slots", "initial", "overlap"])
def test_raw_op_checks_routes_before_slot_copy(kernels, field):
    args = list(inputs())
    state = args[5]
    if field == "slots":
        args[6] = torch.ones(1, dtype=torch.int32).expand(4)
    elif field == "initial":
        args[7] = args[7][:-1]
    else:
        args[5] = state[:1].expand_as(state)
    out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    before = state._version
    with pytest.raises(ValueError, match="slots|initial"):
        decode._step(*args, out, 0.1, None)
    assert before == state._version and not torch.count_nonzero(out)


@pytest.mark.parametrize("dlpack", [False, True])
def test_compiled_conv_decode_alias(kernels, route_npu, dlpack):
    from attn_gym import linear

    route_npu("causal_conv1d_decode", decode.causal_conv1d_decode)
    op = torch.compile(
        linear.causal_conv1d_decode, fullgraph=True, dynamic=True, backend="aot_eager"
    )
    pool = torch.ones(3, 3, 16, dtype=torch.bfloat16)
    x = pool[1, :1]
    if dlpack:
        x = torch.from_dlpack(x)
    w = torch.ones(16, 4, dtype=x.dtype)
    ids = torch.ones(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="alias"):
        op(x, w, pool, state_indices=ids)
    assert torch.all(pool == 1) and torch.all(x == 1)
    assert torch.all(op(x.clone(), w, pool, state_indices=ids) == 2)


def test_single_implicit_slot_allows_zero_outer_stride(kernels, route_npu):
    from attn_gym import linear

    route_npu("causal_conv1d_decode", decode.causal_conv1d_decode)
    pool = torch.ones(3, 16, dtype=torch.bfloat16).as_strided((1, 3, 16), (0, 16, 1))
    x = torch.full((1, 16), 2, dtype=pool.dtype)
    w = torch.ones(16, 4, dtype=x.dtype)
    y = linear.causal_conv1d_decode(x, w, pool)
    assert torch.all(y == 3) and torch.equal(pool[0, -1], x[0])


@pytest.mark.parametrize("kind", ["gdn", "softplus", "bounded"])
def test_large_raw_plus_bias_then_tiny_gain(kernels, monkeypatch, kind):
    args = inputs(kind != "gdn")
    _, gate, _, a, bias, _, _, _ = args
    gate.fill_(2e38)
    bias.fill_(2e38)
    a.fill_(-90.0)
    expected = (gate[0].double() + bias.double()) * a.double().exp()
    out = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    ops = sys.modules["fla_npu.ops"].ascendc
    name = "npu_recurrent_gated_delta_rule" if kind == "gdn" else "npu_recurrent_kda"
    original = getattr(ops, name)

    def checked(*operands, **options):
        if kind == "bounded":
            actual = operands[3] * options["A_log"].exp()[:, None]
        elif kind == "gdn":
            actual = -options["g"]
        else:
            actual = -operands[3]
        torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-8)
        return original(*operands, **options)

    monkeypatch.setattr(ops, name, checked)
    if kind == "gdn":
        decode.recurrent_gdn_decode(*args, None, out, 0.1, False)
    else:
        decode.recurrent_kda_decode(*args, out, -3.5, kind == "bounded", 0.1, False)
