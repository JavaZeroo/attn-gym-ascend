"""Exercise the installed entry point through unmodified Attention Gym on CPU."""

from math import sqrt
from unittest.mock import patch

import pytest
import torch
from attn_gym.backends import (
    get_device_backend,
    register_device_backend,
    unregister_device_backend,
)
from attn_gym.linear.kda import chunk_kda

from attn_gym_ascend import kda


def test_discovery():
    assert get_device_backend("chunk_kda", "npu") is kda.chunk_kda


@pytest.fixture
def cpu_dispatch():
    # Exercise the same validated public call without a device runtime.
    previous = get_device_backend("chunk_kda", "cpu")
    register_device_backend("chunk_kda", "cpu", get_device_backend("chunk_kda", "npu"))
    try:
        with patch.object(kda, "require_a5"), patch.object(kda.AscendChunkKDA, "apply") as apply:
            yield apply
    finally:
        if previous is None:
            unregister_device_backend("chunk_kda", "cpu")
        else:
            register_device_backend("chunk_kda", "cpu", previous)


@pytest.fixture
def inputs():
    q = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    return q, q, q, q.float(), q[..., 0].float()


@pytest.mark.parametrize(
    "offsets,expected,options",
    [(None, [0, 8], None), ([0, 3, 3, 8], [0, 3, 8], {"backend": "fused"})],
)
def test_public_dispatch(cpu_dispatch, inputs, offsets, expected, options):
    cu = None if offsets is None else torch.tensor(offsets, dtype=torch.int32)
    out, state = chunk_kda(*inputs, cu_seqlens=cu, kernel_options=options)
    assert out is cpu_dispatch.return_value
    assert state is None
    cpu_dispatch.assert_called_once_with(*inputs, pytest.approx(1 / sqrt(128)), expected, 64)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"kernel_options": {"backend": "warpdrive"}}, "backend"),
        ({"kernel_options": {"autotune": True}}, "backend"),
        ({"fastmath": False}, "fastmath"),
        ({"output_final_state": True}, "recurrent state"),
        ({"cu_seqlens": torch.tensor([0, 5], dtype=torch.int32)}, "offsets"),
        ({"cu_seqlens": torch.tensor([0, 5, 3, 8], dtype=torch.int32)}, "offsets"),
    ],
)
def test_reject_unsupported(cpu_dispatch, inputs, kwargs, error):
    with pytest.raises(ValueError, match=error):
        chunk_kda(*inputs, **kwargs)
    cpu_dispatch.assert_not_called()


def test_reject_value_width(cpu_dispatch, inputs):
    q, k, v, gate, beta = inputs
    with pytest.raises(ValueError, match="128"):
        chunk_kda(q, k, v[..., :64], gate, beta)
    cpu_dispatch.assert_not_called()


def test_reference_bypasses_plugin(cpu_dispatch, inputs):
    out, state = chunk_kda(*inputs, impl="reference")
    assert out.shape == inputs[0].shape
    assert state is None
    cpu_dispatch.assert_not_called()


def test_chunk_only_registry_does_not_advertise_other_kernels(monkeypatch):
    from attn_gym import backends

    from attn_gym_ascend import backend

    monkeypatch.delattr(backends, "SUPPORTED_OPS", raising=False)
    with patch.object(backends, "register_device_backend") as register:
        backend.register()
    assert {args.args[:2] for args in register.call_args_list} == {
        ("chunk_kda", "npu"),
        ("chunk_gdn", "npu"),
    }


@pytest.mark.parametrize("value", [-5.25, -100.0, 0.01, float("inf"), -float("inf"), float("nan")])
def test_activated_log_gate_domain_before_dispatch(cpu_dispatch, inputs, value):
    gate = inputs[3]
    # The same tensor may be recycled between steps.
    gate.fill_(-5.0)
    chunk_kda(*inputs)
    assert cpu_dispatch.call_count == 1
    gate[0, -1, 1, 63] = value
    with pytest.raises(ValueError, match="log gates"):
        chunk_kda(*inputs)
    assert cpu_dispatch.call_count == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kda_extrema_preserve_tiny_positive_and_nan_checks(dtype):
    from attn_gym_ascend._common import check_kda_gate

    gate = torch.linspace(-5.0, 0, 128, dtype=dtype).view(8, 16).T
    check_kda_gate(gate)
    check_kda_gate(gate[:0])
    for bad in (float("nan"), torch.finfo(dtype).tiny / 2, -5.25):
        for index in ((0, 0), (8, 4), (15, 7)):
            copy = gate.clone()
            copy[index] = bad
            with pytest.raises(ValueError, match="log gates"):
                check_kda_gate(copy)


def test_compiled_device_query_keeps_model_and_device_guard(monkeypatch):
    from types import SimpleNamespace

    from attn_gym_ascend import _common

    @torch.compiler.disable
    def name(index):
        return "Ascend950DT" if index == 0 else "Ascend910"

    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=name), raising=False)
    _common._device_name.cache_clear()

    @torch.compile(backend="aot_eager", dynamic=True, fullgraph=True)
    def probe(x):
        if not _common._check_device_model(0):
            raise AssertionError("device 0 must be supported")
        if _common._check_device_model(1):
            raise AssertionError("device 1 must be rejected")
        return x * 2

    try:
        x = torch.tensor([1.0])
        torch.testing.assert_close(probe(x), x * 2)
    finally:
        _common._device_name.cache_clear()
