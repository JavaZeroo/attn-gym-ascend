# SPDX-License-Identifier: BSD-3-Clause
"""Test rotary gather, prefix packing, aliasing, and the shared K reduction."""

import sys
from types import SimpleNamespace

import pytest
import torch

from attn_gym_ascend.ops import mla


def rotate(x, phases):
    z = torch.view_as_complex(x.float().contiguous().unflatten(-1, (-1, 2)))
    return torch.view_as_real(z * phases).flatten(-2).to(x.dtype)


@pytest.fixture
def mock_kernel(monkeypatch):
    def op(x, coeff, inverse, *, prefix):
        assert not inverse and coeff.shape[-1] == 2
        tail = rotate(x, torch.view_as_complex(coeff))
        return torch.cat((prefix, tail), dim=-1)

    def inverse(x, k, coeff, *, inverse, allow_fused):
        assert k is None and inverse and allow_fused
        return rotate(x, coeff.conj())

    monkeypatch.setitem(
        sys.modules, "attn_gym_ascend.ops._vision_rope_triton", SimpleNamespace(rotate=op)
    )
    monkeypatch.setattr(mla, "rotary_mul", inverse)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["default", "flat", "shared", "per_example"])
@pytest.mark.parametrize("heads", [1, 5])
def test_projection(mock_kernel, dtype, mode, heads):
    generator = torch.Generator().manual_seed(1234)

    def x(*dims):
        return torch.randn(*dims, dtype=dtype, generator=generator).requires_grad_()

    q = x(2, heads, 7, 28).transpose(1, 2)
    kv = x(2, 7, heads, 21)
    k = x(2, 7, 24)[..., 8:]
    cache = torch.polar(torch.ones(11, 8), torch.randn(11, 8, generator=generator)).conj()
    ids = torch.randint(0, 11, (2, 7), generator=generator, dtype=torch.int32)
    positions = {"default": None, "flat": ids[0], "shared": ids[:1], "per_example": ids}[mode]
    phase = cache[:7] if positions is None else cache[positions]
    inputs = q, kv, k
    original = [t.detach().clone() for t in inputs]
    query = mla.fused_mla_q(q, cache, positions, 12)
    key, value = mla.fused_mla_kv(kv, k, cache, positions, 12)
    assert value.data_ptr() == kv[..., 12:].data_ptr()
    assert all(torch.equal(t, ref) for t, ref in zip(inputs, original, strict=True))
    q_ref = torch.cat((q[..., :12], rotate(q[..., 12:], phase.unsqueeze(-2))), -1)
    tail = rotate(k, phase).unsqueeze(2).expand(-1, -1, heads, -1)
    refs = (q_ref, torch.cat((kv[..., :12], tail), -1), kv[..., 12:])
    actual = query, key, value
    torch.testing.assert_close(actual, refs, atol=0, rtol=0)
    grads = [torch.randn(t.shape, generator=generator, dtype=dtype) for t in actual]
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grads), torch.autograd.grad(refs, inputs, grads)
    )


def test_meta_and_contract():
    q = torch.empty(2, 17, 4, 192, device="meta")
    phase = torch.empty(40, 32, dtype=torch.complex64, device="meta")
    out = mla.fused_mla_q(q, phase, None, 128)
    assert out.device.type == "meta" and out.shape == q.shape
    with pytest.raises(ValueError, match="cache"):
        mla.fused_mla_q(q, phase[:16], None, 128)
    with pytest.raises(ValueError, match="positions"):
        mla.fused_mla_q(q, phase, torch.empty(2, 4, device="meta"), 128)
    with pytest.raises(ValueError, match="cache"):
        mla.fused_mla_q(q, phase.detach().requires_grad_(), None, 128)
    with pytest.raises(ValueError, match="packed"):
        mla.fused_mla_kv(q, q, phase, None, 128)
