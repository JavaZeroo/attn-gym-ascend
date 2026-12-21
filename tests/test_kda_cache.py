# SPDX-License-Identifier: BSD-3-Clause
"""Only the cache update belongs to the backend. All request metadata stays outside."""

import pytest
import torch

from attn_gym_ascend.ops.kda_cache import Decode, Prefill, cached_kda


@pytest.mark.parametrize("split", [0, 2, 6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cache_slices_and_writes(split, dtype):
    torch.manual_seed(42)
    t, h, d = 6, 2, 8
    qkv = torch.randn(t + 2, 3 * h * d, dtype=torch.bfloat16)
    gate = torch.randn(t + 2, h, d, dtype=qkv.dtype)
    beta = torch.randn(t + 2, h, dtype=qkv.dtype)
    a = torch.randn(h, dtype=qkv.dtype)
    bias = torch.randn(h, d, dtype=qkv.dtype)
    state = torch.randn(10, h, d, d, dtype=dtype)
    state[8].fill_(torch.nan)
    prev = state.clone()
    out = torch.full_like(gate, -3.0)
    seen = []

    def check(args, idx):
        q, k, v, g, b = args[:5]
        for value, ref in zip([q, k, v], qkv[idx].chunk(3, -1), strict=True):
            torch.testing.assert_close(value, ref.reshape(1, -1, h, d))
        torch.testing.assert_close(g, gate[idx].unsqueeze(0))
        torch.testing.assert_close(b, beta[idx].float().sigmoid().unsqueeze(0))
        torch.testing.assert_close(args[-2], a.float())
        torch.testing.assert_close(args[-1], bias.flatten().float())

    def recurrent(*args, lower_bound):
        seen.append("decode")
        check(args, slice(0, split))
        assert args[5] is state and lower_bound == -3.5
        assert args[6] is decode.starts and args[7] is decode.slots
        state[args[7].long()] += 1
        return args[2]

    def chunk(*args, lower_bound):
        seen.append("prefill")
        check(args, slice(split, t))
        assert lower_bound == -3.5
        assert args[6] is prefill.starts and args[7] is prefill.chunks
        torch.testing.assert_close(args[5][0], prev[7])
        assert not torch.count_nonzero(args[5][1])
        return args[2], args[5].float() + 2

    decode = (
        Decode(recurrent, split, torch.arange(split + 1), torch.arange(1, split + 1))
        if split
        else None
    )
    prefill = (
        Prefill(
            chunk,
            [0, 1, t - split],
            [[0, 0], [1, 0]],
            torch.tensor([7, 8], dtype=torch.int32),
            torch.tensor([True, False]),
        )
        if split < t
        else None
    )
    cached_kda(
        qkv[:t], gate, beta, a, bias, state, out, lower_bound=-3.5, decode=decode, prefill=prefill
    )
    assert seen == (["decode"] if split else []) + (["prefill"] if split < t else [])
    torch.testing.assert_close(out[:t], qkv[:t, -h * d :].reshape(t, h, d))
    assert (out[t:] == -3).all()
    prev[1 : split + 1] += 1
    if split < t:
        prev[7:9] = torch.stack([prev[7], torch.zeros_like(prev[7])]).float() + 2
    torch.testing.assert_close(state, prev, equal_nan=True)


def test_missing_suffix_fails_before_kernel():
    with pytest.raises(ValueError, match="cover"):
        cached_kda(torch.zeros(3, 2), None, None, None, None, None, None, lower_bound=-5.0)


@pytest.mark.parametrize("gain", [90, -90, float("nan")])
def test_unsafe_gain_does_not_advance_any_slot(gain):
    state = torch.ones(2, 1, 128, 128)
    out = torch.full((1, 1, 128), -1.0)
    gate = torch.zeros_like(out)
    before = (state._version, out._version)
    with pytest.raises(RuntimeError, match="A_log"):
        cached_kda(
            torch.zeros(1, 384),
            gate,
            gate[..., 0],
            torch.tensor([gain], dtype=torch.float32),
            gate[0],
            state,
            out,
            lower_bound=-5,
            decode=Decode(None, 1, torch.arange(2), torch.tensor([1])),
        )
    assert before == (state._version, out._version)
