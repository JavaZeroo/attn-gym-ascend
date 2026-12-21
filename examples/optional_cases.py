# SPDX-License-Identifier: BSD-3-Clause
"""Isolated comparisons for optional A5 kernels. Import each dependency only when used."""

from dataclasses import replace
from functools import partial

import torch
from extended_cases import on_device
from local_cases import LocalCase, linear_cases
from torch.nn import functional as F

from attn_gym_ascend.ops import loss, norm, residual
from attn_gym_ascend.ops.tile_rotary_mul import TileVisionRoPE
from attn_gym_ascend.short_conv import head_first_conv1d


def norm_case(rand, gate):
    args = {"x": rand(64, 256).bfloat16(), "weight": rand(256)}
    if gate:
        args["z"] = rand(64, 256).bfloat16()

    def reference(x, weight, z=None):
        y = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        if z is None:
            return (y * weight).bfloat16()
        a = F.silu(z.float()) if gate == "silu" else z.float().sigmoid()
        return (y.bfloat16().float() * weight * a).bfloat16()

    def target(x, weight, z=None):
        if z is None:
            return norm.tile_rms_norm(x, weight, 1e-6, normalized_shape=(256,))
        return norm.input_dtype_gated_norm(x, z, weight, 1e-6, gate)

    return LocalCase(
        "tile-rmsnorm" if not gate else "turbo-rms-" + gate, args, reference, target, relative=0.01
    )


def residual_case(rand, inject):
    t, s, d, r = 32, 4, 128, 64
    args = {
        "x": rand(t, s * d).bfloat16(),
        "scale": rand(s * d) / 10,
        "down": (rand(r, s * d) / 16).bfloat16(),
        "up": (rand(s * d, r) / 8).bfloat16(),
    }
    if inject:
        args["weight"] = (rand(s, s * d) / 16).bfloat16()

    def reference(x, scale, down, up, weight=None):
        groups = x.float().reshape(t, s, d)
        normalized = groups * (groups.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        flat = (normalized.flatten(1) * (scale + 1)).bfloat16()
        # Respect the rounding after each linear layer in the source recipe.
        z = F.silu(F.linear(flat, down) / s)
        coefficients = F.linear(z, up).sigmoid()
        mixed = (flat * coefficients).view(t, s, d).mean(1)
        if weight is None:
            return mixed.float()
        write = 2 * (F.linear(flat, weight) / s).sigmoid()
        return torch.cat((mixed.float(), write.float()), dim=-1)

    def target(x, scale, down, up, weight=None):
        y = residual.gated_residual(
            x, scale, down, up, weight, streams=s, dim=d, eps=1e-6, seq_len=16, triton_mix=True
        )
        if weight is None:
            return y.float()
        mixed, skip, write = y
        assert skip is x
        return torch.cat((mixed.float(), write.float()), dim=-1)

    return LocalCase(f"turbo-residual-inject{int(inject)}", args, reference, target, relative=0.02)


def cce_case(rand, store):
    t, d, v = 67, 256, 1031
    args = {"hidden": rand(t, d).bfloat16(), "weight": (rand(v, d) / 16).bfloat16()}
    labels = (torch.arange(t) * 41) % v
    labels[::7] = -100
    data = on_device(labels)

    def reference(x, w):
        return F.cross_entropy(F.linear(x.float(), w.float()), labels, reduction="sum")

    def target(x, w):
        (y,) = data(x.device)
        result = loss.chunked_cross_entropy(x, w, y, vt=512, ignore_index=-100, store_logits=store)
        # This release dispatches CCE at call time and has no OpsConfig.cce_loss.
        # Verify the actual autograd node, including the eager fallback case.
        from fsdp_turbo.ops.cce_loss.cce_loss_triton import _ChunkLossCceFused

        if not isinstance(result.grad_fn, _ChunkLossCceFused._backward_cls):
            raise TypeError(f"expected fused CCE, observed {type(result.grad_fn).__name__}")
        return result

    return LocalCase(
        f"turbo-cce-store{int(store)}",
        args,
        reference,
        target,
        atol=0.02,
        rtol=0.01,
        relative=0.01,
    )


def vision_case(rand):
    args = {"q": rand(32, 4, 128).bfloat16(), "k": rand(32, 2, 128).bfloat16()}
    angle = rand(32, 1, 64)
    cache = torch.polar(torch.ones_like(angle), angle)
    data = on_device(cache)

    def reference(q, k):
        x = torch.cat((q, k), 1).float().reshape(32, 6, 64, 2)
        return torch.view_as_real(torch.view_as_complex(x) * cache).flatten(-2).bfloat16()

    def target(q, k):
        (z,) = data(q.device)
        return torch.cat(TileVisionRoPE.apply_rotary_emb(q, k, z), 1)

    return LocalCase("tile-vision-rope", args, reference, target, relative=0.006)


def conv_case(rand):
    b, t, h, d = 2, 63, 4, 128
    args = {"x": rand(b, t, h * d).bfloat16(), "w": (rand(h * d, 4) / 4).bfloat16()}

    def reference(x, w):
        y = F.conv1d(F.pad(x.float().transpose(1, 2), (3, 0)), w.float()[:, None], groups=h * d)
        return F.silu(y).transpose(1, 2).view(b, t, h, d).transpose(1, 2).bfloat16()

    return LocalCase(
        "turbo-conv", args, reference, partial(head_first_conv1d, heads=h), relative=0.01
    )


def cases(seed):
    from attn_gym_ascend.gdn import turbo_gdn

    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    for gate in ("silu", "sigmoid"):
        yield norm_case(rand, gate)
    for inject in (False, True):
        yield residual_case(rand, inject)
        yield cce_case(rand, inject)
    yield conv_case(rand)
    for case in linear_cases(rand):
        if case.name == "gdn-bnsd":
            yield replace(case, name="turbo-gdn", npu=partial(turbo_gdn, head_first=True))
    yield norm_case(rand, None)
    yield vision_case(rand)
