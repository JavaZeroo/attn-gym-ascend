# SPDX-License-Identifier: BSD-3-Clause
"""Training shapes for local NPU operators, independent of model or distributed libraries."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LocalCase:
    name: str
    inputs: dict[str, torch.Tensor]
    reference: Callable
    npu: Callable
    atol: float = 0.02
    rtol: float = 0.02
    relative: float = 0.0625


def _normalize(x):
    value = x.float()
    return (value * (value.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def kda_reference(q, k, v, g, beta, a, bias, *, offsets, softplus=False):
    from attn_gym.linear import chunk_kda

    # An overflow in the projected gate sum would also poison dA in the oracle.
    logits = g.double() + bias.double()
    gain = a.double().exp()[:, None]
    gate = (-gain * F.softplus(logits) if softplus else -5.0 * (logits * gain).sigmoid()).float()
    return chunk_kda(
        _normalize(q),
        _normalize(k),
        v,
        gate,
        beta.float().sigmoid(),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32),
        impl="reference",
    )[0]


def linear_cases(rand):
    from functools import partial

    from attn_gym.linear import chunk_gdn

    from attn_gym_ascend.gdn import fused_gdn
    from attn_gym_ascend.ops.kda import fused_kda
    from attn_gym_ascend.ops.kda_scan import KDAStateScan, chunk_table
    from attn_gym_ascend.short_conv import packed_conv1d

    def make_kda(length, heads, scan, *, softplus=False, extreme=False):
        offsets = [0, 37, length] if scan else [0, 37, 37, length]

        def target(q, k, v, g, beta, a, bias):
            if not scan:
                return fused_kda(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    a,
                    bias,
                    cu_seqlens=offsets,
                    lower_bound=None if softplus else -5.0,
                )

            def exchange(summary, *, forward):
                return summary.new_zeros(len(offsets) - 1, heads, 128, 128)

            return KDAStateScan.apply(
                q, k, v, g, beta, a, bias, -5.0, offsets, chunk_table(offsets), exchange
            )

        shape = (1, length, heads, 128)
        values = {key: rand(*shape).bfloat16() for key in ("q", "k", "v", "g")}
        values.update(
            beta=rand(*shape[:-1]).bfloat16(), a=rand(heads) * 0.1, bias=rand(heads, 128) * 0.2 - 2
        )
        label = "scan" if scan else "raw"
        if softplus:
            label = "softplus"
            values["g"].clamp_(-3, 3)
            values["a"].clamp_(-0.25, 0.25)
        if extreme:
            label += "-mixed"
            # Overflow and cancellation coexist in a channel. Other channels
            # still contribute to the same head's gain derivative.
            big = float(torch.tensor(2e38, dtype=torch.bfloat16))
            values["bias"][0, 0] = big
            values["g"][:, ::2, 0, 0] = big
            values["g"][:, 1::2, 0, 0] = -big
        return LocalCase(
            f"kda-{label}-h{heads}",
            values,
            partial(kda_reference, offsets=offsets, softplus=softplus),
            target,
        )

    yield make_kda(129, 2, False)
    yield make_kda(257, 3, False)
    yield make_kda(129, 2, True)
    yield make_kda(129, 2, False, softplus=True)
    yield make_kda(129, 2, False, extreme=True)
    yield make_kda(129, 2, True, extreme=True)

    def gdn_tnd(q, k, v, g, beta):
        return chunk_gdn(
            _normalize(q)[None],
            _normalize(k)[None],
            v[None],
            g[None],
            beta[None],
            cu_seqlens=torch.tensor([0, 37, 37, 129], dtype=torch.int32),
            impl="reference",
        )[0][0]

    def gdn_fused(q, k, v, g, beta):
        return fused_gdn(
            q, k, v, g, beta, cu_seqlens=torch.tensor([0, 37, 37, 129], dtype=torch.int32)
        )

    def gdn_bnsd(q, k, v, g, beta):
        return chunk_gdn(
            _normalize(q).transpose(1, 2),
            _normalize(k).transpose(1, 2),
            v.transpose(1, 2),
            g,
            beta,
            impl="reference",
        )[0]

    yield LocalCase(
        "gdn-packed",
        {
            "q": rand(129, 2, 128).bfloat16(),
            "k": rand(129, 2, 128).bfloat16(),
            "v": rand(129, 4, 128).bfloat16(),
            "g": -rand(129, 4).sigmoid(),
            "beta": rand(129, 4).sigmoid(),
        },
        gdn_tnd,
        gdn_fused,
    )
    yield LocalCase(
        "gdn-bnsd",
        {
            "q": rand(2, 2, 128, 128).bfloat16(),
            "k": rand(2, 2, 128, 128).bfloat16(),
            "v": rand(2, 2, 128, 128).bfloat16(),
            "g": -rand(2, 128, 2).sigmoid(),
            "beta": rand(2, 128, 2).sigmoid(),
        },
        gdn_bnsd,
        partial(fused_gdn, head_first=True),
    )

    def conv_ref(x, w):
        from attn_gym.linear import causal_conv1d

        # Fuse SiLU in the FP32 reference. An intermediate BF16 cast before
        # SiLU would also round dSiLU before the convolution weight reduction.
        return causal_conv1d(
            x.unsqueeze(0),
            w.to(x.dtype).squeeze(1),
            cu_seqlens=torch.tensor([0, 17, 129], dtype=torch.int32),
            activation="silu",
            impl="reference",
        )[0]

    conv = {"x": rand(129, 256).bfloat16(), "weight": rand(256, 1, 4) * 0.125}
    for graph in (False, True):
        yield LocalCase(
            f"conv-{'graph' if graph else 'eager'}",
            conv,
            conv_ref,
            partial(
                packed_conv1d, cu_seqlens=[0, 17, 129], fused_silu_grad=True, graph_capture=graph
            ),
        )


def dense_cases(rand):
    from attn_gym_ascend.ops.fusion import fusion_attention, packed_attention
    from attn_gym_ascend.ops.qsa import selected_attention
    from attn_gym_ascend.ops.varlen import varlen_attn

    def data(nheads=4, vdim=128):
        return {
            "q": rand(129, 4, 128).bfloat16(),
            "k": rand(129, nheads, 128).bfloat16(),
            "v": rand(129, nheads, vdim).bfloat16(),
        }

    def attend(q, k, v, mask=None):
        groups = q.shape[1] // k.shape[1]
        logits = (
            torch.einsum("thd,shd->hts", q.float(), k.float().repeat_interleave(groups, 1))
            * q.shape[-1] ** -0.5
        )
        if mask is not None:
            logits = logits.masked_fill(mask, float("-inf"))
        probs = logits.softmax(-1)
        return torch.einsum("hts,shd->thd", probs, v.float().repeat_interleave(groups, 1)).to(
            q.dtype
        )

    def packed_ref(q, k, v, causal):
        def piece(a, b, c):
            mask = torch.ones(a.size(0), a.size(0), dtype=torch.bool).triu_(1) if causal else None
            return attend(a, b, c, mask)

        return torch.cat([piece(q[:37], k[:37], v[:37]), piece(q[37:], k[37:], v[37:])])

    def packed_fa(q, k, v):
        offsets = torch.tensor([0, 37, 37, 129], dtype=torch.int32, device=q.device)
        return varlen_attn(q, k, v, offsets, offsets, 92, 92, enable_gqa=True, window_size=(-1, 0))

    yield LocalCase("varlen-gqa", data(2), lambda q, k, v: packed_ref(q, k, v, True), packed_fa)
    yield LocalCase(
        "packed-vision",
        data(),
        lambda q, k, v: packed_ref(q, k, v, False),
        lambda q, k, v: packed_attention(q, k, v, [37, 129]),
    )

    def causal(q, k, v):
        return attend(q, k, v, torch.ones(129, 129, dtype=torch.bool).triu_(1))

    def fusion(offload):
        def target(q, k, v):
            mask = torch.ones(1, 1, 129, 129, dtype=torch.bool, device=q.device).triu_(1)
            return fusion_attention(q, k, v, mask, cpu_offload=offload)

        return target

    for offload in (False, True):
        yield LocalCase(f"fusion-offload-{int(offload)}", data(4, 64), causal, fusion(offload))

    def selected(q, k, v):
        positions = torch.arange(129, device=q.device)
        indices = (positions[:, None] - torch.arange(17, device=q.device)).clamp_min(-1)
        indices[17] = -1
        return selected_attention(q, k, v, indices.int(), scale=128**-0.5)

    def selected_ref(q, k, v):
        diff = torch.arange(129)[:, None] - torch.arange(129)
        out = attend(q, k, v, (diff < 0) | (diff >= 17))
        return out.masked_fill((torch.arange(129) == 17)[:, None, None], 0)

    yield LocalCase("qsa-empty-row", data(), selected_ref, selected)


def pointwise_cases(rand):
    from attn_gym_ascend.ops.activation import swiglu
    from attn_gym_ascend.ops.gmm import grouped_linear
    from attn_gym_ascend.ops.norm import rmsnorm_forward
    from attn_gym_ascend.ops.rotary_mul import rotary_mul

    def mm_ref(x, w):
        return torch.cat(
            [
                x[:32].float() @ w[0].bfloat16().float().T,
                x[32:].float() @ w[2].bfloat16().float().T,
            ]
        ).to(x.dtype)

    def grouped(direct, packed):
        def op(x, w):
            offsets = torch.tensor([32, 32, 96], dtype=torch.int64, device=x.device)
            return grouped_linear(x, w, offsets, direct_weight_grad=direct, packed=packed)

        return op

    for direct, packed in [(False, False), (True, False), (False, True)]:
        values = {"x": rand(96, 128).bfloat16(), "w": rand(3, 256, 128) * 0.0625}
        yield LocalCase(
            "gmm-" + ("direct" if direct else "packed" if packed else "transpose"),
            values,
            mm_ref,
            grouped(direct, packed),
        )
    yield LocalCase(
        "swiglu",
        {"x": rand(129, 128, 2).bfloat16().transpose(1, 2)},
        lambda x: (F.silu(x[:, 0].float()) * x[:, 1].float()).to(x.dtype),
        swiglu,
    )

    def norm_ref(x, w):
        return F.rms_norm(x.float(), (x.shape[-1],), w.float(), 1e-6).to(x.dtype)

    yield LocalCase(
        "rmsnorm",
        {"x": rand(129, 128).bfloat16(), "w": rand(128)},
        norm_ref,
        lambda x, w: rmsnorm_forward(x, w, 1e-6),
    )

    def gated(x, z, w):
        from attn_gym_ascend.ops.gated_norm import sigmoid_gated_rms_norm

        return sigmoid_gated_rms_norm(x, z, w, 1e-6)

    def gate_ref(x, z, w):
        norm = F.rms_norm(x.float(), (x.shape[-1],), w, 1e-6)
        return (norm * z.float().sigmoid()).to(x.dtype)

    for width in (128, 4352):
        yield LocalCase(
            f"gated-rmsnorm-d{width}",
            {"x": rand(19, width).bfloat16(), "z": rand(19, width).bfloat16(), "w": rand(width)},
            gate_ref,
            gated,
        )

    angles = rand(65, 1, 64)
    cache = torch.polar(torch.ones_like(angles), angles)

    def vision_ref(x):
        return (
            torch.view_as_real(torch.view_as_complex(x.float().unflatten(-1, (64, 2))) * cache)
            .flatten(-2)
            .to(x.dtype)
        )

    def vision_kernel(fused):
        def op(x):
            return rotary_mul(x, None, cache.to(x.device), allow_fused=fused)

        return op

    for fused in (True, False):
        yield LocalCase(
            f"vision-rope-{'triton' if fused else 'npu'}",
            {"x": rand(65, 4, 128).bfloat16()},
            vision_ref,
            vision_kernel(fused),
        )

    def residual_ref(x, w, p, prefix):
        values = torch.cat([x, prefix.unsqueeze(1)], 1)
        keys = F.rms_norm(values, (x.size(-1),), eps=1e-5)
        score = (keys * (w * p)).sum(-1)
        return (score.softmax(-1)[..., None] * values).sum(1)

    def residual_fn(graph):
        def op(x, w, p, prefix):
            from attn_gym_ascend.ops.attention_residual import (
                AttentionResidual,
                GraphAttentionResidual,
                register_graph_ops,
            )

            if graph:
                register_graph_ops()
            cls = GraphAttentionResidual if graph else AttentionResidual
            return cls.apply(
                prefix, x, w, p, 1e-5, torch.npu.get_device_properties(0).vector_core_num
            )

        return op

    for graph in (False, True):
        yield LocalCase(
            f"attn-res-{'graph' if graph else 'eager'}",
            {
                "x": rand(16, 3, 1024),
                "w": rand(1024),
                "p": rand(1024) / 32,
                "prefix": rand(16, 1024),
            },
            residual_ref,
            residual_fn(graph),
            5e-5,
            5e-5,
            5e-5,
        )


def sparse_cases(rand):
    from attn_gym_ascend.ops.permute import permute, unpermute
    from attn_gym_ascend.ops.sparse import packed_topk, unpack_topk

    # Uniquely ranked keys exercise right-aligned prefix masks and document-local indices.
    ends_q, ends_k = [17, 64], [33, 112]
    k = torch.zeros(112, 128, dtype=torch.bfloat16)
    k[:, 0] = torch.arange(1, len(k) + 1)
    data = {"q": torch.ones(64, 8, 128, dtype=k.dtype), "k": k, "w": torch.ones(64, 8) * 0.125}

    def indexer(q, k, w):
        cu_q = torch.tensor([0, *ends_q], device=q.device, dtype=torch.int32)
        cu_k = torch.tensor([0, *ends_k], device=q.device, dtype=torch.int32)
        local = packed_topk(q, k, w, 8, cu_q[1:], cu_k[1:])
        indices, scores = unpack_topk(local, q, k, w, cu_q, cu_k, None, True)
        return scores.gather(1, indices.argsort(-1))

    def index_ref(q, k, w):
        last = torch.cat((torch.arange(16, 33), torch.arange(65, 112)))
        indices = last[:, None] - torch.arange(7, -1, -1)
        scores = torch.einsum("qhd,qjd->qhj", q.float(), k.float()[indices])
        return (scores.relu() * w[:, :, None]).sum(1)

    yield LocalCase("indexer-prefix", data, index_ref, indexer)

    ids = torch.arange(64).view(32, 2).int() % 5
    weights = rand(32, 2).softmax(-1)

    def reorder(x, p):
        selected, order = permute(x, ids.to(x.device))
        return unpermute(selected, order, p)

    yield LocalCase(
        "permute",
        {"x": rand(32, 128).bfloat16(), "p": weights},
        lambda x, p: (x.float() * p.sum(-1, keepdim=True)).to(x.dtype),
        reorder,
    )


def mla_cases(rand):
    from functools import lru_cache

    from attn_gym_ascend.ops.mla import fused_mla_kv, fused_mla_q

    def make(length, heads, width, rope, explicit, dtype):
        angle = rand(2 * length, rope // 2)
        cache = torch.polar(torch.ones_like(angle), angle)
        pos = torch.arange(2 * length, dtype=torch.int32).flip(0).reshape(2, length)
        phase = cache[pos] if explicit else cache[:length]
        args = {
            "q": rand(2, length, heads, width + rope).to(dtype),
            "kv": rand(2, length, heads, width + 128).to(dtype),
            "pe": rand(2, length, rope).to(dtype),
        }

        @lru_cache
        def metadata(device):
            return cache.to(device), pos.to(device) if explicit else None

        def reference(q, kv, pe):
            def rotate(x, z):
                pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
                return torch.view_as_real(pairs * z).flatten(-2).to(x.dtype)

            rotated_q = rotate(q[..., width:], phase.unsqueeze(-2))
            rotated_k = rotate(pe, phase).unsqueeze(2).expand(-1, -1, heads, -1)
            return torch.cat(
                (q[..., :width], rotated_q, kv[..., :width], rotated_k, kv[..., width:]), -1
            )

        def target(q, kv, pe):
            table, ids = metadata(q.device)
            query = fused_mla_q(q, table, ids, width)
            key, value = fused_mla_kv(kv, pe, table, ids, width)
            return torch.cat((query, key, value), -1)

        return LocalCase(f"mla-h{heads}-p{width}-r{rope}", args, reference, target)

    yield make(65, 8, 128, 64, True, torch.bfloat16)
    yield make(17, 3, 96, 64, False, torch.float16)
    yield make(7, 1, 64, 32, True, torch.float32)


def router_cases(rand):
    from attn_gym_ascend.ops.router import softmax_topk

    def make(tokens, experts, k, normalize, use_bias):
        x = rand(tokens, experts)

        def run(logits, *, native):
            b = logits[0].detach() * 0.01 if use_bias else None
            if native:
                weights, ids, mask, p = softmax_topk(
                    logits,
                    b,
                    top_k=k,
                    route_norm=normalize,
                    route_norm_epsilon=0.002,
                    route_scale=1.5,
                )
            else:
                p = logits.softmax(-1)
                ids = (p if b is None else p + b).topk(k, dim=1).indices
                mask = torch.zeros_like(p, dtype=torch.bool).scatter(1, ids, True)
                weights = p.gather(1, ids)
                if normalize:
                    weights = weights / (weights.sum(1, keepdim=True) + 0.002)
                weights = weights * 1.5
            return torch.cat((weights, p, mask.float(), ids.float()), dim=-1)

        return LocalCase(
            f"router-e{experts}-k{k}-bias{int(use_bias)}",
            {"logits": x},
            lambda x: run(x, native=False),
            lambda x: run(x, native=True),
            atol=1e-5,
            rtol=1e-5,
            relative=1e-4,
        )

    yield make(17, 64, 1, False, False)
    yield make(65, 128, 8, True, True)
    yield make(129, 256, 4, True, False)


def cases(seed):
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=generator)

    for factory in (
        linear_cases,
        dense_cases,
        pointwise_cases,
        sparse_cases,
        router_cases,
        mla_cases,
    ):
        yield from factory(rand)


def grouped_cases(seed, *, fused=True):
    """Use identical inputs and output gradients for the two normalization launches."""
    from functools import partial

    from attn_gym_ascend.ops.grouped_norm import grouped_offset_rms_norm
    from attn_gym_ascend.ops.norm import grouped_rms_norm

    generator = torch.Generator().manual_seed(seed)

    def make(rows, groups, width, dtype):
        shape = (rows, groups * width)
        x = torch.randn(shape, generator=generator).to(dtype)
        weight = torch.randn(shape[1], generator=generator) * 0.25

        def reference(x, w):
            grouped = x.double().view(rows, groups, width)
            value = grouped * (grouped.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            return (value.view_as(x) * (1 + w.double())).to(x.dtype)

        def split(x, w):
            return grouped_rms_norm(x, 1 + w.float(), 1e-6, group_size=width)

        op = partial(grouped_offset_rms_norm, eps=1e-6, group_size=width) if fused else split
        bf = dtype == torch.bfloat16
        return LocalCase(
            f"grouped-rms-t{rows}-g{groups}-d{width}-{'bf16' if bf else 'fp32'}",
            {"x": x, "weight": weight},
            reference,
            op,
            atol=0.02 if bf else 0.0001,
            rtol=0.012 if bf else 1e-4,
            relative=0.005 if bf else 1e-5,
        )

    for shape in (
        (1, 4, 128, torch.bfloat16),
        (65, 3, 192, torch.float32),
        (129, 8, 256, torch.bfloat16),
        (64, 4, 1536, torch.bfloat16),
        (257, 4, 4096, torch.bfloat16),
        (33, 4, 8192, torch.bfloat16),
    ):
        yield make(*shape)
