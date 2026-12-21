# SPDX-License-Identifier: BSD-3-Clause
"""Optional CANN and sparse attention comparisons against dense PyTorch oracles."""

from functools import lru_cache

import torch
from local_cases import LocalCase
from torch.nn import functional as F


def on_device(*tensors):
    @lru_cache
    def get(device):
        return tuple(t.to(device) for t in tensors)

    return get


def _documents(lengths):
    return torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)


def _selection(tokens, pad):
    col = torch.arange(tokens)
    allowed = (col[:, None] >= col) & ((col[:, None] >= 32) == (col >= 32))
    allowed[tokens - pad :] = False
    # Sort valid ids ahead of -1 slots. Keep both documents' global offsets.
    indices = torch.where(allowed, col, -1).sort(-1, descending=True).values.int()
    return allowed, F.pad(indices, (0, 1024 - tokens), value=-1), _documents((32, tokens - 32))


def _teacher(q, k, qr, kr, allowed, scale):
    logits = (q.float() @ k.float().T + qr.float() @ kr.float().T) * scale
    logits.masked_fill_(~allowed[:, None, :], -torch.inf)
    lse = logits.logsumexp(-1)
    scores = logits.masked_fill(~allowed.any(-1)[:, None, None], 0).softmax(-1)
    return scores.masked_fill(~allowed[:, None], 0), lse


def sparse_case(rand, heads, pad):
    from attn_gym_ascend.ops.sparse_attention import sparse_attention

    tokens, scale = 129, 576**-0.5
    allowed, indices, cu = _selection(tokens, pad)
    metadata = on_device(indices, cu)
    args = {
        "q": (rand(tokens, heads, 512) * 0.3).bfloat16(),
        "kv": (rand(tokens, 512) * 0.3).bfloat16(),
        "qr": (rand(tokens, heads, 64) * 0.3).bfloat16(),
        "kr": (rand(tokens, 64) * 0.3).bfloat16(),
    }

    def oracle(q, kv, qr, kr):
        scores, lse = _teacher(q, kv, qr, kr, allowed, scale)
        return _pack(scores @ kv.float(), lse.detach())

    def _pack(output, lse):
        if pad:
            if not torch.isneginf(lse[-pad:]).all() or output[-pad:].count_nonzero():
                raise AssertionError("Unexpected empty sparse row")
            lse = lse.masked_fill(torch.isneginf(lse), 0.0)
        return torch.cat((output.float(), lse.unsqueeze(-1)), -1)

    def target(q, kv, qr, kr):
        ids, offsets = metadata(q.device)
        return _pack(*sparse_attention(q, kv, qr, kr, ids, offsets, offsets, scale))

    return LocalCase(f"sfa-h{heads}-pad{pad}", args, oracle, target)


def kl_case(rand, heads, pad):
    from attn_gym_ascend.ops.indexer_kl import IndexerKL, indexer_kl_grads

    tokens, scale = 128, 576**-0.5
    allowed, indices, cu = _selection(tokens, pad)
    args = {
        "qi": (rand(tokens, 8, 128) * 0.1).bfloat16(),
        "ki": (rand(tokens, 128) * 0.1).bfloat16(),
        "weights": rand(tokens, 8) * 0.1,
    }
    q = rand(tokens, heads, 576).bfloat16()
    k = rand(tokens, 576).bfloat16()
    teacher, lse = _teacher(q[..., :512], k[..., :512], q[..., 512:], k[..., 512:], allowed, scale)
    teacher = teacher.mean(1)
    teacher = teacher / teacher.sum(1, keepdim=True).clamp_min(1e-30)
    metadata = on_device(q, k, indices, lse, cu, ~allowed.any(-1))
    native = next(h for h in (32, 48, 64, 128) if h >= heads)

    def oracle(qi, ki, w):
        logits = (qi.float() @ ki.float().T).relu()
        scores = (logits * w.unsqueeze(-1)).sum(1).masked_fill(~allowed, -torch.inf)
        logp = (
            scores.masked_fill(~allowed.any(1)[:, None], 0)
            .log_softmax(-1)
            .masked_fill(~allowed, 0)
        )
        return (torch.special.xlogy(teacher, teacher) - teacher * logp).sum().reshape(1)

    def target(qi, ki, w):
        tq, tk, ids, norm, offsets, padding = metadata(qi.device)
        return IndexerKL.apply(
            indexer_kl_grads,
            1,
            qi,
            ki,
            w,
            tq[..., :512],
            tk[..., :512],
            tq[..., 512:],
            tk[..., 512:],
            ids,
            norm,
            offsets,
            offsets,
            padding,
            heads,
            native,
            scale,
        ).reshape(1)

    return LocalCase(
        f"indexer-kl-h{heads}-pad{pad}", args, oracle, target, atol=0.003, rtol=0.01, relative=0.02
    )


def compressed_case(rand, ratio, lengths):
    from attn_gym_ascend.ops.compressed import sparse_flash_mla

    n, window = sum(lengths), 3
    scale = 512**-0.5
    pool = [length // ratio for length in lengths]
    width = max(pool)
    rows = []
    for length in lengths:
        for i in range(length):
            keep = (i + 1) // ratio
            rows.append(list(range(keep)) + [-1] * (width - keep))
    indices = torch.tensor(rows, dtype=torch.int32)
    meta = on_device(indices, _documents(lengths), _documents(pool))
    args = {
        "q": rand(n, 2, 512).bfloat16(),
        "kv": rand(n, 512).bfloat16(),
        "comp": rand(sum(pool), 512).bfloat16(),
        "sink": rand(2),
    }

    def oracle(q, kv, comp, sink):
        out = []
        for q_i, kv_i, c_i in zip(
            q.split(lengths), kv.split(lengths), comp.split(pool), strict=True
        ):
            values = torch.cat((kv_i, c_i)).float()
            pos = torch.arange(len(q_i))
            causal = (pos[:, None] >= pos) & (pos[:, None] < pos + window)
            visible = (torch.arange(len(c_i)) + 1) * ratio <= pos[:, None] + 1
            mask = torch.cat((causal, visible), dim=-1)
            logits = (q_i.float() @ values.T) * scale
            logits = torch.cat(
                (
                    logits.masked_fill(~mask[:, None], -torch.inf),
                    sink[None, :, None].expand(len(q_i), -1, -1),
                ),
                -1,
            )
            out.append(pack(logits.softmax(-1)[..., :-1] @ values, logits.logsumexp(-1).detach()))
        return torch.cat(out)

    def pack(y, lse):
        return torch.cat((y.float(), lse[..., None]), -1)

    def target(q, kv, comp, sink):
        ids, cu, cu_comp = meta(q.device)
        return pack(
            *sparse_flash_mla(q, kv, comp, ids, sink, scale, ratio, window, cu, cu_comp, False)
        )

    return LocalCase(
        f"csa-r{ratio}-t{n}", args, oracle, target, atol=0.06, rtol=0.02, relative=0.02
    )


def partial_rope(rand, dtype):
    angles = rand(69, 1, 32)
    cos = angles.cos().repeat_interleave(2, -1).to(dtype)
    sin = angles.sin().repeat_interleave(2, -1).to(dtype)
    meta = on_device(cos, sin)

    def reference(x):
        part = x[..., -64:].float().unflatten(-1, (-1, 2))
        a, b = part.unbind(-1)
        rotated = torch.stack((-b, a), -1).flatten(-2)
        return torch.cat((x[..., :-64], (part.flatten(-2) * cos - rotated * sin).to(dtype)), -1)

    def target(x):
        from attn_gym_ascend.ops.partial_rotary import partial_rotary_mul

        c, s = meta(x.device)
        return partial_rotary_mul(x, c, -s)

    return LocalCase(
        f"partial-rope-{dtype}",
        {"x": rand(4, 69, 512).transpose(0, 1).to(dtype)},
        reference,
        target,
    )


def situ_case(rand, cap):
    from attn_gym_ascend.ops.activation import situ_glu

    def oracle(x):
        gate, up = x.float().unbind(-2)
        if cap:
            up = cap * torch.tanh(up / cap)
        return (torch.tanh(gate / 4) * 4 * gate.sigmoid() * up).to(x.dtype)

    def target(x):
        return situ_glu(x, 4.0, cap)

    return LocalCase(f"situ-cap{cap}", {"x": rand(65, 2, 512).bfloat16()}, oracle, target)


def mhc_post(rand):
    args = {
        "residual": rand(16, 1, 4, 32).bfloat16(),
        "comb": rand(16, 1, 4, 4),
        "x": rand(16, 1, 32).bfloat16(),
        "post": rand(16, 1, 4),
    }

    def oracle(residual, comb, x, post):
        y = comb.transpose(-1, -2) @ residual.float() + x.float().unsqueeze(-2) * post[..., None]
        return y.bfloat16()

    def target(residual, comb, x, post):
        from attn_gym_ascend.ops.mhc import MhcPost

        return MhcPost.apply(residual, comb, x, post).view_as(residual)

    return LocalCase("mhc-post", args, oracle, target)


def selection(t, ratio, slots):
    ids = torch.arange(slots, dtype=torch.int32).repeat(t, 1)
    return ids.masked_fill(ids >= ((torch.arange(t) + 1) // ratio)[:, None], -1)


def residual_case(rand):
    from attn_gym_ascend.ops.residual import update_residuals

    t, s, d = 32, 4, 128
    args = {
        "update": rand(t, d).bfloat16(),
        "residual": rand(t, d * s).bfloat16(),
        "write": rand(t, s),
    }

    def reference(update, residual, write):
        return (
            (update.float()[:, None, :] * write[..., None] + residual.float().view(t, s, d))
            .flatten(1)
            .bfloat16()
        )

    return LocalCase(
        "residual-write",
        args,
        reference,
        lambda a, b, c: update_residuals(a, b, c, seq_len=16),
        relative=0.006,
    )


def pool_case(rand, h):
    from attn_gym_ascend.ops import compressed

    t, d, r = 32, 1024, 4
    args = {
        "x": rand(t, d).bfloat16(),
        "kv": (rand(h, d) / 32).bfloat16(),
        "gate": (rand(h, d) / 32).bfloat16(),
    }

    def reference(x, kv, gate):
        a = x.float() @ kv.float().T
        b = x.float() @ gate.float().T
        return (a.view(-1, r, h) * b.view(-1, r, h).softmax(1)).sum(1).bfloat16()

    def target(x, kv, gate):
        return compressed.compressor_pool(compressed.get_compressor(), x, kv, gate, None, ratio=r)

    return LocalCase(f"compressor-d{h}", args, reference, target, atol=0.04, relative=0.006)


def compressed_kl_case(rand, ratio):
    from attn_gym_ascend.ops.compressed import indexer_gradient

    t, slots, h, d = 69, 64, 32, 128
    ids = selection(t, ratio, slots)
    teacher = rand(t, slots).masked_fill(ids < 0, -1e5).softmax(-1).masked_fill(ids < 0, 0)
    data = on_device(ids, teacher)
    args = {
        "q": (rand(t, h, d) / 8).bfloat16(),
        "k": rand(t // ratio, d).bfloat16(),
        "weights": rand(t, h) / 8,
    }

    def reference(q, k, w):
        scores = ((q.float() @ k.float().T).relu() * w[:, :, None]).sum(1)
        selected = scores.gather(1, ids.long().clamp_min(0)).masked_fill(ids < 0, -1e5)
        value = -(selected.log_softmax(-1) * teacher).sum()
        # The autograd side path contributes only the selected KL gradients.
        return value - value.detach()

    def target(q, k, w):
        return indexer_gradient(q, k, w, *data(q.device), ratio)

    return LocalCase(
        f"compressed-kl-r{ratio}", args, reference, target, atol=0.003, relative=0.006
    )


def block_case(rand):
    from attn_gym_ascend.ops.qsa import block_logits

    t, h, d, slots = 35, 8, 64, 6
    args = {"q": rand(t, h, d), "k": rand(8, d)}
    ids = selection(t, 4, slots).long()
    data = on_device(ids)

    def reference(q, k):
        # Gather before the contraction to test both selected ids and dK.
        x = torch.einsum("thd,tjd->thj", q.double(), k[ids.clamp_min(0)].double())
        return (x.relu().sum(1) / 8).masked_fill(ids < 0, 0).float()

    def target(q, k):
        (idx,) = data(q.device)
        return block_logits(q, k, idx, scale=0.125).masked_fill(idx < 0, 0)

    return LocalCase("qsa-block-logits", args, reference, target, atol=0.001, relative=0.001)


def dilated_case(rand, dilation, length):
    from attn_gym_ascend.short_conv import dilated_conv1d

    d = 256
    args = {"x": rand(2 * length, d).bfloat16(), "w": rand(d, 1, 4) / 4}

    def reference(x, w):
        a = x.float().reshape(2, length, d).transpose(1, 2)
        b = F.conv1d(
            F.pad(a, (3 * dilation, 0)), w.bfloat16().float(), groups=d, dilation=dilation
        )
        return F.silu(b.transpose(1, 2)).reshape_as(x).bfloat16()

    def target(x, w):
        return dilated_conv1d(x, w, dilation=dilation, seq_len=length)

    return LocalCase(
        f"dilated-conv-d{dilation}-t{length}", args, reference, target, relative=0.012
    )


def rotary_case(rand, halves):
    """Test the 3D text RoPE fast paths on both Q and grouped K."""
    inputs = {"q": rand(67, 8, 128).bfloat16(), "k": rand(67, 2, 128).bfloat16()}
    angles = rand(67, 1, 64)
    cosine, sine = angles.cos(), angles.sin()
    cache = (
        torch.cat((cosine, cosine, sine, sine), -1) if halves else torch.stack((cosine, sine), -1)
    )
    tensors = on_device(cache)

    def reference(q, k):
        x = torch.cat((q, k), 1).float()
        if halves:
            real, imag = x.chunk(2, -1)
        else:
            real, imag = x[..., ::2], x[..., 1::2]
        a, b = real * cosine - imag * sine, real * sine + imag * cosine
        out = torch.cat((a, b), -1) if halves else torch.stack((a, b), -1).flatten(-2)
        return out.to(q.dtype)

    def target(q, k):
        from attn_gym_ascend.ops.rope import rotate_halves, rotate_pairs

        fn = rotate_halves if halves else rotate_pairs
        (trig,) = tensors(q.device)
        return torch.cat(fn(q, k, trig), 1)

    return LocalCase(
        "rope-halves" if halves else "rope-pairs", inputs, reference, target, relative=0.008
    )


def gate_case(rand, sigmoid):
    inputs = {"x": rand(97, 192).bfloat16(), "g": rand(97, 192).bfloat16(), "w": rand(192)}
    activation = torch.sigmoid if sigmoid else F.silu

    def reference(x, g, w):
        y = x.float()
        return (
            y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w * activation(g.float())
        ).to(x.dtype)

    def target(x, g, w):
        from attn_gym_ascend.ops.norm import gated_rms_norm

        return gated_rms_norm(x, g, w, 1e-6, activation)

    return LocalCase(
        "gated-norm-fp32-sigmoid" if sigmoid else "gated-norm-fp32-silu",
        inputs,
        reference,
        target,
        relative=0.008,
    )


def routed_case(rand):
    # Different expert coefficients expose ordering errors that cancel when
    # a round trip only permutes and immediately restores identical copies.
    tokens, groups, copies = 67, 16, 4
    ids = rand(tokens, groups).argsort(-1)[:, :copies].contiguous()
    routing = rand(tokens, copies).softmax(-1)
    scale = torch.arange(1, groups + 1).bfloat16() / 16
    tensors = on_device(ids.int(), scale)

    def reference(x, p):
        y = x[:, None, :] * scale[ids].unsqueeze(-1)
        return (y.float() * p.unsqueeze(-1)).sum(1).to(x.dtype)

    def target(x, p):
        from attn_gym_ascend.ops.permute import permute, unpermute

        indices, weights = tensors(x.device)
        rows, order = permute(x, indices)
        experts = indices.flatten().sort().values
        return unpermute(rows * weights[experts.long(), None], order, p)

    return LocalCase(
        "permute-routed",
        {"x": rand(tokens, 128).bfloat16(), "p": routing},
        reference,
        target,
        relative=0.01,
    )


def cases(seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    for cap in (None, 8.0):
        yield situ_case(rand, cap)
    for heads, pad in ((8, 0), (8, 16)):
        yield sparse_case(rand, heads, pad)
    for heads, pad in ((4, 16), (65, 0)):
        yield kl_case(rand, heads, pad)
    for ratio, lengths in ((2, (5, 3)), (1, (5, 3)), (2, (5, 1))):
        yield compressed_case(rand, ratio, lengths)
    for dtype in (torch.bfloat16, torch.float32):
        yield partial_rope(rand, dtype)
    yield mhc_post(rand)
    yield residual_case(rand)
    yield block_case(rand)
    for width in (128, 512):
        yield pool_case(rand, width)
    for ratio in (1, 4):
        yield compressed_kl_case(rand, ratio)
    for dilation, length in ((2, 65), (4, 64), (8, 5)):
        yield dilated_case(rand, dilation, length)
    for flag in (False, True):
        yield rotary_case(rand, flag)
        yield gate_case(rand, flag)
    yield routed_case(rand)
