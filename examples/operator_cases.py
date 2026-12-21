"""Deterministic CPU inputs shared by the correctness and timing runners."""

from dataclasses import dataclass
from itertools import cycle
from typing import Any

import torch
import torch.nn.functional as F

OPS = (
    "chunk_gdn",
    "chunk_kda",
    "l2norm",
    "gate_transform",
    "causal_conv1d",
    "lightning_indexer",
    "gather_attn",
)
CHUNKS = ("chunk_gdn", "chunk_kda")


@dataclass
class Case:
    name: str
    op: str
    tensors: dict[str, torch.Tensor]
    options: dict[str, Any]

    @property
    def tokens(self):
        first = next(iter(self.tensors.values()))
        return first.size(2 if self.op == "gather_attn" else 1)

    def prepare(self, device, *, reference=False, rotate_offsets=False):
        """Move all data before a timing window. Keep shared Q/K offsets shared."""
        from attn_gym import linear, sparse

        api = sparse if self.op in ("lightning_indexer", "gather_attn") else linear
        if not reference:
            from attn_gym.backends import get_device_backend

            backend = get_device_backend(self.op, "npu")
            if backend is None or not backend.__module__.startswith("attn_gym_ascend."):
                raise RuntimeError(f"{self.op}: missing attn-gym-ascend registration")
        # The CPU reference uses torch.rsqrt below. Resolving the stock
        # Attention Gym symbol would import its optional Triton backend.
        function = None if reference and self.op == "l2norm" else getattr(api, self.op)
        grad = self.op != "lightning_indexer"

        def move(x):
            if reference and self.op == "gather_attn" and x.is_floating_point():
                x = x.float()
            return x.detach().to(device)

        xs = tuple(move(x).requires_grad_(grad) for x in self.tensors.values())
        kw = self.options.copy()
        if "cu_seqlens" in kw:
            kw["cu_seqlens"] = move(kw["cu_seqlens"])
        offsets = None
        if rotate_offsets and "cu_seqlens" in kw:
            # Allocate both before timing. Force a metadata miss without charging
            # tensor construction or data transfers to the attention backend.
            cu = kw["cu_seqlens"]
            offsets = cycle((cu, cu.clone()))
        if self.op == "lightning_indexer":
            kw["cu_seqlens_k"] = kw.get("cu_seqlens")
        if self.op == "gather_attn":
            q, kv, sink = xs
            kw["attention_sink"] = sink
            kw["return_aux"] = sparse.AuxRequest(lse=True)
            if "cu_seqlens" in kw:
                kw["cu_seqlens_k"] = torch.zeros_like(kw["cu_seqlens"])
            args = (q, kv, kv[:, :, :0], q.new_empty((1, self.tokens, 0), dtype=torch.int32))
        else:
            args = xs
        if self.op != "l2norm":
            kw["impl"] = "reference" if reference else "fused"

        def forward():
            if offsets is not None:
                kw["cu_seqlens"] = next(offsets)
                if self.op == "lightning_indexer":
                    kw["cu_seqlens_k"] = kw["cu_seqlens"]
            if self.op == "l2norm" and reference:
                x = xs[0].double()
                y = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + kw["eps"])
                return y.to(xs[0].dtype), None
            result = function(*args, **kw)
            if self.op.startswith("chunk_"):
                output, state = result
                if state is not None:
                    raise AssertionError("unexpected recurrent state")
                return output, None
            if self.op == "gather_attn":
                output, aux = result
                return output, aux.lse
            return result, None

        return forward, xs


def _packed(offsets):
    if offsets is None:
        return {}
    return {"cu_seqlens": torch.tensor(offsets, dtype=torch.int32)}


def chunk_case(op, n, h, cu, rng):
    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=rng) * 0.35).to(dtype)

    gdn = op == "chunk_gdn"
    kh = h // 2 if gdn and h >= 4 and cu else h
    q, k = (F.normalize(rand(1, n, kh, 128).float(), dim=-1).bfloat16() for _ in range(2))
    v = rand(1, n, h, 128)
    gate = -torch.rand((1, n, h) if gdn else v.shape, generator=rng) * 0.5
    beta = rand(1, n, h, dtype=torch.float32).sigmoid()
    if n == 66:
        gate.zero_()
        beta[:, ::2] = 0
    if n == 321:
        gate.mul_(10)  # Entire [-5, 0] range, including strong decay.
        beta[:, ::2] = 1
    if gdn and n % 2:
        beta = beta.bfloat16()
    kw = _packed(cu)
    if n == 127:
        kw["scale"] = 0.125
    return Case(f"{op}-t{n}", op, {"q": q, "k": k, "v": v, "gate": gate, "beta": beta}, kw)


def long_context_cases(op, seed):
    """Increase the number of chunks while bounding the reference's activation size."""
    if op not in CHUNKS:
        raise ValueError("long context cases require a chunk operator")
    rng = torch.Generator().manual_seed(seed)
    for n, heads, cu in (
        (8192, 8, None),
        (8193, 8, [0, 73, 3020, 3020, 7500, 8193]),
        (16384, 4, [0, 1, 64, 129, 129, 16255, 16384]),
        (32768, 2, None),
        (65536, 1, [0, 0, 65, 65535, 65536]),
    ):
        yield chunk_case(op, n, heads, cu, rng)


def cases(op, seed, *, timing=False, extended=False):
    """Keep each operator reproducible when run alone or as part of the matrix."""
    if timing and extended:
        raise ValueError("the long reference suite is separate from performance cases")
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=rng) * 0.35).to(dtype)

    packed = [0, 1, 63, 63, 128, 257]
    long_pack = [0, 31, 256, 256, 769, 1024]
    if op in CHUNKS:
        sizes = (
            [(1024, 8, long_pack), (4096, 16, None)]
            if timing
            else [
                (1, 2, None),
                (63, 4, None),
                (64, 2, [0, 0, 64]),
                (65, 4, [0, 1, 1, 65]),
                (127, 2, [0, 63, 127]),
                (128, 8, None),
                (129, 4, [0, 64, 129, 129]),
                (257, 8, packed),
                (513, 4, [0, 129, 257, 513]),
            ]
        )
        if extended:
            sizes.extend(
                [
                    (66, 4, [0, 63, 63, 64, 65, 66]),
                    (321, 4, [0, 0, 65, 194, 321]),
                    (1024, 8, long_pack),
                    (4096, 2, None),
                ]
            )
        for n, h, cu in sizes:
            yield chunk_case(op, n, h, cu, rng)
    elif op == "l2norm":
        sizes = [(128, 2), (1024, 8), (4096, 16)] if timing else [(65, 4)]
        for n, h in sizes:
            x = rand(1, n, h, 128)
            yield Case(f"l2norm-t{n}", op, {"x": x}, {"eps": 1e-6})
        if not timing:
            for mag in (0.0, 1e-6, 1e-4, 50.0):
                x = (rand(1, 4, 257, 128) * mag).transpose(1, 2)
                yield Case(
                    f"l2norm-strided-{mag}", op, {"x": x}, dict(eps=1e-6, **_packed(packed))
                )
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                x = rand(2, 37, 3, 64, dtype=dtype)
                yield Case(f"l2norm-d64-{dtype}", op, {"x": x}, {"eps": 0.02})
            if extended:
                x = rand(2, 1024, 8, 128)
                yield Case("l2norm-batch2", op, {"x": x}, {"eps": 1e-6})
                yield Case("l2norm-alt-eps", op, {"x": x}, {"eps": 1e-4})
    elif op == "gate_transform":
        for kind, dims in (("bounded", (128,)), ("softplus", ())):
            n, h = (1024, 8) if timing else (129, 4)
            for dtype in [torch.bfloat16] if timing else [torch.bfloat16, torch.float32]:
                raw = rand(1, n, h, *dims, dtype=dtype)
                a = rand(h, dtype=torch.float32)
                bias = rand(h, *dims, dtype=torch.float32)
                kw = {"kind": kind, "lower_bound": -5.0 if kind == "bounded" else None}
                yield Case(
                    f"gate-{kind}-{dtype}", op, {"raw": raw, "A_log": a, "dt_bias": bias}, kw
                )
        if extended:
            # Also exercise the other rank for each transform and saturated inputs.
            for kind, dims in (("bounded", ()), ("softplus", (64,))):
                raw = rand(2, 4, 65, *dims, dtype=torch.float16).transpose(1, 2)
                raw[:, 0] = -40
                raw[:, -1] = 40
                a = rand(4, dtype=torch.float32)
                bias = rand(4, *dims, dtype=torch.float32)
                yield Case(
                    f"gate-{kind}-saturation",
                    op,
                    {"raw": raw, "A_log": a, "dt_bias": bias},
                    {
                        "kind": kind,
                        "lower_bound": -3.0 if kind == "bounded" else None,
                        "fastmath": False,
                    },
                )
    elif op == "causal_conv1d":
        sizes = (
            [(128, 256, None), (1024, 1024, long_pack), (4096, 2048, None)]
            if timing
            else [
                (1, 256, None),
                (65, 512, [0, 1, 1, 3, 65]),
                (257, 1024, packed),
            ]
        )
        if extended:
            sizes.extend([(1024, 1024, long_pack), (4096, 256, None)])
        for n, channels, cu in sizes:
            x = rand(1, n, channels)
            weight = rand(4, channels).T
            if extended and n == 1024:
                x = rand(1, n, 3 * channels)[:, :, channels : 2 * channels]
                weight = weight.contiguous()
            for activation in ["silu"] if timing else [None, "silu"]:
                yield Case(
                    f"conv-t{n}-{activation}",
                    op,
                    {"x": x, "weight": weight},
                    dict(activation=activation, **_packed(cu)),
                )
    elif op == "lightning_indexer":
        sizes = (
            [(1024, 32, 64, long_pack), (4096, 32, 2048, None)]
            if timing
            else [
                (64, 8, 0, None),
                (128, 16, 16, [0, 0, 32, 32, 119]),
                (129, 24, 64, [0, 63, 129]),
                (65, 32, 2048, [0, 0, 0]),
                (129, 64, 32, None),
                (255, 32, 3072, [0, 127, 255]),
            ]
        )
        if extended:
            sizes.extend([(191, 16, 8, [0, 1, 63, 63, 189]), (241, 32, 128, [0, 47, 241])])
        for n, h, k, cu in sizes:
            dtype = torch.float16 if h in (16, 64) else torch.bfloat16
            q, key, w = (
                rand(1, n, h, 128, dtype=dtype),
                rand(1, n, 128, dtype=dtype),
                rand(1, n, h, dtype=dtype),
            )
            if not timing:
                # Exactly representable, distinct scores avoid ambiguous ties at top-k.
                q.fill_(1)
                key.zero_()
                key[0, :, 0] = (
                    torch.randperm(n, generator=rng) if n in (191, 241) else torch.arange(n)
                )
                w.fill_(1)
            yield Case(
                f"indexer-h{h}-k{k}",
                op,
                {"q": q, "k": key, "weights": w},
                dict(topk=k, causal=True, **_packed(cu)),
            )
    elif op == "gather_attn":
        sizes = (
            [(256, 8, 128, None), (2048, 64, 128, [0, 1024, 2048])]
            if timing
            else [
                (65, 8, 1, None),
                (129, 8, 32, [0, 1, 1, 129]),
                (257, 64, 128, packed),
            ]
        )
        if extended:
            sizes.append((513, 16, 64, [0, 63, 63, 128, 129, 513]))
        for n, h, window, cu in sizes:
            q = rand(1, n, h, 512).transpose(1, 2)
            kv = rand(1, 1, n, 512)
            sink = rand(h, dtype=torch.float32)
            yield Case(
                f"swa-h{h}-t{n}-w{window}",
                op,
                {"q": q, "kv": kv, "sink": sink},
                dict(sliding_window_size=window, **_packed(cu)),
            )
    else:
        raise ValueError(f"unknown operator {op}")
