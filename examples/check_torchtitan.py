"""Check the two TorchTitan inner modules against a CPU recurrence on identical inputs.

Run in a fresh process after installing the patched attention-gym wheel, the plugin
and TorchTitan. --cpu-contract substitutes reference kernels *only* for dispatch
testing. The default NPU run does not install handlers or patch any functions.
"""

import argparse
import inspect
from itertools import pairwise

import torch
import torch.nn.functional as F


def inputs(kind, tokens, heads, key_heads=None):
    def rand(*shape, fp32=False):
        return (torch.randn(*shape) * 0.5).to(torch.float32 if fp32 else torch.bfloat16)

    channels = [(key_heads or heads) * 128] * 2 + [heads * 128]
    return [
        *(rand(tokens, dim) for dim in channels),
        rand(tokens, heads, 128) if kind == "kda" else rand(tokens, heads),
        rand(tokens, heads),
        *(rand(dim, 1, 4) for dim in channels),
        rand(heads, fp32=True),
        rand(heads, 128, fp32=True) if kind == "kda" else rand(heads, fp32=True),
    ]


def projected_qkv(xs, offsets):
    """Apply the CPU convolution and Q/K normalization at the model's BF16 boundaries."""

    def conv(x, weight):
        pieces = []
        for start, end in pairwise(offsets):
            if end == start:
                continue
            doc = F.pad(x[start:end].T.float(), (3, 0))
            result = F.conv1d(doc, weight.float(), groups=x.size(1))
            pieces.append(F.silu(result.T.to(x.dtype)))
        return torch.cat(pieces).unflatten(-1, (-1, 128))

    q, k, v = [conv(x, w) for x, w in zip(xs[:3], xs[5:8], strict=True)]

    def normalize(x):
        return (x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)).to(
            x.dtype
        )

    return normalize(q), normalize(k), v


def reference(kind, xs, offsets):
    # Accumulate the recurrent state in FP64 after the model's BF16 operations.
    q, k, v = projected_qkv(xs, offsets)
    raw, b = xs[3:5]
    a_log, bias = xs[8:]
    q, k = q.double(), k.double()
    if q.size(1) != v.size(1):
        repeats = v.size(1) // q.size(1)
        q = q.repeat_interleave(repeats, dim=1)
        k = k.repeat_interleave(repeats, dim=1)
    if kind == "kda":
        decay = -5 * torch.sigmoid(a_log.exp()[:, None] * (raw.float() + bias))
        beta = b.float().sigmoid()
    else:
        decay = (-a_log.exp() * F.softplus(raw.float() + bias)).unsqueeze(-1)
        beta = b.sigmoid()
    outputs = []
    for start, end in pairwise(offsets):
        state = q.new_zeros((q.size(1), 128, 128))
        for t in range(start, end):
            state = state * decay[t].double().exp().unsqueeze(1)
            residual = v[t].double() - (state @ k[t, :, :, None]).squeeze(-1)
            state = state + beta[t, :, None, None].double() * residual.unsqueeze(2) * k[
                t
            ].unsqueeze(1)
            outputs.append((state @ q[t, :, :, None]).squeeze(-1) / (128**0.5))
    return torch.stack(outputs).to(v.dtype)


def run_module(kind, xs, offsets, inner=None):
    from torchtitan.models.common.attention.attention import VarlenAttentionMetadata
    from torchtitan.models.common.attention.gdn import GDNKernel, InnerGDN
    from torchtitan.models.common.attention.kda import InnerKDA, KDAKernel
    from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata

    meta = None
    if offsets is not None:
        cu = torch.tensor(offsets, dtype=torch.int32, device=xs[0].device)
        max_len = max(end - start for start, end in pairwise(offsets))
        meta = LinearAttentionMetadata(
            varlen=VarlenAttentionMetadata(cu_seq_q=cu, cu_seq_k=cu, max_q=max_len, max_k=max_len),
            num_conv_history_tokens=3,
        )
    if kind == "kda":
        if inner is None:
            inner = InnerKDA.Config(
                head_dim=128, conv_kernel_size=4, kernel=KDAKernel.Config()
            ).build()
        return inner(*xs, attention_metadata=meta)
    if inner is None:
        inner = InnerGDN.Config(conv_kernel_size=4, kernel=GDNKernel.Config()).build()
    # TorchTitan 0.4.0 passes three projections; main packs them together.
    if "mixed_qkv_TC" in inspect.signature(inner.forward).parameters:
        xs = [torch.cat(xs[:3], dim=-1), *xs[3:]]
    return inner(*xs, key_head_dim=128, value_head_dim=128, attention_metadata=meta)


def check(case, packed, device, seed=42, *, inner=None):
    kind = case.split("-")[0]
    if case == "kda-split" and inner is None:
        from torchtitan.models.common.attention.kda import InnerKDA, KDAKernel

        inner = InnerKDA.Config(
            head_dim=128, conv_kernel_size=4, kernel=KDAKernel.Config(), concat_qkv=False
        ).build()
    torch.manual_seed(seed)
    tokens = 81
    offsets = [0, 7, 7, tokens] if packed else None
    data = inputs(kind, tokens, 4 if case == "gdn-grouped" else 2, key_heads=2)
    ref_inputs = [x.clone().requires_grad_() for x in data]
    candidate_inputs = [x.to(device).requires_grad_() for x in data]
    ref = reference(kind, ref_inputs, offsets or [0, tokens])
    output = run_module(kind, candidate_inputs, offsets, inner=inner)
    grad = torch.randn_like(ref)
    ref_grads = torch.autograd.grad(ref, ref_inputs, grad)
    grads = torch.autograd.grad(output, candidate_inputs, grad.to(device))
    names = ("output", "q", "k", "v", "gate", "beta", "wq", "wk", "wv", "A_log", "dt_bias")
    errors = []
    for name, result, expected in zip(names, (output, *grads), (ref, *ref_grads), strict=True):
        actual = result.detach().cpu()
        diff = (actual.float() - expected.float()).abs()
        rel = diff.norm() / expected.float().norm().clamp_min(1e-12)
        print(
            case,
            "packed" if packed else "dense",
            name,
            "max",
            diff.max().item(),
            "rel_l2",
            rel.item(),
        )
        try:
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        except AssertionError as exc:
            errors.append(f"{case} {name}: {exc}")
        if rel > 0.0625:
            errors.append(f"{case} {name} relative error exceeds 8 BF16 epsilons")
    if errors:
        raise AssertionError("\n".join(errors))


def cpu_contract():
    from unittest.mock import patch

    from attn_gym.backends import get_device_backend, register_device_backend
    from attn_gym.linear import causal_conv1d, chunk_gdn, chunk_kda

    from attn_gym_ascend import gdn, kda, primitives, short_conv

    def offsets_tensor(offsets):
        return torch.tensor(offsets, dtype=torch.int32) if offsets else None

    def conv(x, weight, offsets, activation):
        return causal_conv1d(
            x.unsqueeze(0),
            weight.T,
            activation=activation,
            cu_seqlens=offsets_tensor(offsets),
            impl="reference",
        ).squeeze(0)

    def kda_reference(q, k, v, g, beta, scale, offsets, chunk_size):
        assert chunk_size == 64
        return chunk_kda(
            q, k, v, g, beta, scale=scale, cu_seqlens=offsets_tensor(offsets), impl="reference"
        )[0]

    def gdn_reference(q, k, v, g, beta, scale, offsets, layout, normalize):
        assert layout == "BSND" and normalize is False
        return chunk_gdn(
            q, k, v, g, beta, scale=scale, cu_seqlens=offsets_tensor(offsets), impl="reference"
        )[0]

    for name in ("chunk_kda", "chunk_gdn", "l2norm", "gate_transform", "causal_conv1d"):
        register_device_backend(name, "cpu", get_device_backend(name, "npu"))
    for module in (gdn, kda, primitives, short_conv):
        patch.object(module, "require_a5", lambda device: None).start()
    patch.object(kda.AscendChunkKDA, "apply", kda_reference).start()
    patch.object(gdn.AscendChunkGDN, "apply", gdn_reference).start()
    patch.object(short_conv.AscendCausalConv1d, "apply", conv).start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-contract", action="store_true")
    parser.add_argument(
        "--kind", choices=("gdn", "gdn-grouped", "kda", "kda-split", "both"), default="both"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.cpu_contract:
        print("CPU dispatch with reference substitutes for native kernels")
        cpu_contract()
        device = "cpu"
    else:
        import torch_npu

        torch.npu.set_device(0)
        print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
        device = "npu"
    failures = []
    from torchtitan.models.common.attention.kda import InnerKDA

    families = ["gdn", "gdn-grouped", "kda"]
    if hasattr(InnerKDA.Config, "concat_qkv"):
        families.append("kda-split")
    for family in families if args.kind == "both" else (args.kind,):
        for packed in (False, True):
            try:
                check(family, packed, device, args.seed)
            except AssertionError as exc:
                failures.append(str(exc))
    if failures:
        raise AssertionError("\n".join(failures))
