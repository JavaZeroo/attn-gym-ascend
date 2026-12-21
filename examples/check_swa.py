"""Compare TorchTitan's sliding-window layer, public gather_attn and CPU FP32."""

import inspect
from itertools import pairwise

import torch


def inputs(heads, offsets):
    torch.manual_seed(7)
    tokens = offsets[-1]
    return (
        torch.randn(tokens, heads, 512).bfloat16(),
        torch.randn(tokens, 512).bfloat16(),
        torch.randn(heads) * 0.1,
    )


def gather(xs, cu, impl):
    from attn_gym.sparse import AuxRequest, gather_attn

    q, kv, sink = xs
    out, aux = gather_attn(
        q.transpose(0, 1)[None],
        kv[None, None],
        kv.new_empty((1, 1, 0, 512)),
        cu.new_empty((1, q.size(0), 0)),
        attention_sink=sink,
        sliding_window_size=128,
        cu_seqlens=cu,
        cu_seqlens_k=torch.zeros_like(cu),
        impl=impl,
        return_aux=AuxRequest(lse=True),
    )
    return out[0].transpose(0, 1), aux.lse


def make_layer():
    from torchtitan.models.deepseek_v4.attention import SlidingWindowAttention

    config = SlidingWindowAttention.Config
    kwargs = {"index_topk": 0} if "index_topk" in inspect.signature(config).parameters else {}
    return config(
        window_size=128,
        compress_ratio=0,
        softmax_scale=512**-0.5,
        gather_attn_impl="fused",
        **kwargs,
    ).build()


def metadata(cu, offsets):
    from torchtitan.models.common.attention import VarlenAttentionMetadata
    from torchtitan.models.deepseek_v4 import attention

    size = max(b - a for a, b in pairwise(offsets))
    common = {"cu_seq_q": cu, "cu_seq_k": cu, "max_q": size, "max_k": size}
    if hasattr(attention, "DeepSeekV4CompressedSparseAttentionMetadata"):
        return attention.DeepSeekV4CompressedSparseAttentionMetadata(
            **common,
            cu_seq_compressed=torch.zeros_like(cu),
            group_start=cu.new_empty(0),
            group_first=cu.new_empty(0, dtype=torch.bool),
        )
    return VarlenAttentionMetadata(**common)


def check(heads, offsets):
    data = inputs(heads, offsets)
    original = [x.float().requires_grad_() for x in data]
    xs = [x.to("npu").requires_grad_() for x in data]
    cu_cpu = torch.tensor(offsets, dtype=torch.int32)
    cu = cu_cpu.to("npu")
    layer = make_layer().to("npu")
    print("SWA", heads, offsets, flush=True)
    out = layer(*xs, attention_metadata=metadata(cu, offsets))
    assert out.device.type == "npu"
    direct, lse = gather(xs, cu, "fused")
    assert lse.dtype == torch.float32 and not lse.requires_grad
    torch.testing.assert_close(out, direct, atol=0, rtol=0)
    ref, expected_lse = gather(original, cu_cpu, "reference")
    grad = torch.randn_like(ref).bfloat16()
    grads = torch.autograd.grad(out, xs, grad.to("npu"))
    targets = torch.autograd.grad(ref, original, grad.float())
    for name, result, target in zip(
        ("out", "dq", "dkv", "dsink", "lse"),
        (out, *grads, lse),
        (ref, *targets, expected_lse),
        strict=True,
    ):
        actual = result.detach().float().cpu()
        diff = (actual - target.detach()).abs()
        rel = diff.norm() / target.detach().norm().clamp_min(1e-12)
        print(name, "max", diff.max().item(), "rel_l2", rel.item())
        atol = {"out": 0.02, "dsink": 0.005, "lse": 0.0001}.get(name, 0.25)
        torch.testing.assert_close(actual, target, atol=atol, rtol=0.02)
        assert rel <= 0.0625


if __name__ == "__main__":
    import torch_npu  # noqa: F401
    from attn_gym.backends import get_device_backend

    torch.npu.set_device(0)
    handler = get_device_backend("gather_attn", "npu")
    assert handler and handler.__module__.startswith("attn_gym_ascend.")
    check(8, [0, 256])
    check(64, [0, 37, 37, 256])
    check(64, [0, 1024, 2048])
