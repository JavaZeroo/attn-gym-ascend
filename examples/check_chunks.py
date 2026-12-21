"""Compare registered GDN and KDA on A5 to the public CPU reference on stock main."""

import torch


def check(kind, packed, seed=2026):
    from attn_gym.backends import get_device_backend
    from attn_gym.linear import chunk_gdn, chunk_kda

    op = chunk_gdn if kind == "gdn" else chunk_kda
    handler = get_device_backend(f"chunk_{kind}", "npu")
    assert handler.__module__.startswith("attn_gym_ascend.")
    torch.manual_seed(seed)
    tokens, heads, width = 128, 2, 128
    value_heads = 4 if kind == "gdn" else heads
    shape = (1, tokens, heads, width)
    q, k = (torch.nn.functional.normalize(torch.randn(*shape), dim=-1) for _ in range(2))
    v = torch.randn(1, tokens, value_heads, width)
    gate_shape = v.shape[:-1] if kind == "gdn" else shape
    gate = -torch.rand(gate_shape) * 0.5
    beta = torch.randn(1, tokens, value_heads).sigmoid()
    ref_args = [x.bfloat16() for x in (q, k, v)] + [gate, beta]
    npu_args = [x.to("npu").requires_grad_() for x in ref_args]
    offsets = torch.tensor([0, 37, 37, tokens], dtype=torch.int32) if packed else None
    out, state = op(*npu_args, cu_seqlens=offsets.to("npu") if packed else None, impl="fused")
    assert state is None and out.device.type == "npu"
    ref, _ = op(*(t.requires_grad_() for t in ref_args), cu_seqlens=offsets, impl="reference")
    grad = torch.randn_like(ref)
    grads = torch.autograd.grad(out, npu_args, grad.to("npu"))
    expected = torch.autograd.grad(ref, ref_args, grad)
    for name, result, target in zip(
        ("out", "dq", "dk", "dv", "dg", "dbeta"), (out, *grads), (ref, *expected), strict=True
    ):
        actual = result.detach().cpu()
        diff = (actual.float() - target.detach().float()).abs()
        rel = diff.norm() / target.detach().float().norm().clamp_min(1e-12)
        print(
            kind,
            "packed" if packed else "dense",
            name,
            "max",
            diff.max().item(),
            "rel_l2",
            rel.item(),
        )
        torch.testing.assert_close(actual, target, atol=0.02, rtol=0.02)
        assert rel <= 0.0625, f"{kind} {name} relative error exceeds 8 BF16 epsilons"


def check_gdn_gate_gradients():
    """Check trainable gate parameters even when TorchTitan is not installed."""
    from attn_gym.linear import chunk_gdn
    from check_torchtitan import inputs, projected_qkv, reference

    # FLA-NPU #921 can survive tensor-level checks but bias the reductions
    # into A_log and dt_bias. Exercise the failing grouped case directly.
    torch.manual_seed(42)
    xs = inputs("gdn", tokens=81, heads=4, key_heads=2)
    xs[-2].requires_grad_()
    xs[-1].requires_grad_()
    offsets = [0, 81]
    ref = reference("gdn", xs, offsets)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, xs[-2:], grad)
    q, k, v = (x[None].to("npu") for x in projected_qkv(xs, offsets))
    raw, beta = (x[None].to("npu") for x in xs[3:5])
    a_log, bias = (x.detach().to("npu").requires_grad_() for x in xs[-2:])
    decay = -a_log.exp() * torch.nn.functional.softplus(raw.float() + bias)
    out, _ = chunk_gdn(q, k, v, decay, beta.sigmoid(), impl="fused")
    grads = torch.autograd.grad(out, (a_log, bias), grad[None].to("npu"))
    errors = []
    for name, result, target in zip(("A_log", "dt_bias"), grads, expected, strict=True):
        actual = result.cpu()
        diff = (actual - target).abs()
        rel = (diff.norm() / target.norm().clamp_min(1e-12)).item()
        print("gdn-grouped dense", name, "max", diff.max().item(), "rel_l2", rel)
        if not torch.allclose(actual, target, atol=0.02, rtol=0.02) or not rel <= 0.0625:
            errors.append(name)
    if errors:
        raise AssertionError(
            f"GDN gradient check failed for {errors}. Check the FP32 fix in FLA-NPU PR #923."
        )


if __name__ == "__main__":
    from importlib.metadata import version

    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    print("Attention Gym", version("attn-gym"), "plugin", version("attn-gym-ascend"))
    for kind in ("gdn", "kda"):
        for packed in (False, True):
            check(kind, packed)
    check_gdn_gate_gradients()
