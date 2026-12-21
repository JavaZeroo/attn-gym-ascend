"""Three eager AdamW updates of the full upstream GDN and KDA layers.

This uses the TorchTitan Qwen3.5 and Kimi K3 layer factories. The CPU
mode only exercises the wiring and supplies reference substitutes for kernels.
"""

import argparse

import torch
from check_torchtitan import cpu_contract


def make_layer(family):
    if family == "gdn":
        from torchtitan.models.qwen3_5 import flavors

        # TorchTitan made this factory public after 0.4.0.
        factory = getattr(flavors, "make_qwen35_deltanet_config", None)
        if factory is None:
            factory = flavors._qwen35_deltanet_config
        config = factory(
            dim=256,
            n_key_heads=2,
            n_value_heads=4,
            key_head_dim=128,
            value_head_dim=128,
            layer_id=0,
            enable_sp=False,
        )
    else:
        from torchtitan.models.kimi_k3.flavors import _kda_config

        config = _kda_config(
            dim=256, num_heads=2, head_dim=128, conv_kernel_size=4, enable_sp=False
        )
        if family == "kda-split":
            config.inner_attention.concat_qkv = False
    layer = config.build().to(dtype=torch.bfloat16)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(0.0, 0.02)
        layer.A_log = torch.nn.Parameter(torch.empty(config.n_heads).uniform_(1, 4).log_())
        layer.dt_bias = torch.nn.Parameter(torch.zeros_like(layer.dt_bias, dtype=torch.float32))
        norm = layer.norm if family == "gdn" else layer.output_norm
        norm.weight.fill_(1.0)
        if family == "gdn":
            norm.float()
    return layer.train()


def run(family, device):
    from torchtitan.models.common.attention.attention import VarlenAttentionMetadata
    from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata

    torch.manual_seed(2026)
    layer = make_layer(family).to(device)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3, foreach=False)
    offsets = torch.tensor([0, 37, 37, 128], dtype=torch.int32, device=device)
    metadata = LinearAttentionMetadata(
        varlen=VarlenAttentionMetadata(cu_seq_q=offsets, cu_seq_k=offsets, max_q=91, max_k=91),
        num_conv_history_tokens=3,
    )
    x = torch.randn(128, 256, dtype=torch.bfloat16).to(device).requires_grad_()
    target = torch.randn(128, 256).to(device)
    initial = layer.A_log.detach().clone()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        x.grad = None
        output = layer(x, attention_metadata=None if step == 0 else metadata)
        assert output.shape == x.shape
        loss = (output.float() - target).square().mean()
        loss.backward()
        gradients = [x.grad, *(p.grad for p in layer.parameters())]
        assert all(g is not None for g in gradients)
        norms = torch.stack([g.float().norm() for g in gradients])
        assert bool(torch.isfinite(norms).all()) and bool(torch.isfinite(loss))
        opt.step()
        print(
            f"{family} step={step + 1} loss={loss.item():.7f} grad_norm={norms.norm().item():.6f}"
        )
    assert not torch.equal(layer.A_log.detach(), initial)
    assert all(bool(torch.isfinite(p).all()) for p in layer.parameters())
    print(f"{family} updated {len(gradients) - 1} parameter tensors with finite gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-contract", action="store_true")
    args = parser.parse_args()
    if args.cpu_contract:
        cpu_contract()
        device = "cpu"
    else:
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        device = "npu"
    from torchtitan.models.common.attention.kda import InnerKDA

    for family in ("gdn", "kda"):
        run(family, device)
    if hasattr(InnerKDA.Config, "concat_qkv"):
        run("kda-split", device)
