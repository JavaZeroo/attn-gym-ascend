"""Exercise the upstream Qwen3.5 and Kimi K3 text decoders with a small vocabulary.

Keep the six GDN blocks of Qwen3.5, or the first three KDA blocks of
Kimi K3 with dense feed-forwards. Qwen --hybrid includes the two full
attention blocks via PyTorch varlen or FlexAttention.
"""

import argparse
import json
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import torch


def build_model(family, hybrid, split_kda, seq_len=128, *, vocab_size=512):
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.attention.gdn import GDN

    if family == "qwen":
        from torchtitan.models.qwen3_5.flavors import build_model_config
    else:
        from torchtitan.models.kimi_k3.flavors import build_model_config

    config = build_model_config(
        "debugmodel",
        seq_len=seq_len,
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        attn_backend=hybrid or "varlen",
    )
    if family == "qwen":
        linear = [layer for layer in config.layers if isinstance(layer.attention, GDN.Config)]
        assert len(linear) == 6
        layers = config.layers if hybrid else linear
    else:
        # Keep the consecutive KDA prefix. Use the first block's dense FFN
        # configuration in this test to isolate the attention path from MoE.
        layers = [
            replace(layer, feed_forward=config.layers[0].feed_forward)
            for layer in config.layers[:3]
        ]
    config = replace(
        config,
        vocab_size=vocab_size,
        tok_embeddings=replace(config.tok_embeddings, num_embeddings=vocab_size),
        lm_head=replace(config.lm_head, out_features=vocab_size),
        layers=layers,
        **({"vision_encoder": None} if hasattr(config, "vision_encoder") else {}),
    )
    if split_kda:
        for layer in config.layers:
            layer.attention.inner_attention.concat_qkv = False
    model = config.build()
    model.init_states()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv1d)):
            module.bfloat16()
    return model


def run(device, family, hybrid, split_kda, *, seq_len=128, steps=3, warmup=0, output=None):
    from benchmark_operators import input_digest, memory_delta, runtime
    from torchtitan.models.common.attention.attention import (
        FlexInnerAttention,
        VarlenAttentionMetadata,
        VarlenInnerAttention,
    )
    from torchtitan.models.common.attention.gdn import InnerGDN
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.linear_attention import (
        LinearAttentionMetadata,
    )

    torch.manual_seed(2026)
    model = build_model(family, hybrid, split_kda, seq_len)
    if output:
        weights = input_digest(model.state_dict())
    model = model.to(device).train()
    print(family, "blocks", len(model.layers), "hybrid", hybrid, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    ids = torch.randint(0, 512, (seq_len,)).to(device)
    labels = torch.randint(0, 512, (seq_len,)).to(device)
    split = max(1, 37 * seq_len // 128)
    longest = max(split, seq_len - split)
    positions = torch.cat((torch.arange(split), torch.arange(seq_len - split))).to(device)
    offsets = torch.tensor([0, split, split, seq_len], dtype=torch.int32, device=device)
    metadata = {}
    if hybrid == "flex":
        metadata[FlexInnerAttention] = FlexInnerAttention.Config().build_attention_metadata(
            positions
        )
    gates = [p for name, p in model.named_parameters() if name.endswith(".A_log")]
    assert len(gates) == (6 if family == "qwen" else 3)
    initial = [p.detach().clone() for p in gates]
    if output:
        report = {
            "family": family,
            "hybrid": hybrid,
            "split_kda": split_kda,
            "seq_len": seq_len,
            "warmup": warmup,
            "weights": weights,
            "batch": input_digest(
                {"ids": ids, "labels": labels, "positions": positions, "cu": offsets}
            ),
            "plugin": version("attn-gym-ascend"),
            "runtime": runtime(),
            "steps": [],
        }
    for step in range(warmup + steps):
        # Each batch has its own boundaries, shared only within this step.
        cu = offsets.clone()
        varlen = VarlenAttentionMetadata(cu_seq_q=cu, cu_seq_k=cu, max_q=longest, max_k=longest)
        metadata[VarlenInnerAttention] = varlen
        metadata[InnerGDN if family == "qwen" else InnerKDA] = LinearAttentionMetadata(
            varlen=varlen, num_conv_history_tokens=3
        )
        if output:
            torch.npu.synchronize()
            if step == warmup:
                torch.npu.reset_peak_memory_stats()
                before = torch.npu.memory_stats()
            start = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        logits = model(ids, positions=positions, attention_metadata=metadata)
        assert logits.shape == (seq_len, 512)
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        loss.backward()
        opt.step()
        if output:
            torch.npu.synchronize()
            duration_ms = (time.perf_counter_ns() - start) * 1e-6
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None for g in grads)
        norms = torch.stack([g.float().norm() for g in grads])
        assert bool(torch.isfinite(norms).all()) and bool(torch.isfinite(loss))
        grad_norm = norms.norm().item()
        if output:
            report["steps"].append(
                {
                    "step": step + 1,
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "ms": duration_ms,
                    "warmup": step < warmup,
                }
            )
        print(
            f"step={step + 1} loss={loss.item():.7f} "
            f"grad_norm={grad_norm:.6f} gradients={len(grads)}",
            flush=True,
        )
        del grads, norms, loss, logits
    assert all(not torch.equal(p, before) for p, before in zip(gates, initial, strict=True))
    print("gates updated", len(gates))
    if output:
        report["memory"] = memory_delta(before, torch.npu.memory_stats())
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-contract", action="store_true")
    parser.add_argument("--hybrid", choices=["varlen", "flex"])
    parser.add_argument("--family", choices=["qwen", "kimi"], default="qwen")
    parser.add_argument("--split-kda", action="store_true")
    parser.add_argument("--steps", type=int, default=3, help="updates after optional warmup")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument(
        "--output", type=Path, help="record per-step NPU timing and training metrics"
    )
    args = parser.parse_args()
    if args.split_kda and args.family != "kimi":
        parser.error("--split-kda requires --family kimi")
    if args.hybrid and args.family != "qwen":
        parser.error("--hybrid requires --family qwen")
    if args.steps < 1 or args.warmup < 0 or args.seq_len < 2:
        parser.error("expected steps >= 1, warmup >= 0, seq-len >= 2")
    options = {
        "steps": args.steps,
        "warmup": args.warmup,
        "seq_len": args.seq_len,
        "output": args.output,
    }
    if args.cpu_contract:
        if args.output:
            parser.error("NPU timings require actual NPU execution")
        from check_torchtitan import cpu_contract

        cpu_contract()
        run("cpu", args.family, args.hybrid, args.split_kda, **options)
    else:
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        run("npu", args.family, args.hybrid, args.split_kda, **options)
