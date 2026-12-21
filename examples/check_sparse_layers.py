# SPDX-License-Identifier: BSD-3-Clause
"""Use TorchTitan main's real sparse selection and attention cores without Ascend overrides."""

import argparse
import json
import sys
import traceback
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps

BF = torch.bfloat16


def metadata(device, ratio):
    from torchtitan.models.deepseek_v4.attention import DeepSeekV4CompressedSparseAttentionMetadata
    from torchtitan.models.deepseek_v4.compressor import compressed_cu_seqlens

    cu = torch.tensor([0, 23, 23, 52], device=device, dtype=torch.int32)
    return DeepSeekV4CompressedSparseAttentionMetadata(
        cu_seq_q=cu,
        cu_seq_k=cu,
        max_q=29,
        max_k=29,
        cu_seq_compressed=compressed_cu_seqlens(cu, ratio),
        group_start=cu.new_empty(0),
        group_first=cu.new_empty(0, dtype=torch.bool),
    )


def projections(t, s, h, d, device, dtype):
    # Positive, distinct scores: activation ties cannot account for a mismatch.
    q = torch.zeros(t, h, d, device=device, dtype=dtype)
    k = torch.zeros(s, d, device=device, dtype=dtype)
    q[:, :, 0] = 1
    k[:, 0] = torch.arange(1, s + 1, device=device).to(dtype)
    return q, k, q.new_ones(t, h)


def qsa(impl, device, dtype, x):
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.qwen3_8_flash_next import build_model_config
    from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexMetadata

    model = build_model_config("debugmodel", seq_len=64, parallelism=ParallelismConfig())
    config = model.layers[3].attention
    select = replace(config.indexer, indexer_impl=impl).build().to(device).eval()
    core = (
        replace(config.inner_attention, indexer_loss=None, gather_attn_impl=impl)
        .build()
        .to(device)
        .eval()
    )
    positions = torch.cat([torch.arange(23), torch.arange(29)]).to(device)
    meta = QSAIndexMetadata.from_inputs(positions, padding_mask_T=None, compress_ratio=4)
    q, k, _ = projections(52, 13, 4, 64, device, dtype)

    def run():
        blocks = select._select_blocks(q, k, meta, num_selected=3)
        slots = meta.block_indices_GR[blocks.clamp_min(0)].masked_fill(
            (blocks < 0).unsqueeze(-1), -1
        )
        ids = torch.cat([slots.flatten(-2), meta.tail_indices_TR], -1).int()
        return core(
            x["q"],
            x["k"],
            x["v"],
            selected_indices_TJ=ids,
            scores_TB=q.new_empty((52, 0)),
            scale=x["q"].size(-1) ** -0.5,
        ), ids

    return run


def csa(impl, device, dtype, x):
    from torchtitan.models.deepseek_v4.attention import CompressedSparseAttention
    from torchtitan.models.deepseek_v4.compressor import InnerIndexer

    meta = metadata(device, 4)
    select = InnerIndexer.Config(ratio=4, topk=3, impl=impl).build().to(device)
    core = (
        CompressedSparseAttention.Config(
            window_size=5, compress_ratio=4, softmax_scale=0.0625, gather_attn_impl=impl
        )
        .build()
        .to(device)
    )
    args = projections(52, 12, 8, 128, device, dtype)

    def run():
        ids, scores = select(*args, attention_metadata=meta, return_scores=False)
        out = core(
            x["q"], x["local"], x["compressed"], ids, scores, x["sink"], attention_metadata=meta
        )
        return out, ids.sort(-1).values

    return run


def kimi(impl, device, dtype, x):
    from torchtitan.models.deepseek_v4.compressor import InnerIndexer
    from torchtitan.models.kimi_k3.dsa import AbsorbedKVProjection, KimiSparseAttention

    meta = metadata(device, 1)
    core = (
        KimiSparseAttention.Config(
            wkv_b=AbsorbedKVProjection.Config(
                kv_lora_rank=512, num_heads=8, qk_nope_head_dim=64, v_head_dim=64
            ),
            inner_indexer=InnerIndexer.Config(ratio=1, topk=9, impl=impl),
            impl=impl,
        )
        .build()
        .to(device=device, dtype=dtype)
    )
    with torch.no_grad():
        core.wkv_b.weight.copy_(x["w"])
    x["w"] = core.wkv_b.weight
    a, b, c = projections(52, 52, 8, 128, device, dtype)

    def run():
        out = core(
            x["q"],
            x["latent"],
            x["rope"],
            idx_q_TIE=a,
            idx_k_TE=b,
            idx_w_TI=c,
            attention_metadata=meta,
            scale=0.0625,
        )
        return out, None

    return run


def data(kind):
    def rand(*shape):
        return torch.randn(*shape).to(BF)

    if kind in ("qsa", "qsa_gqa"):
        h, d = (4, 64) if kind == "qsa" else (24, 256)
        return {"q": rand(52, h, d), "k": rand(52, 2, d), "v": rand(52, 2, d)}
    if kind == "csa":
        return {
            "q": rand(52, 8, 512),
            "local": rand(52, 512),
            "compressed": rand(12, 512),
            "sink": torch.randn(8),
        }
    return {
        "q": rand(52, 8, 128),
        "latent": rand(52, 512),
        "rope": rand(52, 64),
        "w": (rand(8 * 128, 512) / 16).contiguous(),
    }


def evaluate(kind, seed, record, reference_only, iterations):
    torch.manual_seed(seed)
    xs = data(kind)
    dim = 64 if kind == "kimi" else xs["q"].size(-1)
    dy = torch.randn(52, xs["q"].size(1), dim).to(BF)
    record["input_sha256"] = input_digest({**xs, "dy": dy})

    def make(impl, device, dtype):
        x = {
            k: v.to(device=device, dtype=dtype if v.dtype == BF else None)
            .detach()
            .requires_grad_()
            for k, v in xs.items()
        }
        fn = {"kimi": kimi, "csa": csa, "qsa": qsa, "qsa_gqa": qsa}[kind](impl, device, dtype, x)
        grad = dy.to(device=device, dtype=dtype)

        def run():
            out, idx = fn()
            gradients = torch.autograd.grad(out, tuple(x.values()), grad)
            return idx, {"out": out.detach(), **dict(zip(x, gradients, strict=True))}

        return run

    reference_idx, expected = make("reference", "cpu", torch.float32)()
    fn = make("reference", "cpu", BF) if reference_only else make("fused", "npu", BF)
    actual_idx, observed = fn()
    if reference_idx is not None:
        torch.testing.assert_close(actual_idx.cpu(), reference_idx, rtol=0, atol=0)
    for label, target in expected.items():
        result = observed[label].cpu()
        assert result.shape == target.shape and torch.isfinite(result).all()
        diff = (result.double() - target.double()).abs()
        rel = float(diff.norm() / target.double().norm().clamp_min(1e-20))
        # Kimi projects before and after the BF16 gather. Charge a full BF16
        # epsilon per projection and one for the gather, plus a pointwise cap.
        budget = torch.finfo(BF).eps * (3 if kind == "kimi" else 1)
        peak = float(diff.max())
        record["metrics"][label] = {"max_abs": peak, "rel_l2": rel, "budget": budget}
        if rel > budget or peak > 3 * budget * float(target.abs().max()):
            raise AssertionError(f"{kind} {label} rel={rel:g} peak={peak:g}")
    if iterations and not reference_only:
        record["forward_backward"] = time_steps(fn, iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument(
        "--names",
        nargs="+",
        choices=["qsa", "qsa_gqa", "csa", "kimi"],
        default=["qsa", "qsa_gqa", "csa", "kimi"],
    )
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    doc = {"reference_only": args.reference_only, "cases": []}
    if not args.reference_only:
        import torch_npu  # noqa: F401

        if not torch.npu.get_device_name(0).startswith("Ascend950"):
            raise RuntimeError("expected Ascend950")
        doc.update(
            runtime=runtime(), plugin_sha256=plugin_digest(), plugin=version("attn-gym-ascend")
        )
    for seed in args.seeds:
        for name in args.names:
            record = {"name": name, "seed": seed, "passed": False, "metrics": {}}
            try:
                evaluate(name, seed, record, args.reference_only, args.iterations)
                assert "torchtitan_ascend" not in sys.modules
                record["passed"] = True
            except (
                AssertionError,
                RuntimeError,
                TypeError,
                ValueError,
                ImportError,
                AttributeError,
            ):
                record["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(record)
            print(name, seed, record["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(x["passed"] for x in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
