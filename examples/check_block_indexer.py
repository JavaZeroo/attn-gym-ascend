# SPDX-License-Identifier: BSD-3-Clause
"""A5 complete-block Top-K checks with per-document FP64 score bounds."""

import argparse
import json
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from attn_gym.sparse import lightning_indexer
from attn_gym.testing.indexer import assert_indexer_selection
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps

# lengths, compression, heads, width, topk, inactive tokens, dense batch
CASES = {
    "qsa": ([73, 0, 27, 4], 4, 4, 64, 8, 11, 1),
    "qsa_small": ([7, 0, 19], 4, 2, 64, 4, 12, 1),
    "qsa_padding": ([63, 35], 4, 4, 128, 32, 70, 1),
    "kimi": ([39, 15, 5], 1, 8, 128, 8, 4, 1),
    "deepseek": ([79, 34], 2, 8, 128, 16, 0, 1),
    "three": ([21, 0, 6], 3, 4, 64, 5, 4, 1),
    "eight": ([129, 44], 8, 4, 64, 12, 0, 1),
    "long": ([2060], 4, 4, 128, 64, 0, 1),
    "ragged_batch": ([21, 39], 4, 8, 128, 4, 8192, 1),
    "dense": ([67], 4, 8, 128, 9, 0, 2),
    "fp16": ([53, 7], 4, 4, 64, 9, 1, 1),
    "ties": ([213, 34], 4, 4, 64, 4, 0, 1),
    "no_keys": ([0, 2, 1], 4, 4, 64, 9, 0, 1),
    "no_slots": ([63], 4, 8, 128, 0, 3, 1),
}


def check(name, seed, reference_only, iterations):
    torch.manual_seed(seed)
    sizes, r, h, d, topk, pad, b = CASES[name]
    spans = [n // r for n in sizes]
    t, s = sum(sizes) + pad, sum(spans) + pad // r
    dtype = torch.float16 if name == "fp16" else torch.bfloat16
    q, k, w = [torch.randn(shape).to(dtype) for shape in ((b, t, h, d), (b, s, d), (b, t, h))]
    if name == "ties":
        k.zero_()
    cu = {}
    if b == 1:
        for key, lens in (("cu_seqlens", sizes), ("cu_seqlens_k", spans)):
            # As in QSAIndexMetadata, reserve one potential document per query.
            cap = max(t, len(lens))
            cu[key] = torch.tensor([0, *lens, *([0] * (cap - len(lens)))]).cumsum(0).int()
    device = "cpu" if reference_only else "npu"
    args = [z.to(device) for z in (q, k, w)]
    kwargs = {key: x.to(device) for key, x in cu.items()}

    def run():
        return lightning_indexer(
            *args,
            topk,
            causal=True,
            compress_ratio=r,
            impl="reference" if reference_only else "fused",
            **kwargs,
        )

    out = run()
    assert out.is_contiguous() and out.shape == (b, t, topk)
    assert out.dtype == torch.int32 and not out.requires_grad
    ids = out.cpu()
    i = j = 0
    for n, z in zip(sizes, spans, strict=True):
        if n:
            assert_indexer_selection(
                ids[:, i : i + n].contiguous(),
                q[:, i : i + n],
                k[:, j : j + z],
                w[:, i : i + n],
                topk,
                True,
                r,
            )
        i += n
        j += z
    assert (ids[:, i:] == -1).all()
    times = time_steps(run, iterations) if iterations and not reference_only else None
    return {
        "input_sha256": input_digest({"q": q, "k": k, "w": w, **cu}),
        "valid_indices": int((ids >= 0).sum()),
        "timing": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument("--names", nargs="+", choices=CASES)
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
        for name in args.names or CASES:
            record = {"name": name, "seed": seed, "passed": False, "shape": CASES[name]}
            try:
                record.update(check(name, seed, args.reference_only, args.iterations))
                record["passed"] = True
            except (AssertionError, RuntimeError, TypeError, ValueError, ImportError):
                record["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(record)
            print(name, seed, record["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(x["passed"] for x in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
