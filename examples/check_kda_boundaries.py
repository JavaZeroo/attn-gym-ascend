# SPDX-License-Identifier: BSD-3-Clause
"""Run a two-process standalone KDA boundary test with torchrun on Ascend 950.

The caller owns HCCL. Each worker checks its output, local input gradients and
reduced parameter gradients against the same unsharded NPU training operator.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from attn_gym_ascend.ops.kda import fused_kda
from attn_gym_ascend.ops.kda_scan import KDAStateScan, chunk_table, merge_summaries


def local_plan(ends, rank):
    length = ends[-1] // 2
    start, stop = rank * length, (rank + 1) * length
    offsets = [0, *[x - start for x in ends if start < x < stop], length]
    return slice(start, stop), offsets, length not in ends


def compare(x, y):
    a, b = x.detach().cpu().float(), y.detach().cpu().float()
    diff = (a - b).abs()
    if not torch.isfinite(diff).all():
        raise AssertionError("non-finite boundary comparison")
    relative = float(diff.norm() / b.norm().clamp_min(1e-8))
    return {
        "max_abs": float(diff.max()),
        "rel_l2": relative,
        "passed": relative < 0.02 and torch.allclose(a, b, atol=0.02, rtol=0.02),
    }


def run(ends, heads, seed):
    rank = dist.get_rank()
    region, offsets, crosses = local_plan(ends, rank)
    calls = []

    def exchange(summary, *, forward):
        calls.append(forward)
        states = summary.new_zeros(len(offsets) - 1, heads, 128, 128)
        pieces = summary.new_empty(2, *summary.shape[1:])
        dist.all_gather_into_tensor(pieces, summary.contiguous())
        if crosses and rank == int(forward):
            merge_summaries(states[0 if forward else -1], pieces, 1, rank, forward=forward)
        return states

    rng = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.randn(*dims, generator=rng)

    shape = (1, ends[-1], heads, 128)
    inputs = [rand(*shape).bfloat16() for _ in range(4)]
    inputs.extend([rand(*shape[:-1]).bfloat16(), rand(heads) * 0.1, rand(heads, 128) * 0.1])
    full = [v.to("npu").requires_grad_() for v in inputs]
    grad = rand(*shape).bfloat16().to("npu")
    ref = fused_kda(*full, cu_seqlens=ends, lower_bound=-0.1)
    expected = [ref, *torch.autograd.grad(ref, full, grad)]
    parts = [
        (x[:, region] if i < 5 else x).detach().clone().requires_grad_()
        for i, x in enumerate(full)
    ]
    y = KDAStateScan.apply(*parts, -0.1, offsets, chunk_table(offsets), exchange)
    grads = torch.autograd.grad(y, parts, grad[:, region].contiguous())
    for v in grads[-2:]:
        dist.all_reduce(v)
    if calls != [True, False]:
        raise AssertionError(f"incorrect boundary sequence: {calls}")
    metrics = {}
    names = ["out", "dq", "dk", "dv", "dg", "dbeta", "dA", "dbias"]
    for i, (name, x, ref) in enumerate(zip(names, [y, *grads], expected, strict=True)):
        metrics[name] = compare(x, ref[:, region] if i < 6 else ref)
    return {
        "seed": seed,
        "rank": rank,
        "heads": heads,
        "ends": ends,
        "local": offsets,
        "passed": all(v["passed"] for v in metrics.values()),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(minutes=10))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("two workers are required")
        output = args.output_dir / f"boundaries-{dist.get_rank()}.json"
        layouts = [
            ([0, 37, 197, 256], 3),
            ([0, 128, 256], 1),
            ([0, 37, 197, 256], 1),
            ([0, 127, 197, 256], 3),
            ([0, 31, 700, 1024], 4),
        ]
        rows = []
        for seed in args.seeds:
            for ends, heads in layouts:
                row = run(ends, heads, seed)
                print(row["rank"], seed, ends, heads, row["passed"], flush=True)
                rows.append(row)
                output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        if not all(row["passed"] for row in rows):
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
