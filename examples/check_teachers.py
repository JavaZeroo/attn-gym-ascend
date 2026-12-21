# SPDX-License-Identifier: BSD-3-Clause
"""Compare QSA and compressed teacher means with dense CPU FP64 on one or two A5 cards."""

import argparse
import json
import os
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps
from extended_cases import selection

from attn_gym_ascend.ops import compressed, qsa


def sum_heads(x):
    if not dist.is_initialized():
        return x
    from torch.distributed._functional_collectives import all_reduce, wait_tensor

    return wait_tensor(all_reduce(x, "sum", dist.group.WORLD))


def qsa_teacher(rank, size, device):
    t, h, d, g = 35, 8, 64, 2
    q, k = torch.randn(t, h, d).bfloat16(), torch.randn(t, g, d).bfloat16()
    ids = selection(t, 1, 11).long()
    ids[4, :] = -1
    keys = k[ids.clamp_min(0)].repeat_interleave(h // g, 2)
    p = torch.einsum("thd,tjhd->thj", q.double(), keys.double()) / 8
    p = p.masked_fill(ids[:, None, :] < 0, -1e6).softmax(-1).mean(1)
    # Include the final three keys in the denominator, not in block pooling.
    ref = p.masked_fill(ids < 0, 0)[:, :8].reshape(t, 2, 4).amax(-1)
    digest = input_digest({"q": q, "k": k, "ids": ids})
    q, k = [x.chunk(size, 1)[rank].contiguous().to(device) for x in (q, k)]
    ids = ids.to(device)

    def run():
        return qsa.teacher(
            q,
            k,
            ids,
            2,
            scale=0.125,
            ratio=4,
            chunk_size=13,
            num_global_heads=h,
            reduce_heads=sum_heads if size > 1 else None,
        )

    return run, ref, digest


def compressed_teacher(rank, size, device, ratio, lengths, heads):
    scale, slots = 0.05, 64
    q = torch.randn(sum(lengths), heads, 512).bfloat16()
    k = torch.randn(sum(n // ratio for n in lengths), 512).bfloat16()
    ids = torch.cat([selection(n, ratio, slots) for n in lengths])
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    references, lses = [], []
    start = pool = 0
    for n in lengths:
        # A nonempty, unselected set of keys also contributes to the LSE.
        scores = (q[start : start + n].double() @ k[pool : pool + n // ratio].double().T) * scale
        lse = (scores.logsumexp(-1) + 1).float()
        probs = (scores - lse.double().unsqueeze(-1)).exp().mean(1)
        indices = ids[start : start + n]
        references.append(probs.gather(1, indices.long().clamp_min(0)).masked_fill(indices < 0, 0))
        lses.append(lse)
        start += n
        pool += n // ratio
    ref, lse = torch.cat(references), torch.cat(lses)
    digest = input_digest({"q": q, "k": k, "ids": ids, "cu": cu, "lse": lse})
    q, lse = [x.chunk(size, 1)[rank].contiguous().to(device) for x in (q, lse)]
    k, ids, cu = [x.to(device) for x in (k, ids, cu)]

    def run():
        # CANN averages local heads. Equal TP shards need a second mean.
        local = compressed.softmax_l1_norm(q, k, lse, ids, cu, ratio=ratio, softmax_scale=scale)
        return sum_heads(local) / size if size > 1 else local

    return run, ref, digest


def compare(got, ref):
    assert got.shape == ref.shape and got.dtype == torch.float32
    got = got.cpu().double()
    assert torch.isfinite(got).all() and torch.count_nonzero(got[ref == 0]) == 0
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=1e-4)
    delta = (got - ref).abs()
    rel = float(delta.norm() / ref.norm())
    assert rel <= 1e-4
    return {"max_abs": float(delta.max()), "rel_l2": rel}


def cases(rank, size, device):
    yield "qsa", qsa_teacher(rank, size, device)
    for r in (1, 4):
        for heads, docs in ((8, (69,)), (16, (35, 34))):
            # Consume identical random samples in single- and multi-rank runs.
            case = compressed_teacher(rank, size, device, r, docs, heads)
            if heads // size >= 8:
                yield f"compressed-r{r}-h{heads}-docs{len(docs)}", case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 0:
        parser.error("iterations must be nonnegative")
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (1, 2):
        parser.error("use one process or two with torchrun")
    if size > 1:
        dist.init_process_group("hccl", timeout=timedelta(minutes=5))
    try:
        rank = dist.get_rank() if size > 1 else 0
        out = args.output_dir / f"teachers-tp{size}-{rank}.json"
        records = []
        report = {
            "runtime": runtime(),
            "plugin": version("attn-gym-ascend"),
            "plugin_sha256": plugin_digest(),
            "world_size": size,
            "rank": rank,
            "cases": records,
        }
        for seed in args.seeds:
            torch.manual_seed(seed)
            for name, (run, ref, digest) in cases(rank, size, "npu"):
                row = {"name": name, "seed": seed, "input_sha256": digest, "passed": False}
                records.append(row)
                out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                row.update(compare(run(), ref))
                if args.iterations:
                    row["timing"] = time_steps(run, args.iterations)
                row["passed"] = True
                out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(rank, seed, name, row["rel_l2"], flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
