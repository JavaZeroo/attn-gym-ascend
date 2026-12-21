# SPDX-License-Identifier: BSD-3-Clause
"""Check per-document QSA token selection, scores, masks and attention gradients."""

import argparse
import json
import traceback
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps

from attn_gym_ascend.ops import qsa

# Padded length, real lengths, compression, top-k, head width.
CASES = {
    "dense": (32, (32,), 4, 8, 64),
    "short": (32, (11, 5), 4, 8, 128),
    "sparse": (64, (64, 37), 4, 4, 128),
    "partial": (64, (59, 63), 2, 8, 64),
    "ratio8": (128, (127,), 8, 3, 128),
}


def fixture(shape, seed):
    length, lengths, ratio, topk, width = shape
    batch = len(lengths)
    torch.manual_seed(seed)
    # Alternate two independent permutations. The ranking is unambiguous
    # even in BF16, including right-padded batches and an unfinished tail.
    qi = torch.zeros(batch, length, 4, width, dtype=torch.bfloat16)
    qi[:, ::2, :, 0] = 1
    qi[:, 1::2, :, 1] = 1
    keys, blocks = [], []
    expected = torch.full((batch, length, topk), -1, dtype=torch.long)
    tails = torch.full((batch, length, ratio - 1), -1, dtype=torch.long)
    mask = torch.zeros(batch, length, length, dtype=torch.bool)
    for b, count in enumerate(lengths):
        n = count // ratio
        start = b * length
        key = torch.zeros(n, width, dtype=torch.bfloat16)
        for col in (0, 1):
            key[:, col] = torch.randperm(n) + 1
        keys.append(key)
        blocks.append(torch.arange(start, start + n * ratio).view(n, ratio))
        for row in range(count):
            complete, rest = divmod(row + 1, ratio)
            selected = (
                key[:complete, row % 2].float().argsort(descending=True)[:topk].sort().values
            )
            expected[b, row, : len(selected)] = selected
            mask[b, row, (selected[:, None] * ratio + torch.arange(ratio)).flatten()] = True
            mask[b, row, complete * ratio : row + 1] = True
            tails[b, row, :rest] = torch.arange(start + complete * ratio, start + row + 1)
    blocks = torch.cat(blocks)
    expected = expected[..., : len(blocks)]
    flat = expected[..., None] * ratio + torch.arange(ratio)
    offset = (torch.arange(batch) * length)[:, None, None, None]
    tokens = (flat + offset).masked_fill(expected[..., None] < 0, -1).flatten(-2)
    ids = torch.cat((tokens, tails), -1).flatten(0, 1).int()
    pad = (torch.arange(length)[None, :] >= torch.tensor(lengths)[:, None]).flatten()
    selection = (qi.flatten(0, 1), torch.cat(keys), blocks, tails.flatten(0, 1), pad)
    inputs = [torch.randn(batch * length, h, width).bfloat16() for h in (4, 2, 2, 4)]
    return selection, expected, ids, mask, inputs


def score(query, key, blocks, *, chunk_size):
    return torch.cat(
        [
            qsa.block_logits(q.float(), key.float(), b, scale=query.size(-1) ** -0.5)
            for q, b in zip(query.split(chunk_size), blocks.split(chunk_size), strict=True)
        ]
    )


def dense(q, k, v, mask):
    batch, length = mask.shape[:2]
    query, key, value = [x.view(batch, length, *x.shape[1:]).transpose(1, 2) for x in (q, k, v)]
    scores = query @ key.repeat_interleave(2, 1).transpose(-1, -2) * q.size(-1) ** -0.5
    # Make a finite softmax row for padded tokens, then erase it.
    valid = mask[:, None].any(-1, keepdim=True)
    p = scores.masked_fill(~mask[:, None] & valid, -torch.inf).softmax(-1)
    output = p.masked_fill(~valid, 0) @ value.repeat_interleave(2, 1)
    return output.transpose(1, 2).reshape_as(q)


def check(name, seed, reference_only, iterations):
    shape = CASES[name]
    length, lengths, ratio, topk, width = shape
    selection, expected, ids, mask, inputs = fixture(shape, seed)
    device = "cpu" if reference_only else "npu"
    qi, keys, blocks, tails, pad = (x.to(device) for x in selection)
    ref_ids = expected.int().to(device)

    def run_index():
        return qsa.index_documents(
            qi,
            keys,
            blocks,
            tails,
            score=score,
            padding_mask_T=pad,
            topk=topk,
            ratio=ratio,
            chunk_size=17,
            seq_len=length,
            select=(lambda *a, **kw: ref_ids)
            if reference_only
            else partial(qsa.triton_blocks, rms_norm_eps=1e-6),
        )

    if reference_only:
        actual_ids, scores = run_index()
    else:
        from fsdp_turbo.ops.triton import qsa_indexer

        with patch.object(
            qsa_indexer, "qsa_reference_block_mask", side_effect=AssertionError("eager selection")
        ):
            actual_ids, scores = run_index()
    torch.testing.assert_close(actual_ids.cpu(), ids, atol=0, rtol=0)
    suffix = topk * ratio + ratio - 1
    recovered = qsa.mask_blocks(actual_ids, seq_len=length, budget=topk * ratio, ratio=ratio)
    dense_ids = torch.nn.functional.pad(expected, (0, topk - expected.size(-1)), value=-1)
    torch.testing.assert_close(recovered.cpu().long(), dense_ids[:, suffix:], atol=0, rtol=0)
    ref_scores = []
    for batch, key in enumerate(selection[1].split([n // ratio for n in lengths])):
        query = selection[0].view(len(lengths), length, 4, width)[batch]
        key = torch.nn.functional.pad(key, (0, 0, 0, length // ratio - len(key)))
        logits = (query.double() @ key.double().T).relu().sum(1) * width**-0.5
        idx = expected[batch]
        ref_scores.append(logits.gather(1, idx.clamp_min(0)).masked_fill(idx < 0, -torch.inf))
    torch.testing.assert_close(scores.cpu().double(), torch.cat(ref_scores), atol=1e-6, rtol=1e-6)
    q, k, v = [x.double().requires_grad_() for x in inputs[:3]]
    target = dense(q, k, v, mask)
    reference = [target.detach(), *torch.autograd.grad(target, (q, k, v), inputs[-1].double())]
    args = [
        x.to(device, dtype=torch.float32 if reference_only else x.dtype).requires_grad_()
        for x in inputs[:3]
    ]
    dy = inputs[-1].to(args[0])

    def run():
        if reference_only:
            y = dense(*args, mask)
        else:
            y = qsa.attend_documents(
                *args,
                actual_ids,
                scale=width**-0.5,
                padding_mask_T=pad,
                seq_len=length,
                budget=topk * ratio,
                ratio=ratio,
            )
        return [y.detach(), *torch.autograd.grad(y, args, dy)]

    values = run()
    data = {str(i): x for i, x in enumerate([*selection, *inputs, ids])}
    record = {"input_sha256": input_digest(data), "metrics": {}}
    for label, got, ref in zip(("out", "dq", "dk", "dv"), values, reference, strict=True):
        err = (got.cpu().double() - ref).abs()
        rel = float(err.norm() / ref.norm().clamp_min(1e-20))
        peak = float(err.max())
        if not torch.isfinite(err).all() or rel > 0.008 or peak > 0.025 * ref.abs().max():
            raise AssertionError(f"{name}/{label} {rel=} {peak=}")
        if torch.count_nonzero(got.cpu()[selection[-1]]):
            raise AssertionError(f"{name}/{label} nonzero padding")
        record["metrics"][label] = {"rel_l2": rel, "max_abs": peak}
    if iterations and not reference_only:
        record["selection"] = time_steps(run_index, iterations)
        record["forward_backward"] = time_steps(run, iterations)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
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
        for name, shape in CASES.items():
            row = {"name": name, "seed": seed, "shape": shape, "passed": False}
            try:
                row.update(check(name, seed, args.reference_only, args.iterations))
                row["passed"] = True
            except (AssertionError, RuntimeError, TypeError, ValueError, ImportError):
                row["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(row)
            print(name, seed, row["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(row["passed"] for row in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
