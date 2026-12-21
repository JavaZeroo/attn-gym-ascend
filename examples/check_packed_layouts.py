# SPDX-License-Identifier: BSD-3-Clause
"""Check expert row maps, count gradients and QLI page layout independently of transport."""

import argparse
import json
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps
from check_mx import unpack

from attn_gym_ascend.ops import gmm, quant_indexer

EXPERTS = {
    "mapped": ((32, 0, 64), (0, 2, 5), 128, 256),
    "mapped_tail": ((7, 0, 1, 103), (1, 2, 6, 7), 256, 128),
    "mapped_one": ((1,), (3,), 128, 128),
}
PAGES = {"qli_exact": (17, 16), "qli_tail": (137, 64), "qli_page": (256, 256)}


def experts(name, row, iterations):
    counts, groups, d, out = EXPERTS[name]
    x = torch.randn(sum(counts), d).bfloat16()
    w = torch.randn(max(groups) + 2, out, d).bfloat16()
    dy = torch.randn(sum(counts), out).bfloat16()
    row["input_sha256"] = input_digest({"x": x, "w": w, "dy": dy})
    inputs, weights, grad = (t.npu() for t in (x, w, dy))
    mapping = weights, torch.tensor(groups, device="npu", dtype=torch.int64)
    count = torch.tensor(counts, device="npu", dtype=torch.int64)
    ends = count.cumsum(0)

    def run():
        return (
            gmm.mapped_rows_mm(inputs, mapping, ends),
            gmm.mapped_rows_mm(grad, mapping, ends, transpose=False),
            gmm.weight_grad_by_counts(inputs, grad, count),
        )

    actual = run()
    y, dx, dw = [], [], []
    for a, g, group in zip(
        x.double().split(counts), dy.double().split(counts), groups, strict=True
    ):
        b = w[group].double()
        y.append(a @ b.T)
        dx.append(g @ b)
        dw.append(a.T @ g)
    metrics = row["metrics"] = {}
    for key, got, ref in zip(
        ("out", "dx", "dw"), actual, (torch.cat(y), torch.cat(dx), torch.stack(dw)), strict=True
    ):
        value = got.cpu().double()
        if value.shape != ref.shape:
            raise AssertionError(f"{key} shape {value.shape} vs {ref.shape}")
        err = (value - ref).abs()
        rel = float(err.norm() / ref.norm())
        metrics[key] = {"rel_l2": rel, "max_abs": float(err.max())}
        if not torch.isfinite(err).all() or rel > 0.006 or err.max() > 0.012 * ref.abs().max():
            raise AssertionError(str(metrics))
    for n, rows in enumerate(counts):
        if not rows and torch.count_nonzero(actual[2][n]):
            raise AssertionError("nonzero gradient for an empty expert")
    if iterations:
        row["three_gemms"] = time_steps(run, iterations)


def pages(name, row, iterations):
    length, size = PAGES[name]
    x = torch.randn(length, 128).bfloat16()
    if name == "qli_exact":
        x = x.sign() / 8
    candidates = torch.rand(7, (length + 15) // 16) > 0.5
    candidates[0] = False
    candidates[-1] = True
    mask = candidates.repeat_interleave(16, -1)[:, :length].contiguous()
    row["input_sha256"] = input_digest({"keys": x, "mask": mask})
    key, allowed = x.npu(), mask.npu()

    def run():
        data, scales, table = quant_indexer._make_paged_key(key, size)
        packed = quant_indexer._pack_sparse_key(data, scales)
        blocks, counts = quant_indexer._candidate_ids_from_mask(allowed, 16)
        recovered = quant_indexer._mask_from_candidate_ids(
            blocks, counts, num_queries=7, key_length=length, block_size=16
        )
        return data, scales, table, packed, blocks, counts, recovered

    data, scales, table, packed, blocks, counts, recovered = run()
    torch.testing.assert_close(recovered.cpu(), mask)
    torch.testing.assert_close(
        table.cpu(), torch.arange((length + size - 1) // size, dtype=torch.int32)[None]
    )
    assert blocks.shape == (7, 1, 2048)
    for idx, selected in enumerate(candidates):
        expected = selected.nonzero().flatten()
        assert counts[idx, 0].item() == len(expected)
        torch.testing.assert_close(blocks[idx, 0, : len(expected)].long().cpu(), expected)
        assert (blocks[idx, 0, len(expected) :] == -1).all()
    torch.testing.assert_close(packed[..., :512].reshape_as(data), data)
    torch.testing.assert_close(packed[..., 512:].reshape_as(scales), scales)
    decoded = unpack((data, scales), 4).reshape(-1, 128)
    if torch.count_nonzero(decoded[length:]):
        raise AssertionError("nonzero tail in final page")
    flat = quant_indexer._pack_mxfp4(key)
    torch.testing.assert_close(decoded[:length], unpack(flat, 4), atol=0, rtol=0)
    err = decoded[:length] - x.double()
    relative = float(err.norm() / x.double().norm())
    row["metrics"] = {"keys": {"unquantized_rel_l2": relative, "max_abs": float(err.abs().max())}}
    if relative > (0.0 if name == "qli_exact" else 0.2):
        raise AssertionError(f"key quantization error {relative:g}")
    if iterations:
        row["pack_and_unpack_mask"] = time_steps(run, iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 1234])
    args = parser.parse_args()

    import torch_npu  # noqa: F401

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    doc = {
        "runtime": runtime(),
        "plugin": version("attn-gym-ascend"),
        "plugin_sha256": plugin_digest(),
        "cases": [],
    }
    for seed in args.seeds:
        for name, shape in (EXPERTS | PAGES).items():
            row = {"name": name, "shape": shape, "seed": seed, "passed": False}
            torch.manual_seed(seed)
            try:
                fn = experts if name in EXPERTS else pages
                fn(name, row, args.iterations)
                row["passed"] = True
            except (
                AttributeError,
                AssertionError,
                RuntimeError,
                TypeError,
                ValueError,
                ImportError,
            ):
                row["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(row)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            print(name, seed, row["passed"], flush=True)
    if not all(c["passed"] for c in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
