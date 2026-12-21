# SPDX-License-Identifier: BSD-3-Clause
"""Compare fixed and grouped A5 gather gradients in ABBA order on one NPU."""

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch


def summarize(runs):
    if [row["arm"] for row in runs] != list("ABBA"):
        raise ValueError("expected ABBA order")
    if len({row["input_sha256"] for row in runs}) != 1:
        raise ValueError("inputs changed across ABBA")
    if len({tuple(row["geometry"]) for row in runs}) != 1:
        raise ValueError("kernel geometry changed across ABBA")
    durations = [row["forward_backward"]["median_us"] for row in runs]
    if not all(math.isfinite(t) and t > 0 for t in durations):
        raise ValueError("expected finite positive timings")
    a1, b1, b2, a2 = durations
    fixed = statistics.mean((a1, a2))
    grouped = statistics.mean((b1, b2))
    return {
        "fixed_us": fixed,
        "grouped_us": grouped,
        "delta_pct": 100 * (grouped / fixed - 1),
        "pair_delta_pct": [100 * (b1 / a1 - 1), 100 * (b2 / a2 - 1)],
    }


def measure(arm, evaluate, case, seed, iterations):
    import torch

    from attn_gym_ascend.ops import _paged_attention as kernels

    # Instrument both arms equally and require that the real backward ran.
    select = kernels._backward_tiles
    calls = []

    def tile(width, group, shared):
        candidate = select(width, group, shared)
        choice = (2, 4) if arm == "A" else candidate
        calls.append((width, group, shared, *choice))
        return choice

    row = {"arm": arm, "metrics": {}}
    torch.npu.reset_peak_memory_stats()
    with patch.object(kernels, "_backward_tiles", tile):
        evaluate(case, seed, row, False, iterations)
    row["peak_bytes"] = torch.npu.max_memory_allocated()
    if len(set(calls)) != 1 or len(calls) < iterations * 7:
        raise AssertionError(f"expected one gather geometry, calls={len(calls)}, {set(calls)}")
    row["calls"] = len(calls)
    row["geometry"], row["tile"] = calls[0][:3], calls[0][3:]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")

    import torch
    import torch_npu  # noqa: F401
    from benchmark_operators import plugin_digest, runtime
    from check_gather import CASES, evaluate

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    if args.layers:
        from check_sparse_layers import evaluate

        cases = {name: name for name in ("qsa", "qsa_gqa", "csa", "kimi")}
        names = list(cases)
    else:
        cases = CASES
        names = [
            "qsa",
            "batched",
            "wide",
            "qsa_sink",
            "gqa_sixteen",
            "kimi",
            "compressed",
            "gqa_odd",
            "shared_wide",
            "mha",
        ]
    doc = {
        "plugin": version("attn-gym-ascend"),
        "plugin_sha256": plugin_digest(),
        "runtime": runtime(),
        "layers": args.layers,
        "cases": [],
    }
    for name in args.names or names:
        case = cases[name]
        runs = []
        entry = {"name": name, "seed": args.seed, "runs": runs}
        if not args.layers:
            entry["shape"] = asdict(case)
        doc["cases"].append(entry)
        for arm in "ABBA":
            row = measure(arm, evaluate, case, args.seed, args.iterations)
            if "torchtitan_ascend" in sys.modules:
                raise AssertionError("unexpected TorchTitan-Ascend overrides")
            runs.append(row)
            print(name, arm, row["tile"], row["forward_backward"]["median_us"], flush=True)
            if len(runs) == 4:
                entry["summary"] = summarize(runs)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
