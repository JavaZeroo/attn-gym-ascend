# SPDX-License-Identifier: BSD-3-Clause
"""Time the complete raw KDA step under three parameter-check schedules on A5."""

import argparse
import json
import statistics
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from benchmark_operators import input_digest, plugin_digest, runtime

from attn_gym_ascend.ops import kda


@contextmanager
def baseline(split):
    # Benchmark-only instrumentation, scoped to validated synthetic inputs.
    # Always apply the gain bound. The two old schedules differ in whether
    # backward waits for the maximum of the bias before entering FLA.
    def forward(gain, bias):
        kda.check_kda_gain(gain, bounded=True)
        return spare

    def backward(raw, bias, limits):
        if split and bias.abs().amax().item() >= 2.0**103:
            raise AssertionError("unexpected input for timing")
        return raw, bias

    spare = torch.zeros(2)
    with (
        patch.object(kda, "bounded_kda_limits", forward),
        patch.object(kda, "kda_backward_gate", backward),
    ):
        yield


def windows(step, iterations):
    for _ in range(5):
        step()
    torch.npu.synchronize()
    times = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(iterations):
            step()
        torch.npu.synchronize()
        times.append((time.perf_counter_ns() - start) / (iterations * 1000))
    return times


def compare(tokens, heads, iterations, split):
    from contextlib import nullcontext

    gen = torch.Generator().manual_seed(2026)
    shape = (1, tokens, heads, 128)

    def sample(*size):
        return torch.randn(*size, generator=gen)

    host = {k: sample(*shape).bfloat16() for k in ("q", "k", "v", "g")}
    host.update(
        beta=sample(*shape[:-1]).bfloat16(),
        a=sample(heads) * 0.1,
        bias=sample(heads, 128) * 0.2 - 2.0,
    )
    dy = sample(*shape).bfloat16()
    if not (host["bias"].abs().max() < 16 and host["a"].abs().max() < 1):
        raise AssertionError("inputs outside the common domain")
    args = [v.to("npu").requires_grad_() for v in host.values()]
    grad = dy.to("npu")

    def step():
        out = kda.fused_kda(*args, lower_bound=-5.0)
        return (out, *torch.autograd.grad(out, args, grad))

    current = step()
    with baseline(split):
        former = step()
    for x, y in zip(current, former, strict=True):
        if not x.isfinite().all() or not torch.equal(x, y):
            raise AssertionError("mismatching output or gradients")
    del current, former
    samples = {}
    for label in ("A1", "B1", "B2", "A2"):
        with baseline(split) if label.startswith("A") else nullcontext():
            samples[label] = windows(step, iterations)
    a, b = [
        statistics.mean(statistics.median(samples[k + str(i)]) for i in (1, 2)) for k in ("A", "B")
    ]
    return {
        "tokens": tokens,
        "heads": heads,
        "iterations": iterations,
        "baseline": "separate" if split else "gain_only",
        "input_digest": input_digest({**host, "dy": dy}),
        "windows_us": samples,
        "baseline_us": a,
        "combined_us": b,
        "percent": (b / a - 1) * 100,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    import torch_npu  # noqa: F401

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    result = {
        "runtime": runtime(),
        "plugin_sha256": plugin_digest(),
        "plugin": version("attn-gym-ascend"),
        "cases": [],
    }
    for tokens, heads in ((128, 4), (1024, 8), (4096, 16)):
        for split in (False, True):
            row = compare(tokens, heads, args.iterations, split)
            print(tokens, heads, row["baseline"], round(row["percent"], 2), flush=True)
            result["cases"].append(row)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
