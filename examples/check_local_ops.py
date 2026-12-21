# SPDX-License-Identifier: BSD-3-Clause
"""Compare opt-in local training ops to independent CPU references and time passing cases."""

import argparse
import json
import statistics
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, memory_delta, plugin_digest, runtime
from local_cases import cases

WARMUP = 3
REPEATS = 5


def compare(got, ref, case):
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError(f"got {got.shape} {got.dtype}, expected {ref.shape} {ref.dtype}")
    got, ref = got.detach().cpu().float(), ref.detach().cpu().float()
    if not torch.isfinite(got).all() or not torch.isfinite(ref).all():
        raise AssertionError("non-finite result or reference")
    err = (got - ref).abs()
    relative = float(err.norm() / ref.norm().clamp_min(1e-12))
    violations = int((err > case.atol + case.rtol * ref.abs()).sum())
    return {
        "max_abs": float(err.max()),
        "rel_l2": relative,
        "violations": violations,
        "passed": relative <= case.relative and violations == 0,
    }


def oracle(case, seed):
    args = [x.detach().requires_grad_() for x in case.inputs.values()]
    result = case.reference(*args)
    grad = torch.randn(
        result.shape, generator=torch.Generator().manual_seed(seed + 8189), dtype=result.dtype
    )
    expected = [result.detach(), *torch.autograd.grad(result, args, grad)]
    return grad, expected


def time_step(fn, inputs, dy, iters):
    def step():
        return torch.autograd.grad(fn(*inputs), inputs, dy)

    for _ in range(WARMUP):
        step()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_stats()
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(iters):
            step()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / iters)
    return {
        "forward_backward_us": statistics.median(samples),
        "windows_us": samples,
        "iterations": iters,
        "memory": memory_delta(before, torch.npu.memory_stats()),
    }


def check(case, seed, iters):
    grad, expected = oracle(case, seed)
    inputs = [x.detach().to("npu").requires_grad_() for x in case.inputs.values()]
    dy = grad.to("npu")
    out = case.npu(*inputs)
    if out.device.type != "npu":
        raise AssertionError(f"{case.name} output on {out.device}")
    observed = [out, *torch.autograd.grad(out, inputs, dy)]
    labels = ["out", *(f"d_{name}" for name in case.inputs)]
    metrics = {
        name: compare(got, ref, case)
        for name, got, ref in zip(labels, observed, expected, strict=True)
    }
    row = {"metrics": metrics, "passed": all(m["passed"] for m in metrics.values())}
    if row["passed"] and iters:
        row["digest"] = input_digest(
            {
                **case.inputs,
                "grad": grad,
                **{f"ref_{name}": value for name, value in zip(labels, expected, strict=True)},
            }
        )
        del observed, out
        row["timing"] = time_step(case.npu, inputs, dy, iters)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--names", nargs="+")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--grouped-norm",
        choices=("fused", "per-group"),
        help="compare grouped offset RMSNorm with the per-group CANN calls",
    )
    selection.add_argument(
        "--optional", action="store_true", help="check optional FSDPTurbo and TileKernels paths"
    )
    selection.add_argument(
        "--extended", action="store_true", help="run the additional CANN and sparse cases"
    )
    parser.add_argument(
        "--iterations", type=int, default=0, help="also time passing fwd + bwd cases"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 0:
        parser.error("iterations must be nonnegative")
    import torch_npu

    if args.optional and (not args.names or any(n.startswith("turbo-") for n in args.names)):
        # The caller sets up FSDPTurbo's stream/event adapter once. Keep
        # this process-wide choice out of plugin imports and operator calls.
        from fsdp_turbo.utils.device import set_accelerator_compatible

        set_accelerator_compatible(torch.npu)

    device = torch.npu.get_device_name(0)
    if not device.startswith("Ascend950"):
        raise RuntimeError(f"expected Ascend950, found {device}")
    report = {
        "device": device,
        "runtime": runtime(),
        "timing_config": {"warmup": WARMUP, "repeats": REPEATS},
        "plugin_sha256": plugin_digest(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "plugin": version("attn-gym-ascend"),
        "attn_gym": version("attn-gym"),
        "cases": [],
    }
    if args.grouped_norm:
        from functools import partial

        from local_cases import grouped_cases

        selected = partial(grouped_cases, fused=args.grouped_norm == "fused")
        report["grouped_norm"] = args.grouped_norm
    elif args.optional:
        from optional_cases import cases as selected
    elif args.extended:
        from extended_cases import cases as selected
    else:
        selected = cases
    known = set()
    for seed in args.seeds:
        for case in selected(seed):
            known.add(case.name)
            if args.names and case.name not in args.names:
                continue
            print("checking", case.name, seed, flush=True)
            row = {
                "name": case.name,
                "seed": seed,
                "atol": case.atol,
                "rtol": case.rtol,
                "rel_l2_limit": case.relative,
                "inputs": {name: list(x.shape) for name, x in case.inputs.items()},
            }
            try:
                row.update(check(case, seed, args.iterations))
            except (
                AssertionError,
                ArithmeticError,
                AttributeError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as e:
                row.update(passed=False, error=f"{type(e).__name__}: {e}")
                traceback.print_exc()
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(case.name, "ok" if row["passed"] else "FAILED", flush=True)
    if args.names and (unknown := set(args.names) - known):
        parser.error(f"unknown case names {sorted(unknown)}")
    rows = report["cases"]
    failed = sum(not row["passed"] for row in rows)
    print(f"{len(rows)} cases, {failed} failed")
    if failed or not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
