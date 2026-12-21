"""Check matched check_decoder.py runs, including every loss and gradient norm."""

import argparse
import json
import math
import statistics
from pathlib import Path

FIELDS = ("runtime", "family", "hybrid", "split_kda", "seq_len", "warmup", "weights", "batch")


def summarize(runs, reference):
    windows = []
    for run in runs:
        if any(run[k] != reference[k] for k in FIELDS):
            raise ValueError("model, initial weights, batch or runtime mismatch")
        if run["plugin"] != runs[0]["plugin"]:
            raise ValueError("inconsistent plugin within a group")
        if len(run["steps"]) != len(reference["steps"]):
            raise ValueError("step count mismatch")
        if any(run["memory"][k] != 0 for k in ("num_ooms", "num_alloc_retries")):
            raise ValueError("invalid allocator counters, allocation retry or OOM")
        times = []
        for i, step in enumerate(run["steps"]):
            if step["step"] != i + 1 or step["warmup"] != (i < run["warmup"]):
                raise ValueError("missing, reordered or incorrectly marked step")
            if step["ms"] <= 0 or not all(
                math.isfinite(step[k]) for k in ("loss", "grad_norm", "ms")
            ):
                raise ValueError("invalid timing or non-finite metric")
            if not step["warmup"]:
                times.append(step["ms"])
        if not times:
            raise ValueError("empty timing window")
        windows.append(times)
    samples = [ms for window in windows for ms in window]
    medians = [statistics.median(window) for window in windows]
    return {
        "plugin": runs[0]["plugin"],
        "median_ms": statistics.median(medians),
        "per_run_median_ms": medians,
        "mean_ms": statistics.mean(samples),
        "p90_ms": sorted(samples)[math.ceil(len(samples) * 0.9) - 1],
        "tokens_per_second": 1000 * reference["seq_len"] / statistics.mean(samples),
        "peak_bytes": {
            k: max(run["memory"][k] for run in runs) for k in ("allocated", "reserved", "active")
        },
    }


def compare(baselines, candidates, *, exact=False):
    if not baselines or len(baselines) != len(candidates):
        raise ValueError("provide the same nonzero number of runs on both sides")
    a, b = (summarize(group, baselines[0]) for group in (baselines, candidates))
    result = {
        "baseline": a,
        "candidate": b,
        "delta_percent": 100 * (b["median_ms"] / a["median_ms"] - 1),
        "timing_passed": b["median_ms"] <= 1.1 * a["median_ms"],
        "exact": exact,
    }
    for key in ("loss", "grad_norm"):
        errors, failed = [], []
        for pair, (left, right) in enumerate(zip(baselines, candidates, strict=True), 1):
            for x, y in zip(left["steps"], right["steps"], strict=True):
                ref, new = x[key], y[key]
                errors.append(new - ref)
                ok = (
                    float(ref).hex() == float(new).hex()
                    if exact
                    else abs(new - ref) <= 0.002 + 0.02 * abs(ref)
                )
                if not ok:
                    failed.append(
                        {"pair": pair, "step": x["step"], "baseline": ref, "candidate": new}
                    )
        result[key] = {
            "count": len(errors),
            "max_abs": max(map(abs, errors)),
            "mean_signed": statistics.mean(errors),
            "failures": len(failed),
            "first_failure": failed[0] if failed else None,
        }
    result["passed"] = result["timing_passed"] and not (
        result["loss"]["failures"] or result["grad_norm"]["failures"]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact", action="store_true", help="require bitwise metrics")
    args = parser.parse_args()
    result = compare(
        [json.loads(p.read_text()) for p in args.baseline],
        [json.loads(p.read_text()) for p in args.candidate],
        exact=args.exact,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"step median {result['delta_percent']:+.2f}%, "
        f"loss failures {result['loss']['failures']}, "
        f"grad_norm failures {result['grad_norm']['failures']}"
    )
    if not result["passed"]:
        raise SystemExit(1)
