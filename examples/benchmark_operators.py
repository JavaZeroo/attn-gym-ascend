"""Measure public A5 operators or compare previously recorded timing windows."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

import torch
from operator_cases import OPS, cases


def input_digest(tensors):
    """Include actual bytes, shape, stride and dtype, even for BF16 inputs."""
    digest = hashlib.sha256()
    for name, value in tensors.items():
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.stride(), value.dtype)).encode())
            data = value.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
            digest.update(data.numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def memory_delta(before, after):
    report = {
        key: after.get(f"{key}_bytes.all.peak") for key in ("allocated", "reserved", "active")
    }
    for key in ("num_alloc_retries", "num_ooms"):
        report[key] = after[key] - before[key] if key in after and key in before else None
    return report


def measure(case, backward, config):
    forward, inputs = case.prepare("npu", rotate_offsets=config["rotate_offsets"])
    with torch.set_grad_enabled(backward):
        out, _ = forward()
        if out.device.type != "npu" or not torch.isfinite(out).all():
            raise AssertionError(f"{case.name}: invalid output")
        tensors = {**case.tensors, **case.options}
        if backward:
            g = torch.Generator().manual_seed(config["seed"] + 1)
            tensors["grad"] = torch.randn(out.shape, generator=g).to(out.dtype)
            dy = tensors["grad"].to(out.device)
            grads = torch.autograd.grad(out, inputs, dy)
            if not all(torch.isfinite(grad).all() for grad in grads):
                raise AssertionError(f"{case.name}: non-finite gradient")
            del grads
        del out
        digest = input_digest(tensors)

        def step():
            y, _ = forward()
            if backward:
                torch.autograd.grad(y, inputs, dy)

        for _ in range(config["warmup"]):
            step()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_stats()
        samples = []
        for _ in range(config["repeats"]):
            start = time.perf_counter_ns()
            for _ in range(config["iterations"]):
                step()
            torch.npu.synchronize()
            elapsed = time.perf_counter_ns() - start
            samples.append(elapsed / (1000 * config["iterations"]))
        memory = memory_delta(before, torch.npu.memory_stats())
    return {
        "op": case.op,
        "tokens": case.tokens,
        "digest": digest,
        "inputs": {k: list(x.shape) for k, x in case.tensors.items()},
        "samples_us": samples,
        "median_us": statistics.median(samples),
        "p90_us": sorted(samples)[math.ceil(len(samples) * 0.9) - 1],
        "memory": memory,
    }


def package_dir(name):
    # The Python plugin can come from an editable checkout while the
    # launcher and FLA are installed under separate Python prefixes.
    spec = find_spec(name)
    return Path(spec.origin).resolve().parent if spec and spec.origin else None


def file_digest(path):
    if path is not None:
        try:
            contents = path.read_bytes()
            if contents:
                return hashlib.sha256(contents).hexdigest()
        except OSError:
            pass
    return None


def runtime():
    """Collect what is available. Timing requires the version files below."""
    fla = package_dir("fla_npu")
    gdn = fla / "opp/vendors/fla_npu_overlay_gdn921/abi_manifest.json" if fla else None
    driver = os.getenv("ATTN_GYM_DRIVER_VERSION_FILE", "/usr/local/Ascend/driver/version.info")
    cann = os.getenv("ATTN_GYM_CANN_VERSION_FILE")
    if not cann and os.getenv("ASCEND_HOME_PATH"):
        cann = Path(os.environ["ASCEND_HOME_PATH"]) / "share/info/runtime/version.info"
    versions = {}
    for package in (
        "torch",
        "torch-npu",
        "attn-gym",
        "flash-linear-attention-npu-a5",
        "triton",
        "triton-ascend",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "device": torch.npu.get_device_name(0),
        "gdn_fix": file_digest(gdn),
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch_threads": torch.get_num_threads(),
        "driver": file_digest(Path(driver)),
        "cann": file_digest(Path(cann) if cann else None),
        "versions": versions,
    }


def require_timing_runtime(info):
    for field in ("device", "driver", "cann", "versions"):
        if not info.get(field):
            raise ValueError(
                f"Missing timing metadata: {field}. See docs/validation.md for version file paths."
            )


def plugin_digest():
    """Hash nested operators, the launcher and both optional A5 overlays."""
    import attn_gym_ascend

    source = Path(attn_gym_ascend.__file__).parent
    fla = package_dir("fla_npu")
    vendors = fla / "opp/vendors" if fla else None
    roots = (
        (source, "plugin"),
        (package_dir("attn_gym_ascend_native"), "launcher"),
        (vendors / "fla_npu_overlay_attn_gym_kda" if vendors else None, "kda"),
        (vendors / "fla_npu_overlay_gdn921" if vendors else None, "gdn"),
    )
    digest = hashlib.sha256()
    for root, label in roots:
        if root is None:
            continue
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if label == "plugin" and (
                relative.parts[0] == "opp" or path.suffix not in (".py", ".so")
            ):
                continue
            if path.is_file() and path.suffix != ".pyc":
                digest.update(f"{label}/{relative.as_posix()}\0".encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def local_run(report):
    """Accept only a complete local accuracy run with timings for every case."""
    cases_by_name = {}
    iterations = set()
    for row in report["cases"]:
        key = f"{row['name']}/seed-{row['seed']}"
        if key in cases_by_name:
            raise ValueError(f"{key}: duplicate result")
        if not row["passed"] or "timing" not in row:
            raise ValueError(f"{key}: failed accuracy or missing timing")
        metrics = row["metrics"]
        if set(metrics) != {"out", *("d_" + n for n in row["inputs"])} or not all(
            m["passed"] and m["violations"] == 0 and 0 <= m["rel_l2"] <= row["rel_l2_limit"]
            for m in metrics.values()
        ):
            raise ValueError(f"{key}: incomplete or failed gradient check")
        timing = row["timing"]
        iterations.add(timing["iterations"])
        cases_by_name[key] = {
            "digest": (row["digest"], row["atol"], row["rtol"], row["rel_l2_limit"]),
            "samples_us": timing["windows_us"],
            "memory": timing["memory"],
        }
    if len(iterations) != 1 or min(iterations) < 1:
        raise ValueError("local reports require the same positive iteration count")
    return {
        **{k: report[k] for k in ("plugin", "plugin_sha256", "runtime")},
        "cases": cases_by_name,
        "config": {"iterations": iterations.pop(), **report["timing_config"]},
    }


def run(args):
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    config = {
        k: getattr(args, k) for k in ("warmup", "repeats", "iterations", "seed", "rotate_offsets")
    }
    if min(config[k] for k in ("warmup", "repeats", "iterations")) < 1:
        raise ValueError("warmup, repeats and iterations must be positive")
    report = {
        "config": config,
        "runtime": runtime(),
        "plugin": version("attn-gym-ascend"),
        "plugin_sha256": plugin_digest(),
        "cases": {},
    }
    require_timing_runtime(report["runtime"])
    for op in args.ops:
        for case in cases(op, args.seed, timing=True):
            for backward in [False] if op == "lightning_indexer" else [False, True]:
                label = case.name + ("/forward_backward" if backward else "/forward")
                row = measure(case, backward, config)
                report["cases"][label] = row
                print(
                    f"{label:40} median {row['median_us']:.2f} us, p90 {row['p90_us']:.2f} us",
                    flush=True,
                )
    return report


def require_accuracy(candidate, accuracy):
    """Match each timed forward or backward to its public API correctness check."""
    if not accuracy["timing_cases"] or not accuracy["inference"]:
        raise ValueError("run check_operators.py with --timing-cases --inference")
    if (
        accuracy["plugin_sha256"] != candidate["plugin_sha256"]
        or accuracy["versions"]["attn-gym-ascend"] != candidate["plugin"]
    ):
        raise ValueError("accuracy checked a different plugin")
    require_timing_runtime(accuracy["runtime"])
    require_timing_runtime(candidate["runtime"])
    for key in ("device", "driver", "cann", "versions", "gdn_fix"):
        if accuracy["runtime"][key] != candidate["runtime"][key]:
            raise ValueError(f"accuracy environment mismatch: {key}")
    verified = {}
    for entry in accuracy["cases"]:
        if entry["seed"] != candidate["config"]["seed"]:
            continue
        if entry["passed"] is not True or not all(
            x.get("passed") is True for x in entry["results"].values()
        ):
            raise ValueError(f"{entry['name']}: failed accuracy check")
        required = {"output", "no_grad/output", "inference/output"}
        if entry["op"] == "gather_attn":
            required.update(("lse", "no_grad/lse", "inference/lse"))
        if not required.issubset(entry["results"]):
            raise ValueError(f"{entry['name']}: missing forward check")
        for phase, digest in entry["digests"].items():
            label = f"{entry['name']}/{phase}"
            if label in verified:
                raise ValueError(f"{label}: duplicate accuracy record")
            row = candidate["cases"].get(label)
            if row is not None and row["op"] != entry["op"]:
                raise ValueError(f"{label}: mismatched operator")
            if phase == "forward_backward" and row is not None:
                inputs = candidate["cases"][label]["inputs"]
                if not inputs.keys() <= entry["results"].keys():
                    raise ValueError(f"{label}: missing gradient check")
            verified[label] = digest
    for name, row in candidate["cases"].items():
        if name not in verified or verified[name] != row["digest"]:
            raise ValueError(f"{name}: missing or mismatched accuracy inputs")


def compare(baselines, candidates, *, slowdown=0.10, floor_us=5.0, accuracy=None):
    """Reject unpaired input changes. Aggregate per-run medians across independent processes."""
    if not baselines or len(baselines) != len(candidates):
        raise ValueError("provide the same nonzero number of runs on both sides")
    if not all(math.isfinite(k) and k >= 0 for k in (slowdown, floor_us)):
        raise ValueError("thresholds must be finite and nonnegative")
    first = baselines[0]
    if not first["cases"]:
        raise ValueError("empty baseline")
    for group in (baselines, candidates):
        for record in group:
            require_timing_runtime(record["runtime"])
            if record["runtime"] != first["runtime"] or record["config"] != first["config"]:
                raise ValueError("environment or timing configuration mismatch")
            if any(record[k] != group[0][k] for k in ("plugin", "plugin_sha256")):
                raise ValueError("inconsistent plugin within a group")
            if record["cases"].keys() != first["cases"].keys():
                raise ValueError("case coverage mismatch")
            for name, row in record["cases"].items():
                if row["digest"] != first["cases"][name]["digest"]:
                    raise ValueError(f"{name}: input mismatch")
                samples = row["samples_us"]
                if (
                    len(samples) != first["config"]["repeats"]
                    or not samples
                    or not all(math.isfinite(x) and x > 0 for x in samples)
                ):
                    raise ValueError(f"{name}: invalid timing samples")
                if any(row["memory"][k] != 0 for k in ("num_ooms", "num_alloc_retries")):
                    raise ValueError(f"{name}: missing allocator counters, retry or OOM")
    if accuracy is not None:
        require_accuracy(candidates[0], accuracy)
    rows = {}
    for name in first["cases"]:
        a, b = (
            [statistics.median(record["cases"][name]["samples_us"]) for record in group]
            for group in (baselines, candidates)
        )
        ref, new = statistics.median(a), statistics.median(b)
        rows[name] = {
            "baseline_us": a,
            "candidate_us": b,
            "delta_percent": 100 * (new / ref - 1),
            "passed": new <= ref + max(ref * slowdown, floor_us),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run")
    bench.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--iterations", type=int, default=25)
    bench.add_argument("--repeats", type=int, default=9)
    bench.add_argument("--seed", type=int, default=2026)
    bench.add_argument(
        "--rotate-offsets", action="store_true", help="alternate two packed offset tensors"
    )
    check = commands.add_parser("compare")
    check.add_argument("--baseline", type=Path, nargs="+", required=True)
    check.add_argument("--candidate", type=Path, nargs="+", required=True)
    check.add_argument(
        "--accuracy", type=Path, help="check_operators.py --timing-cases --inference report"
    )
    check.add_argument(
        "--local", action="store_true", help="compare timed check_local_ops.py reports"
    )
    check.add_argument("--slowdown", type=float, default=0.10)
    check.add_argument("--floor-us", type=float, default=5.0)
    for cmd in (bench, check):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args)
    else:
        if not args.local and not args.accuracy:
            parser.error("supply --accuracy from check_operators.py --timing-cases --inference")
        if args.local and args.accuracy:
            parser.error("--local reads the accuracy metrics in each timing report")

        def read(path):
            raw = json.loads(path.read_text())
            return local_run(raw) if args.local else raw

        result = compare(
            [read(p) for p in args.baseline],
            [read(p) for p in args.candidate],
            slowdown=args.slowdown,
            floor_us=args.floor_us,
            accuracy=json.loads(args.accuracy.read_text()) if args.accuracy else None,
        )
        for name, row in result.items():
            print(name, f"{row['delta_percent']:+.1f}%", "ok" if row["passed"] else "REGRESSION")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.command == "compare" and not all(row["passed"] for row in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
