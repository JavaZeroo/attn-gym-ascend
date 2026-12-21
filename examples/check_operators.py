"""Check registered A5 kernels against CPU references, with per-tensor error reports."""

import argparse
import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from operator_cases import CHUNKS, OPS, cases, long_context_cases


def measure(name, actual, target, op):
    if actual.shape != target.shape:
        raise AssertionError(f"{name}: {actual.shape} != {target.shape}")
    if op == "lightning_indexer":
        if actual.dtype != torch.int32 or not actual.is_contiguous():
            raise AssertionError("expected contiguous int32 document-local indices")
        # The index order is unspecified. Keep every sentinel in the comparison.
        mismatches = (actual.sort(-1).values != target.sort(-1).values).any(-1)
        return {
            "rows": actual.size(1),
            "mismatched_rows": mismatches.sum().item(),
            "passed": not mismatches.any().item(),
        }

    expected_dtype = target.dtype
    if op == "gather_attn" and name in ("output", "q", "kv"):
        expected_dtype = torch.bfloat16
    if actual.dtype != expected_dtype:
        raise AssertionError(f"{name}: expected {expected_dtype}, got {actual.dtype}")
    x, y = actual.float(), target.float()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise AssertionError(f"{name}: non-finite candidate or reference")
    diff = (x - y).abs()
    rel = (diff.norm() / y.norm().clamp_min(1e-12)).item()
    # Keep the training-layer thresholds, with tighter limits for row reductions.
    atol = rtol = 0.02
    limit = 0.0625
    if op == "gather_attn":
        atol = {"q": 0.25, "kv": 0.25, "sink": 0.005, "lse": 0.0001}.get(name, atol)
    if op in ("l2norm", "gate_transform"):
        limit = 0.005
    return {
        "max_abs": diff.max().item(),
        "relative_l2": rel,
        "rtol": rtol,
        "atol": atol,
        "relative_limit": limit,
        "passed": rel <= limit and torch.allclose(x, y, atol=atol, rtol=rtol),
    }


def evaluate(case, device, seed, *, reference, digests=None):
    forward, inputs = case.prepare(device, reference=reference)
    out, lse = forward()
    if out.device.type != device:
        raise AssertionError(f"{case.name} returned output on {out.device}")
    values = {"output": out}
    if digests is not None:
        digests["forward"] = input_digest({**case.tensors, **case.options})
    if case.op == "gather_attn":
        if lse is None or lse.dtype != torch.float32 or (not reference and lse.requires_grad):
            raise AssertionError("expected FP32 LSE without a native backward edge")
        values["lse"] = lse
    if case.op != "lightning_indexer":
        grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed + 1))
        # The CPU SWA reference accumulates in FP32. Feed the same rounded cotangent.
        if case.op == "gather_attn":
            grad = grad.bfloat16()
        grad = grad.to(out.dtype)
        if digests is not None:
            digests["forward_backward"] = input_digest(
                {**case.tensors, **case.options, "grad": grad}
            )
        grads = torch.autograd.grad(out, inputs, grad.to(out.device))
        values.update(zip(case.tensors, grads, strict=True))
    return {name: tensor.detach().cpu() for name, tensor in values.items()}


def check_inference(case, expected, *, device="npu", training_output=None):
    """Cover the timed forward path and tensors created without version counters."""
    results = {}
    for mode, context in [("no_grad", torch.no_grad), ("inference", torch.inference_mode)]:
        with context():
            forward, _ = case.prepare(device, reference=device == "cpu")
            output, lse = forward()
            values = {"output": output}
            if "lse" in expected:
                if lse is None:
                    raise AssertionError("missing LSE")
                values["lse"] = lse
            for key, value in values.items():
                if value.device.type != device or value.requires_grad:
                    raise AssertionError(f"{mode}: unexpected output device or autograd edge")
                actual = value.cpu()
                metric = measure(key, actual, expected[key], case.op)
                if training_output is not None and key == "output":
                    # Reentrant checkpointing replays the forward under autograd.
                    metric["same_as_training"] = torch.equal(actual, training_output)
                    metric["passed"] &= metric["same_as_training"]
                results[f"{mode}/{key}"] = metric
    return results


def check(case, seed, *, inference=False, digests=None):
    expected = evaluate(case, "cpu", seed, reference=True)
    result = evaluate(case, "npu", seed, reference=False, digests=digests)
    results = {k: measure(k, result[k], v, case.op) for k, v in expected.items()}
    if inference:
        compare_train = result["output"] if case.op == "causal_conv1d" else None
        results.update(check_inference(case, expected, training_output=compare_train))
    return results


def check_offset_updates(case, seed, *, device="npu"):
    """Keep earlier forward graphs alive while recycling a packed boundary buffer."""
    first = case.options["cu_seqlens"]
    new = first.new_tensor([0, 0, 62, 64, 193, 257])
    if first.shape != new.shape or case.tokens != 257:
        raise ValueError("expected the 257-token packed case")

    def layout(cu):
        return replace(case, options={**case.options, "cu_seqlens": cu})

    expected = [evaluate(layout(cu), "cpu", seed, reference=True) for cu in (first, new)]
    assert not torch.equal(expected[0]["output"], expected[1]["output"])
    buffer = first.to(device, copy=True)
    forward, inputs = layout(buffer).prepare(device, reference=device == "cpu")
    original = forward()[0]
    reused = forward()[0]
    buffer.copy_(new)
    changed = forward()[0]
    # Backward for the original documents must still use their own boundaries.
    grad = torch.randn(original.shape, generator=torch.Generator().manual_seed(seed + 1))
    results = {}
    for name, out, ref in (
        ("original", original, expected[0]),
        ("reused", reused, expected[0]),
        ("updated", changed, expected[1]),
    ):
        grads = torch.autograd.grad(out, inputs, grad.to(out))
        actual = dict(zip(case.tensors, grads, strict=True), output=out)
        for key, value in ref.items():
            results[f"{name}/{key}"] = measure(key, actual[key].detach().cpu(), value, case.op)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", nargs="+", choices=OPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 1234])
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--extended", action="store_true", help="also check long, strided and saturated inputs"
    )
    sizes.add_argument(
        "--timing-cases", action="store_true", help="use the exact benchmark inputs for each seed"
    )
    sizes.add_argument(
        "--long-context", action="store_true", help="check GDN and KDA from 8k to 64k tokens"
    )
    parser.add_argument(
        "--update-offsets", action="store_true", help="also mutate packed offsets before backward"
    )
    parser.add_argument(
        "--inference", action="store_true", help="also check no_grad and inference_mode outputs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.timing_cases or args.long_context) and args.update_offsets:
        parser.error("--update-offsets needs the default or extended matrix")
    ops = args.ops or (CHUNKS if args.long_context else OPS)
    if args.long_context and set(ops).difference(CHUNKS):
        parser.error("--long-context supports only chunk_gdn and chunk_kda")
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    report = {
        "device": torch.npu.get_device_name(0),
        "runtime": runtime(),
        "extended": args.extended,
        "timing_cases": args.timing_cases,
        "long_context": args.long_context,
        "update_offsets": args.update_offsets,
        "inference": args.inference,
        "plugin_sha256": plugin_digest(),
        "versions": {k: version(k) for k in ("attn-gym", "attn-gym-ascend", "torch", "torch-npu")},
        "cases": [],
    }
    for seed in args.seeds:
        for op in ops:
            matrix = (
                long_context_cases(op, seed)
                if args.long_context
                else cases(op, seed, extended=args.extended, timing=args.timing_cases)
            )
            for case in matrix:
                row = {"op": op, "name": case.name, "seed": seed, "tokens": case.tokens}
                if args.timing_cases:
                    row["digests"] = {}
                try:
                    results = check(
                        case, seed, inference=args.inference, digests=row.get("digests")
                    )
                    if (
                        args.update_offsets
                        and case.tokens == 257
                        and op in ("chunk_gdn", "chunk_kda", "causal_conv1d")
                    ):
                        results.update(check_offset_updates(case, seed))
                    row.update(results=results, passed=all(m["passed"] for m in results.values()))
                except (AssertionError, ValueError, TypeError, RuntimeError) as error:
                    row.update(passed=False, error=f"{type(error).__name__}: {error}")
                report["cases"].append(row)
                print(seed, case.name, "ok" if row["passed"] else row, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    failed = sum(not row["passed"] for row in report["cases"])
    print(f"{len(report['cases'])} cases, {failed} failed")
    if failed or not report["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
