"""Check KDA determinism both with and without reusing a saved forward graph."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from operator_cases import chunk_case

# Ragged documents, non-aligned tails, long sequences and multiple head groups.
PACKED = [0, 31, 256, 769, 1024]
SHAPES = (
    (8, PACKED),
    (8, [0, 256, 512, 768, 1024]),
    (8, [0, 32, 256, 768, 1024]),
    (8, [0, 64, 256, 768, 1024]),
    (8, [0, 1024]),
    (8, [0, 257, 513, 1024]),
    (8, [0, 31, 256, 769, 1025]),
    (8, [0, 31, 256, 769, 1023]),
    (8, [0, 148, 512]),
    (8, [0, 63, 64, 256, 1024]),
    (4, PACKED),
    (2, PACKED),
    (16, PACKED),
    (8, [0, 129, 257, 513]),
    (8, [0, 1, 63, 128, 257]),
    (8, [0, 100, 565, 1024]),
    (8, [0, 63, 128, 223, 513, 624, 768, 1024]),
    (8, [0, 13, 137, 2500]),
    (8, [0, 1024, 2048, 3072, 4096]),
    (16, [0, 4096]),
    (16, [0, 449, 2048, 4096]),
    (8, [0, 256, 513, 1144, 1283, 4096]),
    (8, [0, 73, 3020, 7500, 8192]),
    (8, [0, 8192]),
)

# The first two cases cross the 32-task boundary on A5. Also cover empty
# documents, an odd final head and many short, unaligned documents.
BOUNDARIES = (
    (8, 512, None),
    (8, 576, None),
    (8, 576, [0, 256, 256, 576]),
    (4, 1025, None),
    (1, 129, [0, 1, 64, 129]),
    (3, 1409, [0, 63, 1023, 1409]),
    (5, 769, None),
    (7, 641, [0, 1, 63, 63, 641]),
    (6, 1025, [0, 0, 64, 128, 129, 343, 1025]),
    (12, 2049, None),
    (16, 4096, None),
    (32, 1024, [0, 511, 512, 1024]),
    (8, 1024, [0, *range(1, 1024, 17), 1024]),
)


def check(case, dy, reuse, repeats, *, device="npu"):
    """A correct reference value is checked separately in check_operators.py."""
    forward, inputs = case.prepare(device, reference=device == "cpu")
    dy = dy.to(inputs[2])

    def gradients(output, retain=False):
        grads = torch.autograd.grad(output, inputs, dy, retain_graph=retain)
        return dict(zip(case.tensors, grads, strict=True), output=output.detach())

    y, _ = forward()
    expected = gradients(y, retain=True)
    failed = []
    for name, tensor in expected.items():
        if not torch.isfinite(tensor).all():
            failed.append({"phase": "first", "step": 0, "tensor": name})

    def record(phase, step, actual):
        for name, target in expected.items():
            result = actual[name]
            if not torch.equal(result, target):
                gap = (result.float() - target.float()).abs().max().item()
                failed.append(
                    {
                        "phase": phase,
                        "step": step,
                        "tensor": name,
                        "max_abs": gap if gap < float("inf") else None,
                    }
                )

    for i in range(1, reuse + 1):
        record("same_forward", i, gradients(y, retain=i < reuse))
    del y
    for i in range(1, repeats + 1):
        record("fresh_forward", i, gradients(forward()[0]))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-seed", type=int, default=23)
    parser.add_argument("--reuse", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--boundaries", action="store_true", help="run the boundary suite with CPU references"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.reuse, args.repeats) < 1:
        parser.error("both repeat counts must be positive")
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    report = {
        "versions": {k: version(k) for k in ("attn-gym", "attn-gym-ascend", "torch", "torch-npu")},
        "device": torch.npu.get_device_name(0),
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        "cases": [],
    }
    shapes = BOUNDARIES if args.boundaries else ((h, cu[-1], cu) for h, cu in SHAPES)
    for h, n, cu in shapes:
        case = chunk_case("chunk_kda", n, h, cu, torch.Generator().manual_seed(args.seed))
        dy = torch.randn(
            case.tensors["v"].shape, generator=torch.Generator().manual_seed(args.grad_seed)
        )
        row = {"heads": h, "tokens": n, "offsets": cu, "passed": False}
        try:
            errors = check(case, dy, args.reuse, args.repeats)
            row.update(errors=errors, passed=not errors)
            if args.boundaries:
                from check_operators import check as reference_check

                results = reference_check(case, args.seed)
                row.update(
                    results=results,
                    passed=not errors and all(result["passed"] for result in results.values()),
                )
        except (AssertionError, ValueError, TypeError, RuntimeError) as error:
            row.update(passed=False, error=f"{type(error).__name__}: {error}")
        report["cases"].append(row)
        print(h, n, cu, "ok" if row["passed"] else row, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(row["passed"] for row in report["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
