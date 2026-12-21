# SPDX-License-Identifier: BSD-3-Clause
"""Measure MX approximation separately from error against the encoded operands."""

import argparse
import json
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps
from torch.nn import functional as F

from attn_gym_ascend.ops import mxfp4, mxfp8

BF = torch.bfloat16


def unpack(pair, bits):
    """Decode the actual E2M1 or E4M3 bytes and one E8M0 scale per 32 columns on CPU."""
    data, scale = (t.detach().contiguous().view(torch.uint8).cpu() for t in pair)
    if bits == 4:
        codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
        values = table[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
    else:
        values = data.view(torch.float8_e4m3fn).double()
    powers = scale.flatten(-2).double() - 127
    factors = powers.exp2().repeat_interleave(32, dim=-1)[..., : values.size(-1)]
    result = values * factors
    if not torch.isfinite(result).all():
        raise AssertionError("Nonfinite dequantized operands")
    return result


def rotate_reference(x):
    # Independent dense, normalized Walsh matrix on CPU.
    h = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(5):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64))
    blocks = x.double().unflatten(-1, (-1, 32))
    return (blocks @ (h / 32**0.5)).flatten(-2).to(x.dtype)


def compare(got, expected, full):
    got = got.detach().cpu().double()
    expected, full = expected.double(), full.double()
    assert got.shape == expected.shape == full.shape
    if not torch.isfinite(got).all():
        raise AssertionError("nonfinite projection or gradient")
    delta = (got - expected).abs()
    error = float(delta.norm() / expected.norm().clamp_min(1e-20))
    distortion = float((got - full).norm() / full.norm().clamp_min(1e-20))
    peak = float(delta.max())
    if error > 0.006 or peak > 0.01 * float(expected.abs().max()) + 1e-6:
        raise AssertionError(f"encoded operands: rel={error}, peak={peak}")
    return {"rel_l2_encoded": error, "max_abs_encoded": peak, "rel_l2_unquantized": distortion}


def ordinary(x, w, dy):
    return x @ w.T, dy @ w, dy.T @ x


def ref4(x, w, dy):
    a = unpack(mxfp8._pack_rows(x), 8)
    b = unpack(mxfp4.quantize_mxfp4(w), 4)
    xb, wb, db = (v.cpu().bfloat16().double() for v in (x, w, dy))
    # The straight-through estimator uses the unquantized BF16 operands.
    return a @ b.T, db @ wb, db.T @ xb


def ref8(x, w, dy, bf16_backward):
    def qrows(z, *, grad=False):
        return unpack(mxfp8._pack_rows(z.contiguous(), dy=grad), 8)

    def qw(z):
        pair = mxfp8.pack_weight(z.contiguous().unsqueeze(0))
        host = mxfp8.pack_weight(z.cpu().contiguous().unsqueeze(0))
        torch.testing.assert_close(unpack(pair, 8), unpack(host, 8), atol=0, rtol=0)
        return unpack(pair, 8)[0]

    y = qrows(x) @ qw(w).T
    if bf16_backward:
        return (
            y,
            dy.cpu().double() @ w.cpu().bfloat16().double(),
            dy.cpu().double().T @ x.cpu().double(),
        )
    dx = qrows(dy, grad=True) @ qw(w.T).T

    def rotated(tensor):
        padded = F.pad(tensor.cpu().T.contiguous(), (0, -len(tensor) % 32))
        return rotate_reference(padded).to(x.device)

    dw = qrows(rotated(dy), grad=True) @ qrows(rotated(x)).T
    return y, dx, dw


CASES = {
    "mx4-bf16": (4, (31,), 128, 128, True),
    "mx4-fp32": (4, (65,), 256, 128, False),
    "mx4-one": (4, (1,), 128, 256, True),
    "mx8-bf16-backward": (8, (31, 5, 65), 128, 128, True),
    "mx8": (8, (31, 5, 65), 128, 128, False),
    "mx8-tails": (8, (1, 32, 33, 63), 256, 128, False),
}


def evaluate(name, seed, record, iterations):
    bits, counts, i, o, mode = CASES[name]
    torch.manual_seed(seed)
    x = torch.randn(sum(counts), i).bfloat16()
    dy = torch.randn(sum(counts), o).bfloat16()
    w = torch.randn(len(counts), o, i)
    if bits == 4 and mode:
        w = w.bfloat16()
    record["input_sha256"] = input_digest({"x": x, "w": w, "dy": dy})
    ref = [
        ordinary(a.double(), b.double(), d.double())
        for a, b, d in zip(x.split(counts), w, dy.split(counts), strict=True)
    ]
    x = x.to("npu").requires_grad_()
    w = w.to("npu").requires_grad_()
    dy = dy.to("npu")
    if bits == 8:
        groups = tuple(mxfp8.buckets(counts, device=x.device))

    def run():
        if bits == 4:
            y = mxfp4.MXFP4Projection.apply(x, w[0])
        else:
            y = mxfp8.Projection.apply(x, w, groups, mode)
        assert y.dtype == BF
        return y.detach(), *torch.autograd.grad(y, (x, w), dy)

    actual = run()
    with torch.no_grad():
        encoded = [
            ref4(a, b, d) if bits == 4 else ref8(a, b, d, mode)
            for a, b, d in zip(x.split(counts), w, dy.split(counts), strict=True)
        ]
    for idx, label in enumerate(("out", "dx", "dw")):
        join = torch.stack if label == "dw" else torch.cat
        record["metrics"][label] = compare(
            actual[idx], join([z[idx] for z in encoded]), join([z[idx] for z in ref])
        )
    if iterations:
        record["forward_backward"] = time_steps(run, iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument("--names", nargs="+", choices=CASES)
    parser.add_argument("--iterations", type=int, default=0)
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    doc = {
        "runtime": runtime(),
        "plugin_sha256": plugin_digest(),
        "plugin": version("attn-gym-ascend"),
        "cases": [],
    }
    for seed in args.seeds:
        for name in args.names or CASES:
            record = {
                "name": name,
                "seed": seed,
                "passed": False,
                "shape": CASES[name],
                "metrics": {},
            }
            try:
                evaluate(name, seed, record, args.iterations)
                record["passed"] = True
            except (AssertionError, RuntimeError, TypeError, ValueError, ImportError):
                record["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(record)
            print(name, seed, record["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(x["passed"] for x in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
