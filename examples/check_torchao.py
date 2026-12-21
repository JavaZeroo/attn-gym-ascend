# SPDX-License-Identifier: BSD-3-Clause
"""Check real TorchAO Ascend adapters against FP64 GEMMs on decoded MX operands."""

import argparse
import json
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from check_gather import time_steps
from check_mx import unpack

from attn_gym_ascend.ops import gmm, mxfp8

CASES = {
    "linear_exact": ("linear", (64,), 128, 256, True),
    "linear_random": ("linear", (128,), 256, 128, False),
    "mx8_exact": ("mx8", (64, 0, 64), 128, 256, True),
    "mx8_random": ("mx8", (64, 64, 0), 256, 128, False),
    "mx8_master": ("mx8", (32, 66), 256, 128, False),
    "mx8_tail": ("mx8", (33, 0, 67), 128, 128, False),
    "w4_exact": ("w4", (64, 0, 64), 128, 256, True),
    "w4_random": ("w4", (64, 64, 0), 256, 128, False),
    "w4_master": ("w4", (32, 66), 256, 128, False),
    "w4_tail": ("w4", (33, 0, 67), 128, 128, False),
}


def adapter(kind, offsets, d, out):
    import torchao_ascend  # noqa: F401
    from torchao_ascend.features.training.mxfp8 import MXFP8LinearConfig, mx_quant_group_gemm

    config = MXFP8LinearConfig(
        quant_format="E4M3", block_size=32, enable_fsdp_low_precision_all_gather=False
    )
    if kind == "linear":
        from torchao.prototype.moe_training.mxfp8_linear import mx_mm

        fn = mxfp8.make_mxfp8_linear(mx_mm, config)
        return lambda x, w: fn(x, weight=w[0])
    backend = mx_quant_group_gemm
    if kind == "w4":
        from torchao.w4a8 import w4a8_grouped_mm

        backend = w4a8_grouped_mm

    return lambda x, w: gmm.quantized_grouped_linear(
        x,
        w,
        offsets,
        backend=backend,
        format_name="MXFP8" if kind == "mx8" else "W4A8",
        in_features=d,
        out_features=out,
        config=config,
    )


def decoded(x, bits=8):
    import torch_npu

    width = x.size(-1)
    x = torch.nn.functional.pad(x.contiguous(), (0, -width % 64))
    dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    pair = torch_npu.npu_dynamic_mx_quant(
        x, axis=-1, dst_type=dtype, round_mode="rint", block_size=32
    )
    return unpack(pair, bits)[..., :width]


@torch.no_grad()
def reference(kind, x, w, dy, counts, *, quantized):
    y, dx, dw = [], [], []
    for xi, wi, gi in zip(x.split(counts), w, dy.split(counts), strict=True):
        if not len(xi):
            dw.append(torch.zeros_like(wi, dtype=torch.float64, device="cpu"))
            continue
        if quantized:
            wx = decoded(wi.T, 4) if kind == "w4" else decoded(wi).T
            wd = wx.T if kind == "w4" else decoded(wi.T).T
            y.append(decoded(xi) @ wx)
            dx.append(decoded(gi) @ wd)
            dw.append(decoded(gi.T) @ decoded(xi.T).T)
        else:
            a, b, g = [v.cpu().double() for v in (xi, wi, gi)]
            y.append(a @ b.T)
            dx.append(g @ b)
            dw.append(g.T @ a)
    return torch.cat(y), torch.cat(dx), torch.stack(dw)


def evaluate(name, seed, iterations, row):
    kind, counts, d, out, exact = CASES[name]
    torch.manual_seed(seed)
    a, b, g = [
        torch.randn(*shape).bfloat16()
        for shape in ((sum(counts), d), (len(counts), out, d), (sum(counts), out))
    ]
    if exact:
        a, b, g = a.sign() / 8, b.sign() / 16, g.sign() / 4
    if name.endswith("_master"):
        # A non-representable FP32 master tests the cast and the gradient
        # path back to the original storage, including its dtype.
        b = b.float() + torch.randn_like(b.float()) * 0.004
    row["input_sha256"] = input_digest({"x": a, "w": b, "dy": g})
    x, w, dy = a.npu().requires_grad_(), b.npu().requires_grad_(), g.npu()
    offsets = torch.tensor(counts, device="npu").cumsum(0)
    fn = adapter(kind, offsets, d, out)

    def run():
        result = fn(x, w)
        return result.detach(), *torch.autograd.grad(result, (x, w), dy)

    actual = run()
    if actual[2].dtype != w.dtype:
        raise AssertionError("master gradient dtype mismatch")
    for idx, count in enumerate(counts):
        if count == 0 and torch.count_nonzero(actual[2][idx]):
            raise AssertionError("empty expert received a gradient")
    full = reference(kind, x, w, dy, counts, quantized=False)
    quant = reference(kind, x, w.detach().bfloat16(), dy, counts, quantized=True)
    with torch.no_grad():
        inference = fn(x, w)
    torch.testing.assert_close(inference, actual[0], atol=0, rtol=0)
    metrics = row["metrics"] = {}
    for label, got, target, origin in zip(("out", "dx", "dw"), actual, quant, full, strict=True):
        if got.shape != target.shape:
            raise AssertionError(f"{name}/{label} shape {got.shape} vs {target.shape}")
        value = got.cpu().double()
        error = (value - target).abs()
        rel = float(error.norm() / target.norm())
        metrics[label] = {
            "max_abs": float(error.max()),
            "rel_l2": rel,
            "unquantized_rel_l2": float((value - origin).norm() / origin.norm()),
        }
    if exact:
        for got, target in zip(actual, full, strict=True):
            torch.testing.assert_close(got.cpu().double(), target, atol=0, rtol=0)
    for got, target in zip(actual, quant, strict=True):
        error = (got.cpu().double() - target).abs()
        if (
            not torch.isfinite(error).all()
            or error.norm() > 0.006 * target.norm()
            or error.max() > 0.016 * target.abs().max()
        ):
            raise AssertionError(str(metrics))
    if iterations:
        row["forward_backward"] = time_steps(run, iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch_npu  # noqa: F401

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    doc = {
        "runtime": runtime(),
        "plugin": version("attn-gym-ascend"),
        "torchao": version("torchao"),
        "torchao_ascend": version("torchao-ascend"),
        "plugin_sha256": plugin_digest(),
        "cases": [],
    }
    for seed in args.seeds:
        for name in args.names:
            row = {"name": name, "shape": CASES[name], "seed": seed, "passed": False}
            try:
                evaluate(name, seed, args.iterations, row)
                row["passed"] = True
            except (
                AttributeError,
                AssertionError,
                RuntimeError,
                ValueError,
                ImportError,
                TypeError,
            ):
                row["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(row)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            print(name, seed, row["passed"], flush=True)
    if not all(r["passed"] for r in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
