# SPDX-License-Identifier: BSD-3-Clause
"""KDA decay limits, fail-before-write behavior and the validation cost on A5."""

import argparse
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, plugin_digest, runtime
from operator_cases import chunk_case


@torch.no_grad()
def validate(tokens, *, paged, device="npu"):
    from attn_gym.linear import chunk_kda, paged_chunk_kda

    # With beta=1 and q=k=v=e0 the state is overwritten with the same
    # column every token. Any spill from a later gate into an earlier output,
    # e.g. 0.038818 instead of 0.088379 at T=32 and g=-5.25, is observable.
    q = torch.zeros(1, tokens, 2, 128, dtype=torch.bfloat16, device=device)
    q[..., 0] = 1
    gate = torch.full_like(q, -5, dtype=torch.float32)
    beta = torch.ones_like(gate[..., 0])
    args = (q, q.clone(), q.clone(), gate, beta)
    pool = torch.zeros(2, 2, 128, 128, device=device)
    ids = torch.ones(1, dtype=torch.int32, device=device)
    out = torch.empty_like(q)

    def run():
        if paged:
            value = paged_chunk_kda(*args, pool, ids, out=out)
            if value is not out:
                raise AssertionError("replaced caller buffer")
            return value
        return chunk_kda(*args)[0]

    result = run().cpu()
    expected = q.cpu().float() * (128**-0.5)
    torch.testing.assert_close(result.float(), expected, rtol=0, atol=0.001)
    if torch.count_nonzero(result[..., 1:]):
        raise AssertionError("nonzero inactive channels")
    errors = []
    for bad in (
        -5.25,
        -100.0,
        0.01,
        torch.finfo(torch.float32).tiny,
        float("nan"),
        -float("inf"),
        float("inf"),
    ):
        gate.fill_(-5.0)
        if bad == -5.25:
            gate.fill_(bad)
        else:
            gate[0, 1, 0, 0] = bad
        saved = pool.clone()
        out.fill_(-1)
        before = (pool._version, out._version)
        try:
            run()
        except ValueError as exc:
            if "log gates" not in str(exc):
                raise
            errors.append(str(bad))
        else:
            raise AssertionError(f"unsafe gate {bad} accepted")
        if (
            (pool._version, out._version) != before
            or not torch.equal(pool, saved)
            or not torch.all(out == -1)
        ):
            raise AssertionError("invalid call mutated live state or output")
    return {
        "tokens": tokens,
        "paged": paged,
        "max_abs": (result.float() - expected).abs().max().item(),
        "rejected": errors,
    }


def validate_gain(*, bound, a_log, projected, dtype, offset=0.0, grad_scale=1.0):
    """First token writes e0. Check retention and all raw gate derivatives on the second."""
    from attn_gym_ascend.ops.kda import fused_kda

    q = torch.zeros(1, 2, 2, 128, dtype=torch.bfloat16, device="npu")
    q[..., 0] = 1
    beta = torch.zeros(1, 2, 2, dtype=torch.float32, device=q.device)
    beta[:, 0] = 1
    gate = torch.full_like(q, projected, dtype=dtype, requires_grad=True)
    gain = torch.full((2,), float(a_log), dtype=torch.float32, device=q.device, requires_grad=True)
    bias = torch.full(
        (2, 128), float(offset), dtype=torch.float32, device=q.device, requires_grad=True
    )
    output = fused_kda(
        q,
        q.clone(),
        q.clone(),
        gate,
        beta,
        gain,
        bias,
        scale=1.0,
        lower_bound=bound,
        normalize=False,
        sigmoid=False,
    )
    got = torch.autograd.grad(output[0, 1, :, 0].sum() * grad_scale, (gate, gain, bias))
    # Work in FP64 from the actual rounded inputs. This reference neither
    # chunks nor forms a vectorized training gate in reduced precision.
    raw = gate.detach().cpu().double().requires_grad_()
    a = gain.detach().cpu().double().requires_grad_()
    b = bias.detach().cpu().double().requires_grad_()
    x = raw[0, 1, :, 0] + b[:, 0]
    decay = (
        -a.exp() * torch.nn.functional.softplus(x)
        if bound is None
        else bound * (a.exp() * x).sigmoid()
    )
    retention = decay.exp()
    expected = q.cpu().double()
    expected[0, 1, :, 0] = retention.detach()
    torch.testing.assert_close(
        output.detach().cpu().double(), expected, atol=0, rtol=torch.finfo(q.dtype).eps
    )
    grad = torch.autograd.grad(retention.sum() * grad_scale, (raw, a, b))
    gradients = {}
    for label, actual, reference in zip(("gate", "gain", "bias"), got, grad, strict=True):
        v = actual.detach().cpu().double()
        if not v.isfinite().all():
            raise AssertionError(f"nonfinite {label} gradient")
        torch.testing.assert_close(v, reference, rtol=torch.finfo(q.dtype).eps, atol=2e-38)
        gradients[label] = {
            "reference_max": float(reference.abs().max()),
            "actual_max": float(v.abs().max()),
        }
    return {
        "grad_scale": grad_scale,
        "a_log": a_log,
        "raw": float(raw.detach()[0, 1, 0, 0]),
        "bias": float(b.detach()[0, 0]),
        "bound": bound,
        "dtype": str(dtype),
        "expected": float(retention.detach()[0]),
        "observed": float(output.detach()[0, 1, 0, 0]),
        "gradients": gradients,
    }


def time_check(tokens, heads, iterations, backward, *, baseline):
    """ABBA over prevalidated synthetic inputs. No unsupported input reaches the raw kernel."""
    from attn_gym_ascend._common import check_kda_gate
    from attn_gym_ascend.kda import AscendChunkKDA

    rng = torch.Generator().manual_seed(2026)
    host = chunk_case("chunk_kda", tokens, heads, None, rng).tensors
    args = [host[k].to("npu").requires_grad_(backward) for k in ("q", "k", "v", "gate", "beta")]
    dy = torch.randn(host["v"].shape, generator=rng).bfloat16()
    grad = dy.to("npu")
    check_kda_gate(args[3])

    def invoke(check):
        if check:
            check_kda_gate(args[3])
        elif baseline == "mask":
            gate = args[3]
            if not ((gate >= -5.0) & (gate <= 0.0)).all().item():
                raise AssertionError("invalid timing input")
        y = AscendChunkKDA.apply(*args, 128**-0.5, [0, tokens], 64)
        return (y, *torch.autograd.grad(y, args, grad)) if backward else (y,)

    original = invoke(False)
    checked = invoke(True)
    if not all(
        torch.isfinite(a).all() and torch.equal(a, b)
        for a, b in zip(original, checked, strict=True)
    ):
        raise AssertionError("domain check changed output or gradients")
    del original, checked
    windows = {}
    for label in ("A1", "B1", "B2", "A2"):
        check = label.startswith("B")
        for _ in range(5):
            invoke(check)
        torch.npu.synchronize()
        samples = []
        for _ in range(7):
            start = time.perf_counter_ns()
            for _ in range(iterations):
                invoke(check)
            torch.npu.synchronize()
            samples.append((time.perf_counter_ns() - start) / (1000 * iterations))
        windows[label] = samples
    a, b = [
        statistics.mean(statistics.median(windows[k + str(i)]) for i in (1, 2)) for k in ("A", "B")
    ]
    return {
        "tokens": tokens,
        "heads": heads,
        "backward": backward,
        "iterations": iterations,
        "digest": input_digest({**host, "dy": dy}),
        "samples_us": windows,
        "baseline": baseline,
        "baseline_us": a,
        "checked_us": b,
        "delta_percent": (b / a - 1) * 100,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=0, help="positive to time validation")
    parser.add_argument(
        "--baseline",
        choices=["none", "mask", "both"],
        default="both",
        help="compare the check with a prevalidated kernel, the previous mask check, or both",
    )
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    from attn_gym import backends

    if not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("expected Ascend950")
    doc = {
        "runtime": runtime(),
        "plugin_sha256": plugin_digest(),
        "plugin": version("attn-gym-ascend"),
        "cases": [],
        "timing": [],
    }
    paged = backends.get_device_backend("paged_chunk_kda", "npu") is not None
    for mode in [False, True] if paged else [False]:
        for n in (2, 32, 64, 129):
            doc["cases"].append(validate(n, paged=mode))
            print(n, mode, "ok", flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    doc["gain"] = [
        validate_gain(bound=bound, a_log=a, projected=raw, dtype=dtype, offset=offset)
        for dtype in (torch.bfloat16, torch.float32)
        for bound, a, raw, offset in (
            (None, 0, 0, 0),
            (None, 20, -20, 0),
            (None, 64, -64, 0),
            (None, -64, 6.2e27, 0),
            (None, 64, -88, 0),
            (-3.5, 80, 0, 0),
            (-3.5, 80, 1e-35, 0),
            (-3.5, -80, 1e34, 0),
            (-3.5, -80, 2e38, 2e38),
            (-3.5, -80, -2e38, -2e38),
            (-3.5, 0, -2e38, float(torch.tensor(2e38, dtype=dtype))),
        )
    ]
    doc["gain"].extend(
        validate_gain(
            bound=None, a_log=a, projected=raw, dtype=dtype, grad_scale=float(2**exponent)
        )
        for dtype in (torch.bfloat16, torch.float32)
        for a, raw, exponent in (
            (-64, 6.2e27, 38),
            (40, -40, 74),
            (64, -64, 84),
            (-40, 2.4e17, 80),
            (-64, -24, 120),
            (-64, -40, 120),
            (-64, -88, 120),
        )
    )
    args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if args.iterations > 0:
        for tokens, heads in ((128, 4), (1024, 8), (4096, 16)):
            for backward in (False, True):
                for baseline in ["none", "mask"] if args.baseline == "both" else [args.baseline]:
                    row = time_check(tokens, heads, args.iterations, backward, baseline=baseline)
                    print(
                        tokens,
                        heads,
                        backward,
                        baseline,
                        round(row["delta_percent"], 2),
                        flush=True,
                    )
                    doc["timing"].append(row)
                    args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
