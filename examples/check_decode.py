# SPDX-License-Identifier: BSD-3-Clause
"""Exercise public one-token decode, including cache writes, against a CPU recurrence."""

import argparse
import json
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_operators import plugin_digest, runtime

BF, FP, D = torch.bfloat16, torch.float32, 128
# family, sequence count, value heads, key heads, cache, gate, stress, variant
CASES = {
    "gdn": ("gdn", 1, 2, 2, FP, BF, False, None),
    "gdn_recycle": ("gdn", 13, 2, 2, FP, FP, False, None),
    "gdn_grouped": ("gdn", 5, 4, 2, FP, BF, False, None),
    "gdn_bf16": ("gdn", 5, 2, 2, BF, BF, False, None),
    "gdn_extreme": ("gdn", 5, 2, 2, FP, FP, True, None),
    "kda": ("kda", 1, 2, 2, FP, BF, False, "bounded"),
    "kda_recycle": ("kda", 13, 2, 2, FP, FP, False, "bounded"),
    "kda_softplus": ("kda", 5, 2, 2, FP, BF, False, "softplus"),
    "kda_bf16": ("kda", 5, 2, 2, BF, BF, False, "bounded"),
    "kda_extreme": ("kda", 5, 2, 2, FP, FP, True, "softplus"),
    "gdn_tail": ("gdn", 1, 2, 2, FP, BF, False, None),
    "kda_tail": ("kda", 1, 2, 2, FP, BF, False, "softplus"),
    "gdn_denormal": ("gdn", 1, 2, 2, FP, BF, False, None),
    "kda_denormal": ("kda", 1, 2, 2, FP, BF, False, "softplus"),
    "gdn_tiny_gain": ("gdn", 1, 2, 2, FP, FP, False, None),
    "kda_tiny_gain": ("kda", 1, 2, 2, FP, FP, False, "softplus"),
    "gdn_large_sum": ("gdn", 1, 2, 2, FP, FP, False, None),
    "kda_large_sum": ("kda", 1, 2, 2, FP, FP, False, "softplus"),
    "kda_bound_large_sum": ("kda", 1, 2, 2, FP, FP, False, "bounded"),
    "kda_tiny_sigmoid": ("kda", 1, 2, 2, FP, FP, False, "bounded"),
    "kda_zero": ("kda", 1, 2, 2, FP, BF, False, "bounded"),
    "kda_large": ("kda", 1, 2, 2, FP, BF, False, "bounded"),
    "kda_wide": ("kda", 1, 2, 2, FP, BF, False, "bounded"),
    "conv_implicit": ("conv", 5, 3, 0, BF, None, False, None),
    "conv_explicit": ("conv", 13, 3, 0, BF, None, False, "silu"),
}


def reference(qkv, gate, beta, a, bias, history, scale, bound, dtype):
    """Evaluate one whole batch in value-major order, before cache/output rounding."""
    batch, heads, _, d = history.shape
    width = (qkv.shape[1] - heads * d) // 2
    q, k, v = (t.to(dtype).view(batch, -1, d) for t in qkv.split([width, width, heads * d], 1))

    def normalize(x):
        normalized = x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        return normalized.repeat_interleave(heads // x.size(1), dim=1)

    q, k = normalize(q), normalize(k)
    gate_input = gate[0].to(dtype) + bias.to(dtype)
    coeff = a.to(dtype).exp()
    if gate_input.ndim == 3:
        coeff = coeff[:, None]
    else:
        gate_input, coeff = gate_input[..., None], coeff[:, None]
    if dtype == FP and gate_input.isinf().any():
        # A finite sum may be outside FP32. Halve the operands *before*
        # addition and compensate on the coefficient in this control.
        half = gate[0].float() * 0.5 + bias.float() * 0.5
        if half.ndim == 2:
            half = half[..., None]
        coeff = torch.where(gate_input.isinf(), coeff * 2, coeff)
        gate_input = torch.where(gate_input.isinf(), half, gate_input)
    if bound is None:
        log_decay = -coeff * F.softplus(gate_input)
    else:
        # The exact product is zero at the origin even if exp(a) overflows in FP32.
        logits = torch.where(gate_input == 0, 0.0, coeff * gate_input)
        log_decay = bound * logits.sigmoid()
    decayed = history.to(dtype) * log_decay.exp().unsqueeze(-2)
    delta = (v - torch.einsum("bhvk,bhk->bhv", decayed, k)) * beta[0].to(
        dtype
    ).sigmoid().unsqueeze(-1)
    updated = decayed + delta.unsqueeze(-1) * k.unsqueeze(-2)
    return torch.einsum("bhvk,bhk->bhv", updated, q) * scale, updated


def compare(observed, oracle, low):
    """Compare each element and the whole tensor; fail nonfinite data explicitly."""
    if observed.shape != oracle.shape or low.shape != oracle.shape:
        raise AssertionError("oracle and output shapes differ")
    value = observed.double()
    if not all(t.isfinite().all() for t in (value, oracle, low)):
        raise AssertionError("nonfinite decode value")
    error = (value - oracle).abs()
    scale = oracle.norm().clamp_min(1e-20)
    rel = float(error.norm() / scale)
    # Include input rounding, the FP32 reference discrepancy and one output rounding.
    is_fp32 = observed.dtype == FP
    # Ascend 950, 57 cases x 4 steps. Peak relative errors
    # were 1.32e-7 (FP32 state) and 3.29e-3 (BF16 output). Leave room
    # for other head counts. Trajectory budgets are independent below.
    rms_limit = 5e-7 if is_fp32 else 0.004
    atol = 2e-6 if is_fp32 else 2e-4
    rtol = 2e-6 if is_fp32 else 0.008
    pointwise = atol + rtol * oracle.abs() + 2 * (low.double() - oracle).abs()
    violations = int((error > pointwise).sum())
    return {
        "dtype": str(observed.dtype),
        "max_abs": float(error.max()),
        "rel_l2": rel,
        "fp32_rel_l2": float((low.double() - oracle).norm() / scale),
        "rms_limit": rms_limit,
        "violations": violations,
        "passed": rel <= rms_limit and violations == 0,
    }


def trajectory(value, fp64, fp32):
    """Check drift separately from single-step errors on the device's actual history."""
    if not all(t.isfinite().all() for t in (value, fp64, fp32)):
        raise AssertionError("nonfinite decode trajectory")
    denom = fp64.norm().clamp_min(1e-20)
    rel = float((value.double() - fp64).norm() / denom)
    control = float((fp32.double() - fp64).norm() / denom)
    limit = (2e-5 if value.dtype == FP else 0.004) + 2 * control
    return {"rel_l2": rel, "fp32_rel_l2": control, "rms_limit": limit, "passed": rel <= limit}


def routing(n, implicit, step):
    if implicit:
        ids = torch.arange(n)
    elif n == 1:
        ids = torch.tensor([1])
    else:
        ids = torch.arange(n, 0, -1)
        ids[-2:] = torch.tensor([0, -2])
        ids = ids.roll(step)
    live = ids >= 0 if implicit else ids > 0
    initial = None if step % 2 or n == 1 else (torch.arange(n) % 3 != 0)
    return ids, live, initial


def check_case(name, seed, steps, *, device="npu"):
    from attn_gym import linear

    kind, n, h, hk, cache, gate_dtype, stress, variant = CASES[name]
    torch.manual_seed(seed)
    conv = kind == "conv"
    implicit = name == "conv_implicit"
    slots = n if implicit else n + 3
    dims = (3, h * D) if conv else (h, D, D)
    # Exercise slot pitch even when the logical row is compact.
    storage = torch.randn(slots, dims[0] + 1, *dims[1:]).mul_(0.25).to(cache)
    tail = name.endswith(("_tail", "_denormal", "_tiny_gain", "_tiny_sigmoid", "_large_sum"))
    if tail:
        storage.fill_(1)
    guard = storage[:, -1].clone()
    expected = storage[:, :-1].clone()
    control = expected.clone()
    actual = storage.to(device, copy=True)
    pool = actual[:, :-1]
    weights = torch.randn(h * D, 4).to(BF)
    a = torch.linspace(-0.4, 0.7, h)
    bias = torch.randn((h,) if kind == "gdn" else (h, D)).mul_(0.25)
    reports = []
    for step in range(steps):
        ids, live, initial = routing(n, implicit, step)
        selected = ids[live]
        if initial is not None:
            fresh = ids[live & ~initial]
            expected[fresh] = torch.nan
            for slot in fresh.tolist():
                pool[slot].fill_(torch.nan)
        before = pool.to("cpu", copy=True)
        history = torch.zeros(n, *dims, dtype=cache)
        resume = live if initial is None else live & initial
        history[resume] = before[ids[resume]]
        mask = None if initial is None else initial.to(device)
        indices = None if implicit else ids.int().to(device)
        if conv:
            x = torch.randn(n, h * D).to(BF)
            result = linear.causal_conv1d_decode(
                x.to(device),
                weights.to(device),
                pool,
                state_indices=indices,
                has_initial_state=mask,
                activation=variant,
            )
            window = torch.cat([history, x[:, None]], 1)

            def convolution(dtype, window=window):
                v = (window.to(dtype) * weights.T.to(dtype)).sum(dim=1)
                return F.silu(v) if variant else v

            ref, low, new = convolution(torch.float64), convolution(FP), window[:, 1:]
            low_state = new.float()
        else:
            qkv = torch.randn(n, (2 * hk + h) * D).to(BF)
            beta = torch.randn(1, n, h).to(gate_dtype)
            gate = torch.randn(1, n, *bias.shape).to(gate_dtype)
            if stress:
                qkv[:, : 2 * hk * D] *= 1e-4
                gate[:, :2] = torch.tensor([-90.0, 90.0]).reshape(1, 2, *([1] * bias.ndim))
                beta[0, 0].fill_(-80.0)
            if tail:
                # With no write, the first state must decay to exp(-1).
                # Direct log(1+exp(x)) in FP32 loses -20 and overflows at 100.
                qkv[:, : hk * D].fill_(1)
                qkv[:, hk * D :].zero_()
                bias.zero_()
                a.copy_(torch.tensor([20.0, -5.0]))
                gate[:, :, 0].fill_(-20.0)
                gate[:, :, 1].fill_(100.0)
                if name.endswith("_denormal"):
                    gate.fill_(-90.0)
                    a.fill_(87.0)
            scale = D**-0.5 if n == 1 else 0.17
            kw = {} if kind == "gdn" else {"gate_transform": variant, "lower_bound": -3.5}
            if name.endswith("_tiny_gain"):
                gate.fill_(1e38)
                a.fill_(-90.0)
            if name.endswith("_large_sum"):
                gate.fill_(2e38)
                bias.fill_(2e38)
                a.fill_(-90.0)
            if name.endswith("_tiny_sigmoid"):
                gate.fill_(-90.0)
                a.zero_()
                kw["lower_bound"] = -1e38
            if name in ("kda_zero", "kda_large", "kda_wide"):
                kw["lower_bound"] = {"kda_zero": 0.0, "kda_large": -3.5, "kda_wide": -6.0}[name]
                gate.zero_()
                bias.zero_()
                a.fill_(90.0)
            values = (qkv, gate, beta, a, bias)
            buffer = torch.full((1, n, h, D), torch.nan, device=device, dtype=BF)
            op = getattr(linear, f"recurrent_{kind}_decode")
            result = op(
                *(x.to(device) for x in values),
                pool,
                indices,
                has_initial_state=mask,
                scale=None if n == 1 else scale,
                out=buffer,
                **kw,
            )
            if result is not buffer:
                raise AssertionError("caller-owned output buffer was replaced")
            result = result[0]
            bound = kw["lower_bound"] if variant == "bounded" else None
            ref, new = reference(*values, history, scale, bound, torch.float64)
            low, low_state = reference(*values, history, scale, bound, FP)
            # Roll both references independently and round each state to the pool dtype.
            history[resume] = expected[ids[resume]]
            exact_y, exact_s = reference(*values, history, scale, bound, torch.float64)
            history[resume] = control[ids[resume]]
            fp32_y, fp32_s = reference(*values, history, scale, bound, FP)
            expected[selected] = exact_s[live].to(cache)
            control[selected] = fp32_s[live].to(cache)
        if result.dtype != BF or result.device.type != device:
            raise AssertionError("unexpected output dtype or device")
        observed, updated = result.cpu(), pool.cpu()
        if torch.count_nonzero(observed[~live]) or not torch.equal(actual[:, -1].cpu(), guard):
            raise AssertionError("nonzero padding output or writes to inter-slot padding")
        unused = torch.ones(slots, dtype=torch.bool)
        unused[selected] = False
        if not torch.equal(before[unused], updated[unused]):
            raise AssertionError("untouched slots changed")
        if conv and not torch.equal(updated[selected], new[live]):
            raise AssertionError("convolution state must match the shifted window exactly")
        output = compare(observed[live], ref[live], low[live])
        state = compare(updated[selected], new[live].double(), low_state[live])
        drift = {}
        if not conv:
            drift["output"] = trajectory(observed[live], exact_y[live], fp32_y[live])
            drift["state"] = trajectory(updated[selected], exact_s[live], fp32_s[live])
        reports.append(
            {
                "token": step,
                "output": output,
                "state": state,
                "trajectory": drift,
                "passed": output["passed"]
                and state["passed"]
                and all(t["passed"] for t in drift.values()),
            }
        )
    return reports


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--names", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 1234])
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    import torch_npu

    device = torch.npu.get_device_name(0)
    if not device.startswith("Ascend950"):
        raise RuntimeError(f"expected Ascend950, found {device}")
    doc = {
        "runtime": runtime(),
        "device": device,
        "torch_npu": torch_npu.__version__,
        "plugin": version("attn-gym-ascend"),
        "plugin_sha256": plugin_digest(),
        "cases": [],
    }
    for seed in args.seeds:
        for name in args.names:
            row = {"name": name, "seed": seed, "passed": False}
            try:
                row["steps"] = check_case(name, seed, args.steps)
                row["passed"] = all(token["passed"] for token in row["steps"])
            except (
                AssertionError,
                AttributeError,
                ImportError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                row["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(row)
            print(name, seed, row["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(row["passed"] for row in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
