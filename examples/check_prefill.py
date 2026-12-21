# SPDX-License-Identifier: BSD-3-Clause
"""Compare paged prefill and the next decode token against FP64/FP32 CPU scans.

FP64 consumes the same rounded BF16 Q/K/V and FP32 log gates as the kernel.
Persistent state is rounded only between calls. Keep null, empty, reset and
padded rows separate from the numerical checks on live requests.
"""

import argparse
import json
import traceback
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_operators import plugin_digest, runtime
from check_decode import BF, FP, D, compare, reference

# Two empty requests (fresh and resumed), two nulls, a chunk boundary and a
# partial last chunk. The physical token buffer has an unused suffix.
LENGTHS = [1, 0, 2, 0, 63, 7, 65, 64, 5]
IDS = torch.tensor([4, 5, 0, 1, 3, -1, 6, 8, 2], dtype=torch.int32)
INITIAL = torch.tensor([True, False, True, True, False, True, True, False, False])
N, H = len(IDS), 2
CASES = [
    "gdn",
    "gdn_dense",
    "gdn_bf16",
    "gdn_grouped",
    "gdn_slow",
    "gdn_long",
    "kda",
    "kda_dense",
    "kda_bf16",
    "kda_slow",
    "kda_long",
    "conv",
    "conv_dense",
]


def sequence(inputs, state, dtype, scale):
    """One sequence, [T,H,K] inputs, value-major [H,V,K] state."""
    q, k, v, gate, beta = (t.to(dtype) for t in inputs)
    if q.size(1) != v.size(1):
        q, k = (t.repeat_interleave(v.size(1) // q.size(1), dim=1) for t in (q, k))
    state = state.to(dtype)
    output = []
    for qt, kt, vt, gt, bt in zip(q, k, v, gate, beta, strict=True):
        state = state * gt.reshape(v.size(1), 1, -1).exp()
        delta = (vt - (state * kt[:, None]).sum(-1)) * bt[:, None]
        state = state + delta[..., None] * kt[:, None]
        output.append((state * qt[:, None]).sum(-1) * scale)
    return torch.stack(output), state


def convolution(inputs, history, dtype, activation):
    x, w = inputs
    data = torch.cat((history, x))
    value = (data.to(dtype).unfold(0, 4, 1) * w.to(dtype)).sum(-1)
    return (F.silu(value) if activation else value), data[-3:].to(dtype)


def scan(inputs, pool, ends, dtype, parameter):
    """Ignore fresh slots, even if the original storage contains NaNs."""
    cache = pool.to(dtype).clone()
    active = []
    for i, (a, z) in enumerate(pairwise(ends)):
        slot = int(IDS[i])
        if slot <= 0:
            continue
        if not INITIAL[i]:
            cache[slot].zero_()
        if z == a:
            continue
        if len(inputs) == 2:
            args = (inputs[0][a:z], inputs[1])
            y, value = convolution(args, cache[slot], dtype, parameter)
        else:
            args = [t[a:z] for t in inputs]
            y, value = sequence(args, cache[slot], dtype, parameter)
        cache[slot] = value
        active.append(y)
    return torch.cat(active), cache


def measure(actual, exact, fp32, *, state=False):
    if actual.shape != exact.shape or fp32.shape != exact.shape:
        raise AssertionError("prefill shape mismatch")
    if not all(t.isfinite().all() for t in (actual, exact, fp32)):
        raise AssertionError("nonfinite prefill output or state")
    diff = (actual.double() - exact).abs()
    denom = exact.norm().clamp_min(1e-20)
    rel = float(diff.norm() / denom)
    control = (fp32.double() - exact).abs()
    # On Ascend 950 across three seeds, peaks
    # were 0.00439 for outputs and 0.00297 for state (before storage rounding).
    limit = 0.006 if state else 0.008
    atol = 0.008 if state else 0.003
    fixed = atol + 0.02 * exact.abs() + 2 * control
    report = {
        "rel_l2": rel,
        "fp32_rel_l2": float(control.norm() / denom),
        "limit": limit,
        "max_abs": float(diff.max()),
        "fixed_atol_violations": int((diff > fixed).sum()),
    }
    if state and actual.ndim == 4:
        from attn_gym.testing.kda import assert_low_precision_accuracy

        # With near-unit retention the norm of a live state grows across
        # chunks. Scale the absolute term with that *request and head* only.
        # Preserve the original fixed-atol counts for longitudinal comparisons.
        # Check both upstream budgets, including when a whole head is zero.
        peak = exact.abs().amax((-2, -1), keepdim=True)
        rounding = torch.finfo(BF).eps * peak
        bound = torch.maximum(fixed, rounding + 2 * control)
        head_norm = exact.norm(dim=(-2, -1)).clamp_min(1e-20)
        head_rel = float((diff.norm(dim=(-2, -1)) / head_norm).max())
        failures = []
        for i, (value, hi, lo) in enumerate(
            zip(actual.flatten(0, 1), exact.flatten(0, 1), fp32.flatten(0, 1), strict=True)
        ):
            try:
                assert_low_precision_accuracy(
                    value, hi, lo, f"cache {divmod(i, actual.size(1))}", source_dtype=BF
                )
            except AssertionError as exc:
                failures.append(str(exc))
        report.update(peak_head_rel_l2=head_rel, upstream_failures=failures)
        passed = not failures and head_rel <= limit
    else:
        bound = fixed
        passed = True
    violations = int((diff > bound).sum())
    return dict(report, violations=violations, passed=passed and not violations and rel <= limit)


def project(kind, qkv, gate, beta, a, bias, hk):
    q, k, v = [t.view(len(qkv), -1, D) for t in qkv.split([hk * D, hk * D, H * D], -1)]
    q, k = [
        (t.float() * (t.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(BF)
        for t in (q, k)
    ]
    if kind == "kda":
        g = -3.5 * (a.exp()[:, None] * (gate + bias)).sigmoid()
    else:
        g = -a.exp() * F.softplus(gate + bias)
    return q, k, v, g, beta.sigmoid()


def titan_prefill(kind, raw, state, slots, mask, cu, hk):
    from torchtitan.rl.generator.attention.gdn import paged_gdn
    from torchtitan.rl.generator.attention.kda import paged_kda

    qkv, gate, beta, a, bias = raw
    opts = {"cu_seqlens": cu, "has_initial_state": mask}
    if kind == "gdn":
        return paged_gdn(
            qkv,
            gate,
            beta,
            a,
            bias,
            state,
            state_indices=slots,
            num_k_heads=hk,
            head_k_dim=D,
            num_v_heads=H,
            head_v_dim=D,
            **opts,
        )[None]
    batch = 1 if cu is not None else len(slots)
    return paged_kda(
        qkv.unflatten(0, (batch, -1)),
        gate.unflatten(0, (batch, -1)),
        beta.unflatten(0, (batch, -1)),
        a,
        bias,
        state,
        slots,
        replay_state=None,
        head_dim=D,
        lower_bound=-3.5,
        **opts,
    )


def follow(kind, state, slots, hk, parameter, weight, exact_pool, low_pool):
    """Advance the actual pool one more token, with the same routes."""
    from attn_gym import linear

    device = state.device
    live = IDS > 0
    before = state.cpu().clone()
    selected = IDS[live].long()
    history = before[selected]
    drift = {}
    if kind == "conv":
        x = torch.randn(N, H * D).to(BF)
        y = linear.causal_conv1d_decode(
            x.to(device), weight.to(device), state, state_indices=slots, activation=parameter
        )
        values = torch.cat((history, x[live, None]), 1)
        expected = values[:, 1:]

        def conv(dtype):
            result = (values.to(dtype) * weight.T.to(dtype)).sum(1)
            return F.silu(result) if parameter else result

        ref, low, low_state = conv(torch.float64), conv(FP), expected.float()
    else:
        dims = (H, D) if kind == "kda" else (H,)
        qkv = torch.randn(N, (2 * hk + H) * D).to(BF)
        gate, beta = torch.randn(1, N, *dims), torch.randn(1, N, H)
        a, bias = torch.randn(H) * 0.2, torch.randn(*dims) * 0.1
        op = getattr(linear, f"recurrent_{kind}_decode")
        kwargs = {"lower_bound": -3.5} if kind == "kda" else {}
        y = op(
            *(t.to(device) for t in (qkv, gate, beta, a, bias)),
            state,
            slots,
            scale=parameter,
            **kwargs,
        )[0]
        args = (
            qkv[live],
            gate[:, live],
            beta[:, live],
            a,
            bias,
            history,
            parameter,
            kwargs.get("lower_bound"),
        )
        ref, expected = reference(*args, torch.float64)
        low, low_state = reference(*args, FP)
        # Roll two independent CPU histories through the same storage cast.
        exact_args = (*args[:5], exact_pool[selected].to(state.dtype), *args[6:])
        low_args = (*args[:5], low_pool[selected].to(state.dtype), *args[6:])
        exact_y, exact_state = reference(*exact_args, torch.float64)
        fp32_y, fp32_state = reference(*low_args, FP)
        drift = {
            "trajectory_output": measure(y.cpu()[live], exact_y, fp32_y),
            "trajectory_state": measure(
                state.cpu()[selected], exact_state, fp32_state, state=True
            ),
        }
    if y.dtype != BF or torch.count_nonzero(y.cpu()[~live]):
        raise AssertionError("bad decode dtype or null output")
    old = before.clone()
    old[selected] = state.cpu()[selected]
    if not torch.equal(old, state.cpu()):
        raise AssertionError("decode overwrote an unrelated slot")
    if kind == "conv" and not torch.equal(old[selected], expected):
        raise AssertionError("decode convolution history changed")
    return {
        "decode_output": compare(y.cpu()[live], ref, low),
        "decode_state": compare(old[selected], expected.double(), low_state),
        **drift,
    }


@torch.no_grad()
def check(name, seed, *, titan=False, device="npu"):
    from attn_gym import linear

    torch.manual_seed(seed)
    kind = name.split("_")[0]
    dense = name.endswith("_dense")
    lengths = [1 if titan else 5] * N if dense else LENGTHS
    if name.endswith("_long"):
        lengths = [1, 0, 2, 0, 129, 7, 1025, 64, 5]
    boundaries = torch.tensor([0, *lengths]).cumsum(0).int()
    ends = boundaries.tolist()
    n = ends[-1]
    b, t = (N, lengths[0]) if dense else (1, n + 3)
    cu = None if dense else boundaries.to(device)
    slots, mask = IDS.to(device), INITIAL.to(device)
    hk = 1 if name.endswith("_grouped") else H
    conv = kind == "conv"
    cache = BF if conv or name.endswith("_bf16") else FP
    dims = (3, H * D) if conv else (H, D, D)
    storage = torch.randn(N + 2, dims[0] + 1, *dims[1:]).mul_(0.1).to(cache).to(device)
    pool = storage[:, :-1]
    guard = storage[:, -1].cpu().clone()
    fresh = IDS[(IDS > 0) & ~INITIAL].long()
    pool.index_fill_(0, fresh.to(device), torch.nan)
    before = pool.cpu().clone()
    kwargs = {"has_initial_state": mask, "cu_seqlens": cu, "kernel_options": {"backend": "fused"}}
    weight = None
    if conv:
        x = torch.randn(b, t, H * D + 16).to(BF)
        weight = (torch.randn(4, H * D) * 0.1).to(BF).T
        parameter = None if dense else "silu"
        args = x[..., : H * D].flatten(0, 1), weight
        result = linear.paged_causal_conv1d(
            x.to(device)[..., : H * D],
            weight.to(device),
            pool,
            slots,
            activation=parameter,
            **kwargs,
        )
        if not result.is_contiguous():
            raise AssertionError("expected contiguous convolution output")
    else:
        tensors = torch.randn(b * t, (2 * hk + H) * D).to(BF)
        shape = (H, D) if kind == "kda" else (H,)
        g = torch.randn(b * t, *shape) - (5.0 if name.endswith("_slow") else 0.0)
        if name.endswith("_long"):
            g.sub_(8.0)
        beta = torch.randn(b * t, H)
        raw = tensors, g, beta, 0.3 * torch.randn(H), 0.1 * torch.randn(*shape)
        args = project(kind, *raw, hk)
        parameter = D**-0.5 if titan or kind == "kda" else 0.17
        if titan:
            result = titan_prefill(kind, [x.to(device) for x in raw], pool, slots, mask, cu, hk)
        else:
            buf = torch.full((b, t, H + 1, D), -77.0, device=device, dtype=BF)
            out = buf[:, :, :H]
            if kind == "gdn":
                kwargs["scale"] = parameter
            inputs = [x.to(device).unflatten(0, (b, t)) for x in args]
            op = getattr(linear, f"paged_chunk_{kind}")
            result = op(*inputs, pool, slots, out=out, **kwargs)
            if result is not out or not torch.all(buf[:, :, H] == -77):
                raise AssertionError("output identity or guard changed")
            if not dense and not torch.all(out[:, n:] == -77):
                raise AssertionError("caller-owned inactive suffix changed")
    if result.device.type != device or result.dtype != BF or result.shape[:2] != (b, t):
        raise AssertionError("unexpected prefill output")
    value = result.flatten(0, 1)[:n].cpu()
    row_live = (IDS > 0).repeat_interleave(torch.tensor(lengths))
    if torch.count_nonzero(value[~row_live]):
        raise AssertionError("nonzero null route")
    actual = pool.cpu().clone()
    exact_y, exact_pool = scan(args, before, ends, torch.float64, parameter)
    low_y, low_pool = scan(args, before, ends, FP, parameter)
    written = IDS[(IDS > 0) & (torch.tensor(lengths) > 0)].long()
    check_mask = torch.ones(len(pool), dtype=torch.bool)
    if not conv:
        check_mask[written] = False
    if not torch.equal(actual[check_mask].double(), exact_pool[check_mask]):
        raise AssertionError("untouched slot, empty request, or exact convolution history changed")
    if not torch.equal(storage[:, -1].cpu(), guard):
        raise AssertionError("prefill wrote to inter-slot padding")
    decoded = follow(kind, pool, slots, hk, parameter, weight, exact_pool, low_pool)
    if not torch.equal(storage[:, -1].cpu(), guard):
        raise AssertionError("decode wrote to inter-slot padding")
    return {
        "output": measure(value[row_live], exact_y, low_y),
        "state": measure(actual[written], exact_pool[written], low_pool[written], state=True),
        **decoded,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 1234])
    parser.add_argument(
        "--torchtitan", action="store_true", help="exercise the upstream generation adapters"
    )
    args = parser.parse_args()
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
        "torchtitan": args.torchtitan,
        "cases": [],
    }
    names = (
        ["gdn", "gdn_grouped", "gdn_long", "kda", "kda_dense", "kda_long"]
        if args.torchtitan
        else CASES
    )
    for seed in args.seeds:
        for name in names:
            row = {"name": name, "seed": seed, "passed": False}
            try:
                row["metrics"] = check(name, seed, titan=args.torchtitan)
                row["passed"] = all(m["passed"] for m in row["metrics"].values())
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
