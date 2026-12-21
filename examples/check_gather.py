# SPDX-License-Identifier: BSD-3-Clause
"""Compare public training gathers, LSE and all gradients to CPU FP64 and FP32."""

import argparse
import json
import statistics
import time
import traceback
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from attn_gym.sparse import AuxRequest, gather_attn
from attn_gym.testing.kda import assert_low_precision_accuracy
from benchmark_operators import input_digest, plugin_digest, runtime

BF = torch.bfloat16


@dataclass(frozen=True)
class Case:
    mode: str
    heads: int
    groups: int
    width: int
    keys: int
    slots: int
    window: int = 0
    sink: bool = False
    batch: int = 1
    packed: bool = False
    long_ids: bool = False
    tokens: int = 13


CASES = {
    "qsa": Case("separate", 24, 2, 256, 29, 39),
    "batched": Case("separate", 8, 2, 128, 17, 65, batch=2, long_ids=True),
    "gqa_window": Case("separate", 12, 3, 128, 17, 11, 7, True, packed=True),
    "mha": Case("separate", 4, 4, 64, 23, 15, long_ids=True),
    "wide": Case("separate", 16, 1, 512, 89, 65, tokens=33),
    "wide_window": Case("separate", 8, 2, 512, 33, 17, 5, True, packed=True, long_ids=True),
    "wide_mha": Case("separate", 2, 2, 512, 17, 7, batch=2),
    "gqa_sixteen": Case("separate", 32, 2, 128, 83, 129, sink=True),
    "gqa_small": Case("separate", 32, 2, 64, 47, 65, long_ids=True),
    "gqa_odd": Case("separate", 22, 2, 128, 37, 33, 5, True, packed=True),
    "qsa_sink": Case("separate", 24, 2, 256, 79, 65, sink=True, long_ids=True),
    "qsa_stride": Case("separate", 16, 2, 256, 33, 65, packed=True),
    "mla_wide": Case("mla", 16, 1, 512, 43, 35, sink=True),
    "mla_many": Case("mla", 16, 1, 128, 43, 35),
    "shared_wide": Case("shared", 16, 1, 256, 43, 33, 5, True),
    "shared_many": Case("shared", 16, 1, 128, 43, 33, 5, True),
    "shared_latent": Case("shared", 8, 1, 512, 43, 65),
    "kimi": Case("mla", 16, 1, 512, 31, 37),
    "kimi_packed": Case("mla", 8, 1, 512, 27, 17, packed=True, long_ids=True),
    "mla_window": Case("mla", 6, 1, 128, 16, 7, 5, True, packed=True),
    "compressed": Case("shared", 8, 1, 512, 35, 25, 5, True),
    "compressed_packed": Case("shared", 16, 1, 512, 37, 17, 64, True, packed=True),
    "shared": Case("shared", 5, 1, 128, 29, 33, batch=2),
    # The optimized pure-window path must return a gradient for the
    # independent empty sparse pool alongside d_q, d_lk and d_sink.
    "pure_window_one": Case("shared", 8, 1, 512, 0, 0, 1, True, tokens=65),
    "pure_window_128": Case("shared", 8, 1, 512, 0, 0, 128, True, tokens=256),
    "window": Case("shared", 4, 2, 128, 0, 0, 3, batch=2),
    "one_key": Case("separate", 8, 1, 128, 1, 1),
    "repeated_key": Case("separate", 4, 2, 64, 1, 8),
    "key_and_sink": Case("separate", 8, 2, 128, 1, 1, sink=True),
    "empty": Case("shared", 4, 1, 64, 0, 7, sink=True),
    "empty_slots": Case("shared", 4, 1, 128, 5, 0),
    "many_slots": Case("separate", 4, 1, 128, 79, 257, long_ids=True),
}


def make(case, seed):
    torch.manual_seed(seed)
    b, h, n, d, t, s = case.batch, case.heads, case.groups, case.width, case.tokens, case.keys

    def rand(*size):
        # Dense permuted views exercise layout normalization.
        return torch.randn(*size).to(BF).transpose(1, 2)

    inputs = {"q": rand(b, t, h, d), "sk": rand(b, s, n, d)}
    if case.window:
        inputs["lk"] = rand(b, t, n, d)
    if case.mode == "mla":
        inputs["qr"] = rand(b, t, h, 64)
    if case.mode != "shared":
        width = 64 if case.mode == "mla" else d
        inputs["sv"] = rand(b, s, n, width)
        if case.window:
            inputs["lv"] = rand(b, t, n, width)
    if case.sink:
        inputs["sink"] = torch.randn(h)
        inputs["sink"][0] = -torch.inf
        if case.mode == "mla":
            inputs["sink"] = inputs["sink"].to(BF)
    index_type = torch.int64 if case.long_ids else torch.int32
    ids = torch.randint(-3, s + 3, (b, t, case.slots), dtype=index_type)
    ids[:, 0, :] = -1
    if case.slots >= 5:
        ids[:, 1, :5] = torch.tensor([2, 2, 0, -1, 2])
        ids[:, 2, 1] = torch.iinfo(index_type).max
        ids[:, 2, 2] = torch.iinfo(index_type).min
    if s == 1:
        ids[:, 1:] = 0
    meta = {"ids": ids, "dy": rand(b, t, h, d)}
    if case.packed:
        meta["cu"] = torch.tensor([0, 3, 3, 6, t - 2], dtype=torch.int32)
        meta["cu_k"] = torch.tensor([0, 4, 6, 6, s - 2], dtype=torch.int32)
        meta["dy"][:, :, t - 2 :] = 0
        for name in ("sk", "sv"):
            if name in inputs:
                inputs[name][:, :, -2:] = torch.nan
    return inputs, meta


def runner(case, inputs, meta, device, dtype=None):
    xs = {k: x.to(device=device, dtype=dtype).detach().requires_grad_() for k, x in inputs.items()}
    aux = {k: t.to(device=device) for k, t in meta.items()}
    paired = case.mode == "mla"

    def pool(name, second):
        if name not in xs:
            return None
        return (xs[name], xs[second]) if paired else xs[name]

    def run():
        y, stats = gather_attn(
            pool("q", "qr"),
            pool("lk", "lv"),
            pool("sk", "sv"),
            aux["ids"],
            attention_sink=xs.get("sink"),
            sliding_window_size=case.window,
            cu_seqlens=aux.get("cu"),
            cu_seqlens_k=aux.get("cu_k"),
            scale=0.067,
            sparse_v=None if paired else xs.get("sv"),
            local_v=None if paired else xs.get("lv"),
            impl="reference" if dtype is not None else "fused",
            return_aux=AuxRequest(lse=True),
        )
        if dtype is None and (
            y.dtype != BF or stats.lse.dtype != torch.float32 or stats.lse.requires_grad
        ):
            raise AssertionError("invalid fused result or auxiliary dtype/gradient contract")
        grads = torch.autograd.grad(y, tuple(xs.values()), aux["dy"].to(y.dtype))
        outputs = {"output": y.detach(), "lse": stats.lse.detach()}
        outputs.update({"d_" + k: v for k, v in zip(xs, grads, strict=True)})
        return outputs

    return run


def check(name, actual, high, low):
    if actual.shape != high.shape:
        raise AssertionError(f"{name} has shape {actual.shape} vs {high.shape}")
    if name == "lse":
        if not torch.equal(actual.isneginf(), high.isneginf()):
            raise AssertionError("empty row LSE mismatch")
        mask = high.isfinite()
        torch.testing.assert_close(actual[mask].double(), high[mask], atol=2e-5, rtol=2e-5)
        return {"max_abs": float((actual[mask] - high[mask]).abs().max()) if mask.any() else 0.0}
    if not (
        torch.isfinite(actual).all() and torch.isfinite(high).all() and torch.isfinite(low).all()
    ):
        raise AssertionError(f"nonfinite output in {name}")
    if not high.numel():
        return {"max_abs": 0.0, "rel_l2": 0.0}
    err = (actual.double() - high).abs()
    peak = float(err.max())
    if torch.count_nonzero(high) == 0:
        if peak:
            raise AssertionError(f"{name} expected exact zero, got {peak}")
        return {"max_abs": 0.0, "rel_l2": 0.0}
    assert_low_precision_accuracy(actual, high, low, name)
    relative = float(err.norm() / high.norm())
    if relative > 0.006:
        raise AssertionError(f"{name} relative error {relative:.6g} exceeds 0.006")
    return {"max_abs": peak, "rel_l2": relative}


def time_steps(fn, count):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / (count * 1000))
    return {"median_us": statistics.median(samples), "windows_us": samples, "iterations": count}


def evaluate(case, seed, record, reference_only, iterations):
    inputs, meta = make(case, seed)
    record["input_sha256"] = input_digest({**inputs, **meta})
    high, low = (runner(case, inputs, meta, "cpu", dt)() for dt in (torch.float64, torch.float32))
    if reference_only:
        actual = low
    else:
        fn = runner(case, inputs, meta, "npu")
        actual = fn()
    active = case.tokens - 2 if case.packed else case.tokens
    for name in high:
        values = [tensor[name].cpu() for tensor in (actual, high, low)]
        if name in ("output", "lse", "d_q", "d_qr", "d_lk", "d_lv"):
            values = [x[:, :, :active] for x in values]
        record["metrics"][name] = check(name, *values)
    if iterations and not reference_only:
        record["forward_backward"] = time_steps(fn, iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 1234])
    parser.add_argument("--names", nargs="+", choices=CASES)
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    doc = {"reference_only": args.reference_only, "cases": []}
    if not args.reference_only:
        import torch_npu  # noqa: F401

        if not torch.npu.get_device_name(0).startswith("Ascend950"):
            raise RuntimeError("expected Ascend950")
        doc.update(
            runtime=runtime(), plugin_sha256=plugin_digest(), plugin=version("attn-gym-ascend")
        )
    for seed in args.seeds:
        for name in args.names or CASES:
            record = {
                "name": name,
                "seed": seed,
                "passed": False,
                "shape": asdict(CASES[name]),
                "metrics": {},
            }
            try:
                evaluate(CASES[name], seed, record, args.reference_only, args.iterations)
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
