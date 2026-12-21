# SPDX-License-Identifier: BSD-3-Clause
"""A5 read-only paged attention versus FP64/FP32 and score regret on CPU."""

import argparse
import json
import statistics
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from attn_gym.mla import paged_mla_decode
from attn_gym.sparse import AuxRequest, PagedKV, paged_lightning_indexer, paged_sparse_decode
from attn_gym.testing.indexer import assert_paged_indexer_selection, make_paged_indexer_test_inputs
from attn_gym.testing.kda import assert_low_precision_accuracy
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs
from benchmark_operators import input_digest, plugin_digest, runtime

BF = torch.bfloat16
LSE = AuxRequest(lse=True)


def elapsed(run, count):
    if count == 0:
        return None
    for _ in range(5):
        run()
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(count):
            run()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / (count * 1000))
    return {"median_us": statistics.median(samples), "windows_us": samples}


def measure(got, high, low):
    if got.shape != high.shape or not torch.isfinite(got).all():
        raise AssertionError("nonfinite active output or incorrect shape")
    assert_low_precision_accuracy(got, high, low, "paged output")
    error = (got.double() - high.double()).abs()
    rms = float(error.norm() / high.double().norm().clamp_min(1e-20))
    if rms > 0.006:
        raise AssertionError(f"relative error {rms:.6g} exceeds 0.006")
    return {"rel_l2": rms, "max_abs": float(error.max())}


def compare(got, high, low):
    y, aux = got
    if y.dtype != BF or aux.lse.dtype != torch.float32:
        raise AssertionError("wrong dtype for paged output or LSE")
    result = measure(y.cpu(), high[0], low[0])
    ref = high[1].lse
    actual = aux.lse.cpu()
    if not torch.equal(actual.isneginf(), ref.isneginf()):
        raise AssertionError("empty row LSE mismatch")
    live = ref.isfinite()
    torch.testing.assert_close(actual[live], ref[live], rtol=2e-5, atol=2e-5)
    result["lse_max_abs"] = float((actual[live] - ref[live]).abs().max()) if live.any() else 0.0
    return result


def index(seed, device, iterations, *, positions=False, topk=8, heads=4, ratio=4):
    args = make_paged_indexer_test_inputs(
        (2, 0, 1, 4, 1),
        (4129, 0, 3, 9, 512),
        heads=heads,
        page_size=16,
        compress_ratio=ratio,
        device="cpu",
        tail=3,
        seed=seed,
    )
    pos = (
        torch.tensor([2**31 - 1, -1, 3, 0, 2, 3, 7, 10, 42, 88, 1], dtype=torch.int32)
        if positions
        else None
    )
    moved = [t.to(device) for t in args]
    current = None if pos is None else pos.to(device)

    def run():
        return paged_lightning_indexer(
            *moved, topk=topk, compress_ratio=ratio, query_positions=current
        )

    actual = run()
    assert_paged_indexer_selection(args, actual.cpu(), topk, ratio, pos)
    for t, ref in zip(moved, args, strict=True):
        torch.testing.assert_close(t.cpu(), ref, rtol=0, atol=0)
    return {
        "valid": int(actual.ge(0).sum()),
        "digest": input_digest({**named_inputs(args), "positions": pos}),
        "timing": elapsed(run, iterations),
    }


def named_inputs(items):
    return {str(i): t for i, t in enumerate(items)}


def mla(seed, device, iterations, *, heads=16, width=512, page=16, chunk=False):
    rng = torch.Generator().manual_seed(seed)
    lens = [1, 0, 1, 1] if not chunk else [3, 0, 2, 7]
    used = torch.tensor([3 * page + 1, 0, 1, 5 * page + 3], dtype=torch.int32)
    cu = torch.tensor([0, *lens]).cumsum(0, dtype=torch.int32)
    table = torch.randperm(24, generator=rng, dtype=torch.int32).reshape(4, 6)
    cache = torch.randn(24, page, width + 64, generator=rng).bfloat16()
    q = torch.randn(sum(lens), heads, width + 64, generator=rng).bfloat16()
    # Nonlogical pages contain NaNs. Both cache arguments are views into
    # the interleaved allocation that the serving layer owns.
    for row, n in enumerate(used.tolist()):
        active = (n + page - 1) // page
        cache[table[row, active:].long()] = torch.nan
        table[row, active:] = -1
        if n % page:
            cache[table[row, active - 1], n % page :] = torch.nan

    def call(q, c, table, cu, used, impl):
        return paged_mla_decode(
            q[..., :width],
            q[..., width:],
            c[..., :width],
            c[..., width:],
            table,
            cu,
            used,
            max_seqlen_q=max(lens),
            scale=0.073,
            kernel_options={"autotune": True},
            impl=impl,
            return_aux=LSE,
        )

    original = (q, cache, table, cu, used)
    high, low = [
        call(q.to(dt), cache.to(dt), table, cu, used, "reference")
        for dt in (torch.float64, torch.float32)
    ]
    data = [t.to(device) for t in original]

    def run():
        return call(*data, "fused")

    report = compare(run(), high, low)
    for t, ref in zip(data, original, strict=True):
        torch.testing.assert_close(t.cpu(), ref, rtol=0, atol=0, equal_nan=True)
    return {
        **report,
        "digest": input_digest(named_inputs(original)),
        "timing": elapsed(run, iterations),
    }


def sparse(
    seed,
    device,
    iterations,
    *,
    heads=24,
    width=256,
    topk=13,
    with_lengths=True,
    window=2,
    sink=True,
    chain=False,
    ratio=4,
):
    used = [7, 0, 31, 2189] if chain else [7, 0, 31, 217]
    lens = [3, 0, 2, 1]
    args = make_paged_sparse_decode_inputs(
        used,
        lens,
        heads=heads,
        kv_heads=2,
        head_dim=width,
        page_size=16,
        topk=topk,
        index_block_size=ratio,
        window_size=window,
        attention_sink=sink,
        topk_length=with_lengths,
        device="cpu",
        seed=seed,
    )
    kv = args.pop("kv")
    cache = torch.cat([kv.key_cache, kv.value_cache], -1).transpose(1, 2).contiguous()
    table = kv.block_table
    selected = args["indices"]
    if chain:
        idx = make_paged_indexer_test_inputs(
            lens, used, heads=4, page_size=16, device="cpu", seed=seed
        )
        moved = [x.to(device) for x in idx]
        selected = paged_lightning_indexer(*moved, topk=topk)
        assert_paged_indexer_selection(idx, selected.cpu(), topk, 4)
        args["indices"] = selected.cpu()
    elif topk:
        # Repeated slots count twice. Negative and out-of-range ids are
        # absent. Keep a hole, a visible selection and a stale block.
        selected[-1, :4] = torch.tensor([7, -1, 7, 2**31 - 1], dtype=torch.int32)
        selected[0, :] = -1
        if with_lengths:
            args["topk_length"][-1] = 4
            args["topk_length"][0] = -1

    def call(storage, table, opts, impl):
        k, v = storage.transpose(1, 2).chunk(2, -1)
        return paged_sparse_decode(kv=PagedKV(k, v, table), **opts, impl=impl, return_aux=LSE)

    def model(dt):
        opts = {
            k: t.to(dt) if isinstance(t, torch.Tensor) and t.is_floating_point() else t
            for k, t in args.items()
        }
        return call(cache.to(dt), table, opts, "reference")

    high, low = model(torch.float64), model(torch.float32)
    live = {k: t.to(device) if isinstance(t, torch.Tensor) else t for k, t in args.items()}
    if chain:
        live["indices"] = selected
    storage = cache.to(device)
    route = table.to(device)

    def run():
        return call(storage, route, live, "fused")

    report = compare(run(), high, low)
    for current, saved in [
        (storage, cache),
        (route, table),
        *((live[k], x) for k, x in args.items() if isinstance(x, torch.Tensor)),
    ]:
        torch.testing.assert_close(current.cpu(), saved, rtol=0, atol=0, equal_nan=True)
    return {
        **report,
        "digest": input_digest({**args, "table": table, "cache": cache}),
        "timing": elapsed(run, iterations),
    }


CASES = {
    "index_qsa": (index, {}),
    "index_positions": (index, {"positions": True, "ratio": 1, "heads": 8}),
    "index_large": (index, {"topk": 512}),
    "index_empty": (index, {"topk": 0}),
    "mla": (mla, {}),
    "mla_chunk": (mla, {"heads": 24, "page": 64, "chunk": True}),
    "mla_small": (mla, {"heads": 8, "page": 16, "width": 128, "chunk": True}),
    "qsa": (sparse, {}),
    "sparse_tokens": (sparse, {"ratio": 1, "width": 128, "window": 0, "sink": False}),
    "sparse_window": (sparse, {"ratio": 1, "width": 128, "window": 2**31, "sink": True}),
    "qsa_empty": (sparse, {"topk": 0, "window": 0, "with_lengths": False, "sink": False}),
    "qsa_small": (sparse, {"heads": 8, "width": 64, "with_lengths": False, "sink": False}),
    "qsa_index_chain": (
        sparse,
        {"topk": 512, "with_lengths": False, "window": 0, "sink": False, "chain": True},
    ),
}


@torch.no_grad()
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
            fn, options = CASES[name]
            record = {"name": name, "seed": seed, "passed": False}
            try:
                record.update(fn(seed, "npu", args.iterations, **options))
                record["passed"] = True
            except (AssertionError, RuntimeError, ValueError, ImportError, TypeError):
                record["error"] = traceback.format_exc()
                traceback.print_exc()
            doc["cases"].append(record)
            print(name, seed, record["passed"], flush=True)
            args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    if not all(row["passed"] for row in doc["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
