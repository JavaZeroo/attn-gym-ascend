"""Exercise the real CPU references and the failure paths of the A5 checks."""

import random
from copy import deepcopy
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def runners():
    # The scripts also run from a source checkout without installing examples.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
        import benchmark_operators
        import check_operators

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            yield check_operators, benchmark_operators
        finally:
            torch.set_num_threads(threads)


def test_reference_matrix(runners):
    checks, bench = runners
    seen = set()
    for op in checks.OPS:
        samples = list(checks.cases(op, 42))
        assert samples and all(case.op == op for case in samples)
        for case in samples:
            assert case.name not in seen
            seen.add(case.name)
            result = checks.evaluate(case, "cpu", 42, reference=True)
            keys = {"output"}
            if op != "lightning_indexer":
                keys.update(case.tensors)
            if op == "gather_attn":
                keys.add("lse")
            assert set(result) == keys
            assert all(torch.isfinite(value).all() for value in result.values())
        clone = next(checks.cases(op, 42))
        assert bench.input_digest(clone.tensors) == bench.input_digest(samples[0].tensors)


def test_rotating_offsets_keeps_values_and_changes_identity(runners, monkeypatch):
    from attn_gym import linear

    checks, _ = runners
    seen = []
    original = linear.causal_conv1d

    def track(*args, **kw):
        seen.append(kw["cu_seqlens"])
        return original(*args, **kw)

    monkeypatch.setattr(linear, "causal_conv1d", track)
    case = next(c for c in checks.cases("causal_conv1d", 42) if c.tokens == 65)
    forward, _ = case.prepare("cpu", reference=True, rotate_offsets=True)
    outputs = [forward()[0] for _ in range(3)]
    assert seen[0] is seen[2] and seen[0] is not seen[1]
    assert torch.equal(seen[0], seen[1]) and torch.equal(outputs[0], outputs[1])


def test_forward_modes_check_timed_outputs_without_gradients(runners):
    checks = runners[0]
    for name in ("chunk_kda", "chunk_gdn", "causal_conv1d", "l2norm", "gate_transform"):
        case = next(checks.cases(name, 42))
        expected = checks.evaluate(case, "cpu", 42, reference=True)
        result = checks.check_inference(case, expected, device="cpu")
        assert set(result) == {"no_grad/output", "inference/output"}
        assert all(r["passed"] for r in result.values())


def test_checkpoint_replay_requires_identical_conv_outputs(runners):
    checks = runners[0]
    case = next(c for c in checks.cases("causal_conv1d", 42) if c.options["activation"])
    expected = checks.evaluate(case, "cpu", 42, reference=True)
    for match in (False, True):
        training = expected["output"].clone()
        if not match:
            training.view(-1)[0] += 1
        report = checks.check_inference(case, expected, device="cpu", training_output=training)
        assert all(m["same_as_training"] == m["passed"] == match for m in report.values())


def test_performance_requires_matching_inference_and_training_inputs(runners):
    checks, bench = runners
    case = next(checks.cases("causal_conv1d", 2026, timing=True))
    digests = {}
    results = checks.evaluate(case, "cpu", 2026, reference=True, digests=digests)
    assert set(digests) == {"forward", "forward_backward"}
    assert digests["forward"] == bench.input_digest({**case.tensors, **case.options})
    assert digests["forward"] != digests["forward_backward"]
    run = _record()
    record = run["cases"].pop("example")
    run["config"]["seed"] = 2026
    run["runtime"]["gdn_fix"] = None
    for phase, digest in digests.items():
        run["cases"][f"{case.name}/{phase}"] = dict(
            record,
            op=case.op,
            digest=digest,
            inputs={k: list(t.shape) for k, t in case.tensors.items()},
        )
    metrics = {k: {"passed": True} for k in results}
    metrics.update(checks.check_inference(case, results, device="cpu"))
    accuracy = {
        "timing_cases": True,
        "inference": True,
        "plugin_sha256": run["plugin_sha256"],
        "versions": {"attn-gym-ascend": run["plugin"]},
        "runtime": deepcopy(run["runtime"]),
        "cases": [
            {
                "seed": 2026,
                "name": case.name,
                "digests": digests,
                "op": case.op,
                "results": metrics,
                "passed": True,
            }
        ],
    }
    assert all(r["passed"] for r in bench.compare([run], [run], accuracy=accuracy).values())
    for attr, changed in [
        ("inference", False),
        ("plugin_sha256", "different"),
        ("runtime", {**run["runtime"], "cann": "different"}),
        ("runtime", {**run["runtime"], "driver": "different"}),
        ("cases", []),
    ]:
        with pytest.raises(ValueError):
            bench.compare([run], [run], accuracy={**accuracy, attr: changed})
    for key in ("no_grad/output", "weight"):
        removed = metrics.pop(key)
        with pytest.raises(ValueError, match="missing"):
            bench.compare([run], [run], accuracy=accuracy)
        metrics[key] = removed
    metrics["x"]["passed"] = False
    with pytest.raises(ValueError, match="failed"):
        bench.compare([run], [run], accuracy=accuracy)
    metrics["x"]["passed"] = True
    digests["forward_backward"] = "wrong upstream gradient"
    with pytest.raises(ValueError, match="mismatched"):
        bench.compare([run], [run], accuracy=accuracy)


def test_kda_matrix_includes_multi_task_and_strong_decay(runners):
    checks, _ = runners
    cases = {c.tokens: c for c in checks.cases("chunk_kda", 42, extended=True)}
    assert not cases[66].tensors["gate"].any()
    assert cases[321].tensors["gate"].amin() < -4.9
    assert cases[1024].options["cu_seqlens"].tolist() == [0, 31, 256, 256, 769, 1024]
    assert cases[1024].tensors["q"].size(2) == 8
    assert "cu_seqlens" not in cases[4096].options


def test_long_context_matrix_uses_dense_and_packed_layouts(runners, monkeypatch):
    import operator_cases

    # Inspect the schedules without allocating 64K-token inputs on a CI worker.
    def shape(op, tokens, heads, cu, rng):
        return op, tokens, heads, cu

    monkeypatch.setattr(operator_cases, "chunk_case", shape)
    for op in operator_cases.CHUNKS:
        matrix = list(operator_cases.long_context_cases(op, 42))
        assert [n for _, n, _, _ in matrix] == [8192, 8193, 16384, 32768, 65536]
        assert any(cu is None for _, _, _, cu in matrix)
        assert any(cu and len(set(cu)) < len(cu) for _, _, _, cu in matrix)
        for name, n, h, cu in matrix:
            assert name == op and n * h <= 8193 * 8
            if cu:
                assert cu == sorted(cu) and cu[0] == 0 and cu[-1] == n
    with pytest.raises(ValueError, match="chunk"):
        next(operator_cases.long_context_cases("l2norm", 42))


@pytest.mark.parametrize("op", ["chunk_gdn", "chunk_kda", "causal_conv1d"])
def test_recycled_metadata_checks_original_and_updated_gradients(runners, op):
    checks = runners[0]
    cases = [c for c in checks.cases(op, 42) if c.tokens == 257]
    assert len(cases) == (2 if op == "causal_conv1d" else 1)
    for case in cases:
        results = checks.check_offset_updates(case, 42, device="cpu")
        assert {k.split("/")[0] for k in results} == {"original", "reused", "updated"}
        assert len(results) == (len(case.tensors) + 1) * 3
        assert all(r["passed"] for r in results.values())


def test_absolute_and_relative_errors_are_both_enforced(runners):
    measure = runners[0].measure
    zero = torch.zeros(1024)
    # Small absolute error can hide a bad gate gradient.
    assert not measure("gate", zero, zero + 1e-4, "chunk_gdn")["passed"]
    # Small relative L2 can hide a corrupted single token.
    ref = zero + 1
    bad = ref.clone()
    bad[0] += 0.1
    assert not measure("output", bad, ref, "chunk_kda")["passed"]
    with pytest.raises(AssertionError, match="non-finite"):
        measure("q", zero, zero * float("inf"), "chunk_gdn")
    with pytest.raises(AssertionError, match="expected"):
        measure("output", zero.half(), zero, "l2norm")


def test_index_sets_ignore_order_but_keep_sentinels_and_duplicates(runners):
    measure = runners[0].measure
    ids = torch.tensor([[[2, 0, -1], [4, 1, 0]]], dtype=torch.int32)
    result = ids.flip(-1)
    assert measure("output", result, ids, "lightning_indexer")["passed"]
    result[0, 0, 0] = 0
    assert measure("output", result, ids, "lightning_indexer")["mismatched_rows"] == 1


def _record():
    return {
        "runtime": {"device": "a5", "driver": "drv", "cann": "sdk", "versions": {"torch": "2"}},
        "config": {"repeats": 3},
        "plugin": "base",
        "plugin_sha256": "source",
        "cases": {
            "example": {
                "digest": "inputs",
                "samples_us": [99, 100, 101],
                "memory": {"num_ooms": 0, "num_alloc_retries": 0},
            }
        },
    }


def test_performance_uses_raw_medians_and_noise_floor(runners):
    bench = runners[1]
    base = _record()
    candidate = deepcopy(base)
    candidate["plugin"] = "new"
    case = candidate["cases"]["example"]
    case["median_us"] = 1  # Ignore cached summaries when checking regressions.
    case["samples_us"] = [109, 110, 500]
    assert bench.compare([base], [candidate])["example"]["passed"]
    case["samples_us"] = [109, 111, 112]
    assert not bench.compare([base], [candidate])["example"]["passed"]
    assert bench.compare([base], [candidate], floor_us=12)["example"]["passed"]


@pytest.mark.parametrize(
    "invalid", ["device", "config", "digest", "case", "missing", "nan", "retry", "unknown"]
)
def test_incomparable_benchmarks_never_pass(runners, invalid):
    bench = runners[1]
    base, other = _record(), _record()
    case = other["cases"]["example"]
    if invalid == "device":
        other["runtime"]["device"] = "other"
    elif invalid == "config":
        other["config"]["warmup"] = 1000
    elif invalid == "digest":
        case["digest"] = "changed"
    elif invalid == "case":
        other["cases"].clear()
    elif invalid == "missing":
        case["samples_us"].pop()
    elif invalid == "nan":
        case["samples_us"][0] = float("nan")
    elif invalid == "retry":
        case["memory"]["num_alloc_retries"] = 1
    elif invalid == "unknown":
        case["memory"]["num_ooms"] = None
    with pytest.raises(ValueError):
        bench.compare([base], [other])


def test_decoder_guards_warmup_precision_and_measured_step_time(runners):
    from compare_decoder import compare

    base = {
        "runtime": {"device": "a5"},
        "family": "kimi",
        "hybrid": None,
        "split_kda": True,
        "seq_len": 512,
        "weights": "weights",
        "batch": "batch",
        "plugin": "old",
        "warmup": 1,
        "memory": {
            "allocated": 8,
            "reserved": 16,
            "active": 8,
            "num_alloc_retries": 0,
            "num_ooms": 0,
        },
        "steps": [
            {"step": 1, "warmup": True, "ms": 100, "loss": 1, "grad_norm": 0.1},
            {"step": 2, "warmup": False, "ms": 10, "loss": 0.75, "grad_norm": 0.2},
        ],
    }
    new = deepcopy(base)
    new["plugin"] = "new"
    new["steps"][0]["ms"] = 900
    assert compare([base], [new], exact=True)["passed"]
    new["steps"][0]["grad_norm"] = 0.101
    assert compare([base], [new])["passed"]
    assert not compare([base], [new], exact=True)["passed"]
    new["steps"][1]["loss"] = 0.9
    new["steps"][1]["ms"] = 12
    failed = compare([base], [new])
    assert not failed["timing_passed"]
    assert failed["loss"]["first_failure"]["step"] == 2
    for key in ("batch", "weights", "split_kda", "runtime"):
        with pytest.raises(ValueError, match="mismatch"):
            compare([base], [{**new, key: "changed"}])
    with pytest.raises(ValueError, match="step count"):
        compare([base], [{**new, "steps": new["steps"][:1]}])
    new["steps"][1]["grad_norm"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        compare([base], [new])


def test_repeat_check_includes_saved_graph_and_fresh_forward(runners):
    from check_kda_repeats import check

    small = next(runners[0].cases("chunk_kda", 42))
    dy = torch.ones_like(small.tensors["v"])
    assert not check(small, dy, 2, 3, device="cpu")

    class UnstableBackward(torch.autograd.Function):
        count = 0

        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            UnstableBackward.count += 1
            return grad * UnstableBackward.count

    class BadCase:
        tensors = ("q", "k", "v")

        @staticmethod
        def prepare(device, reference):
            xs = tuple(torch.ones_like(dy, requires_grad=True) for _ in range(3))
            return lambda: (UnstableBackward.apply(xs[0]) + xs[1] + xs[2], None), xs

    errors = check(BadCase(), dy, 2, 3, device="cpu")
    assert len(errors) == 5
    assert {item["phase"] for item in errors} == {"same_forward", "fresh_forward"}
    assert {item["tensor"] for item in errors} == {"q"}


def test_packed_text_never_predicts_across_a_document_boundary(runners):
    from check_c4 import packed_batches

    def docs():
        return (list(range(start, start + 40)) for start in range(0, 2000, 100))

    batches = packed_batches(docs(), 10, 32, random.Random(42))
    assert torch.equal(batches["labels"], batches["ids"] + 1)
    assert batches["cut"].unique().numel() > 1
    for i, cut in enumerate(batches["cut"]):
        left, right = batches["ids"][i].split([int(cut), 32 - int(cut)])
        assert (left // 100 == 2 * i).all()
        assert (right // 100 == 2 * i + 1).all()
    with pytest.raises(ValueError, match="not enough"):
        packed_batches(docs(), 11, 32, random.Random(42))


def test_text_alignment_rejects_bad_metrics_and_mismatched_windows(runners):
    from check_c4 import compare

    base = {
        "runtime": {"device": "a5"},
        "config": {"steps": 2, "holdout": 1},
        "weights": "initial",
        "batch": "ordered",
        "cuts": [10, 3, 7],
        "vocab": 2020,
        "before": [7.0],
        "after": [4.0],
        "steps": [
            {"step": 1, "loss": 6.0, "grad_norm": 1.0},
            {"step": 2, "loss": 5.0, "grad_norm": 0.5},
        ],
    }
    assert compare(base, base, exact=True)["passed"]
    candidate = deepcopy(base)
    candidate["steps"][1]["loss"] += 1e-5
    assert compare(base, candidate)["passed"]
    result = compare(base, candidate, exact=True)
    assert not result["passed"] and result["loss"]["first_difference"] == 2
    assert not compare(base, {**candidate, "after": [4.2]})["passed"]
    assert not compare(base, {**candidate, "after": [7.0]})["improved"]
    with pytest.raises(ValueError, match="cuts"):
        compare(base, {**candidate, "cuts": [10, 3, 11]})
    with pytest.raises(ValueError, match="window"):
        compare(base, {**candidate, "after": []})
    candidate["steps"][0]["grad_norm"] = 1.1
    assert not compare(base, candidate)["grad_norm"]["passed"]
    candidate["steps"][0]["grad_norm"] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        compare(base, candidate)


def test_gather_abba_requires_identical_inputs_and_geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from compare_gather import summarize

    runs = [
        {
            "arm": arm,
            "input_sha256": "same",
            "geometry": [128, 8, False],
            "forward_backward": {"median_us": duration},
        }
        for arm, duration in zip("ABBA", (100, 50, 60, 120), strict=True)
    ]
    summary = summarize(runs)
    assert summary["delta_pct"] == -50
    assert summary["pair_delta_pct"] == [-50, -50]
    for key, value in [("arm", "B"), ("input_sha256", "changed"), ("geometry", [128, 4, False])]:
        with pytest.raises(ValueError):
            summarize([{**runs[0], key: value}, *runs[1:]])
    with pytest.raises(ValueError, match="finite positive"):
        summarize([*runs[:3], {**runs[3], "forward_backward": {"median_us": float("nan")}}])


def test_custom_version_files_are_optional_for_accuracy(runners, monkeypatch, tmp_path):
    import hashlib
    from types import SimpleNamespace

    bench = runners[1]
    for key in ("ASCEND_HOME_PATH", "ATTN_GYM_CANN_VERSION_FILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ATTN_GYM_DRIVER_VERSION_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(get_device_name=lambda _: "a5"), raising=False
    )
    info = bench.runtime()
    assert info["driver"] is None and info["cann"] is None
    with pytest.raises(ValueError, match="driver"):
        bench.require_timing_runtime(info)
    for key in ("driver", "cann"):
        path = tmp_path / key
        path.write_text(key)
        monkeypatch.setenv(f"ATTN_GYM_{key.upper()}_VERSION_FILE", str(path))
        assert bench.runtime()[key] == hashlib.sha256(key.encode()).hexdigest()
    bench.require_timing_runtime(bench.runtime())


@pytest.mark.parametrize("field", ["lse", "no_grad/lse", "inference/lse"])
def test_gather_timing_needs_every_auxiliary_result(runners, field):
    bench = runners[1]
    run = _record()
    run["config"]["seed"] = 42
    run["runtime"]["gdn_fix"] = None
    run["cases"]["window/forward"] = dict(run["cases"].pop("example"), op="gather_attn")
    metrics = {
        prefix + name: {"passed": True}
        for prefix in ("", "no_grad/", "inference/")
        for name in ("output", "lse")
    }
    row = dict(
        op="gather_attn",
        name="window",
        passed=True,
        seed=42,
        results=metrics,
        digests={"forward": "inputs"},
    )
    accuracy = dict(
        timing_cases=True,
        inference=True,
        runtime=deepcopy(run["runtime"]),
        plugin_sha256=run["plugin_sha256"],
        versions={"attn-gym-ascend": run["plugin"]},
        cases=[row],
    )
    bench.require_accuracy(run, accuracy)
    metrics.pop(field)
    with pytest.raises(ValueError, match="missing forward check"):
        bench.require_accuracy(run, accuracy)


@pytest.mark.parametrize("stock", [True, False])
def test_stack_summary_reads_the_ordinary_accuracy_report(runners, monkeypatch, tmp_path, stock):
    """Run the real matrix CLI and summary writer, with device calls replaced."""
    import json
    import sys
    from types import SimpleNamespace

    import verify_stack

    checks = runners[0]
    info = {"device": "Ascend950", "driver": "driver1", "cann": "sdk1"}
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(set_device=lambda _: None, get_device_name=lambda _: info["device"]),
        raising=False,
    )
    monkeypatch.setattr(checks, "runtime", lambda: info)
    monkeypatch.setattr(checks, "plugin_digest", lambda: "plugin")
    monkeypatch.setattr(checks, "version", lambda _: "test")
    monkeypatch.setattr(checks, "cases", lambda op, *a, **kw: [SimpleNamespace(name=op, tokens=1)])
    monkeypatch.setattr(checks, "check", lambda *a, **kw: {"output": {"passed": True}})

    def execute(command, *, cwd, check):
        if "--output" not in command:
            return
        path = Path(command[command.index("--output") + 1])
        if path.stem == "matrix":
            monkeypatch.setattr(sys, "argv", [str(arg) for arg in command[2:]])
            checks.main()
            return
        names = verify_stack.STATEFUL.get(path.stem, {"extra": ""})
        rows = [{"name": name, "passed": True, "steps": [{}] * 4} for name in names]
        path.write_text(json.dumps({"cases": rows, "runtime": info, "plugin_sha256": "plugin"}))

    monkeypatch.setattr(verify_stack, "subprocess", SimpleNamespace(run=execute))
    output = tmp_path / "results"
    verify_stack.verify(output, stock)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["runtime"] == info and summary["plugin_sha256"] == "plugin"
    assert len(summary["public_cases_by_operator"]) == (2 if stock else 16)
