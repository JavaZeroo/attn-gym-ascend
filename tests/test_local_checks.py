# SPDX-License-Identifier: BSD-3-Clause
"""Run all local CPU oracles and check that wrong results fail."""

from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def checks():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
        import check_local_ops

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            yield check_local_ops
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("suite", ["base", "extended", "optional"])
def test_oracles(checks, suite):
    from extended_cases import cases as additional
    from optional_cases import cases as optional

    names = set()
    cases = {"base": checks.cases, "extended": additional, "optional": optional}[suite]
    for case in cases(42):
        assert case.name not in names
        names.add(case.name)
        dy, reference = checks.oracle(case, 42)
        assert reference[0].shape == dy.shape
        assert len(reference) == len(case.inputs) + 1
        assert all(torch.isfinite(y).all() for y in reference)
        for x, grad in zip(case.inputs.values(), reference[1:], strict=True):
            assert x.shape == grad.shape and x.dtype == grad.dtype
            assert torch.count_nonzero(grad), (case.name, grad.shape)
    if suite == "optional":
        assert {
            "turbo-cce-store1",
            "turbo-rms-silu",
            "turbo-residual-inject1",
            "turbo-conv",
            "turbo-gdn",
            "tile-rmsnorm",
            "tile-vision-rope",
        } <= names
        return
    if suite == "extended":
        assert {
            "indexer-kl-h4-pad16",
            "sfa-h8-pad16",
            "csa-r2-t6",
            "mhc-post",
            "residual-write",
            "qsa-block-logits",
            "compressor-d128",
            "compressor-d512",
            "compressed-kl-r1",
            "compressed-kl-r4",
            "dilated-conv-d2-t65",
            "dilated-conv-d8-t5",
        } <= names
        return
    assert {"gdn-bnsd", "kda-scan-h2", "indexer-prefix", "qsa-empty-row", "conv-graph"} <= names


def test_error_gates(checks):
    case = next(checks.cases(42))
    expected = torch.ones(4096)
    wrong = expected.clone()
    wrong[0] += 0.06
    assert not checks.compare(wrong, expected, case)["passed"]
    assert not checks.compare(expected * 0, expected * 0.001, case)["passed"]
    with pytest.raises(AssertionError, match="non-finite"):
        checks.compare(expected * float("nan"), expected, case)
    with pytest.raises(AssertionError, match="expected"):
        checks.compare(expected.half(), expected, case)


def test_accuracy_cannot_be_skipped_in_local_comparison(checks):
    from copy import deepcopy

    import benchmark_operators as bench

    ok = {"passed": True, "violations": 0, "rel_l2": 0.001}
    row = {
        "name": "kernel",
        "seed": 42,
        "inputs": {"x": [10, 2]},
        "metrics": {"out": ok, "d_x": ok},
        "passed": True,
        "digest": "abcdef",
        "rel_l2_limit": 0.02,
        "atol": 0.02,
        "rtol": 0.02,
        "timing": {
            "iterations": 5,
            "windows_us": [100, 100, 101],
            "memory": {"num_ooms": 0, "num_alloc_retries": 0},
        },
    }
    report = {
        "plugin": "dev",
        "runtime": {"device": "a5", "driver": "drv", "cann": "sdk", "versions": {"torch": "2"}},
        "plugin_sha256": "digest",
        "cases": [row],
        "timing_config": {"repeats": 3, "warmup": 1},
    }
    a = bench.local_run(report)
    trial = deepcopy(report)
    trial["cases"][0]["timing"]["windows_us"] = [201, 203, 205]
    b = bench.local_run(trial)
    assert not bench.compare([a], [b])["kernel/seed-42"]["passed"]
    trial["cases"][0]["digest"] = "changed"
    with pytest.raises(ValueError, match="input mismatch"):
        bench.compare([a], [bench.local_run(trial)])
    for bad in ({"passed": False}, {"metrics": {"out": ok}}, {"rel_l2_limit": 0.0001}):
        with pytest.raises(ValueError, match="failed"):
            bench.local_run({**report, "cases": [{**row, **bad}]})
    with pytest.raises(ValueError, match="duplicate"):
        bench.local_run({**report, "cases": [row, row]})


def test_operator_and_overlay_changes_invalidate_digest(checks, monkeypatch, tmp_path):
    import attn_gym_ascend

    package = tmp_path / "attn_gym_ascend"
    kernels = package / "ops"
    kernels.mkdir(parents=True)
    for name in ("fla_npu", "attn_gym_ascend_native"):
        prefix = tmp_path / f"{name}-prefix"
        (prefix / name).mkdir(parents=True)
        (prefix / name / "__init__.py").touch()
        monkeypatch.syspath_prepend(str(prefix))
    overlay = tmp_path / "fla_npu-prefix/fla_npu/opp/vendors/fla_npu_overlay_attn_gym_kda"
    overlay.mkdir(parents=True)
    monkeypatch.setattr(attn_gym_ascend, "__file__", str(package / "__init__.py"))
    (kernels / "op.py").write_text("x = 1")
    first = checks.plugin_digest()
    (kernels / "op.py").write_text("x = 2")
    second = checks.plugin_digest()
    (overlay / "kernel.o").write_bytes(b"new kernel")
    third = checks.plugin_digest()
    gdn = overlay.with_name("fla_npu_overlay_gdn921")
    gdn.mkdir()
    (gdn / "kernel.o").write_bytes(b"new GDN kernel")
    fourth = checks.plugin_digest()
    launcher = tmp_path / "attn_gym_ascend_native-prefix/attn_gym_ascend_native"
    (launcher / "libattn_gym_ascend.so").write_bytes(b"new launcher")
    assert len({first, second, third, fourth, checks.plugin_digest()}) == 5


def test_teacher_checks(checks):
    import check_teachers as teacher

    torch.manual_seed(42)
    by_device = list(teacher.cases(0, 1, "cpu"))
    assert len(by_device) == 5
    for name, (run, expected, digest) in by_device:
        assert digest and torch.isfinite(expected).all() and torch.count_nonzero(expected)
        teacher.compare(run() if name == "qsa" else expected.float(), expected)
        with pytest.raises(AssertionError):
            teacher.compare(expected.float() * 2, expected)
    # Every worker must test the same global inputs and the same dense target.
    for rank in (0, 1):
        torch.manual_seed(42)
        for name, (_, expected, digest) in teacher.cases(rank, 2, "cpu"):
            _, full, inputs = dict(by_device)[name]
            torch.testing.assert_close(expected, full)
            assert inputs == digest
