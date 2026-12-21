# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the installed distribution, including discovery failures."""

from importlib.metadata import distribution

import pytest


def test_backend_entry_point():
    dist = distribution("attn-gym-ascend")
    actual = [(e.name, e.value) for e in dist.entry_points if e.group == "attn_gym.backends"]
    assert actual == [("npu", "attn_gym_ascend.backend:register")]


def test_registered_backends_and_count(capsys):
    from attn_gym import backends

    from attn_gym_ascend.__main__ import main, registered_ops

    names = registered_ops()
    expected = getattr(backends, "SUPPORTED_OPS", ("chunk_gdn", "chunk_kda"))
    assert names == sorted(expected)
    main(["--expect", str(len(names))])
    assert "Registration only" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Unexpected number"):
        main(["--expect", "999"])


def test_foreign_handler_is_not_counted(monkeypatch):
    from attn_gym import backends

    from attn_gym_ascend.__main__ import main, registered_ops

    monkeypatch.setattr(backends, "get_device_backend", lambda name, device: lambda: None)
    assert registered_ops() == []
    with pytest.raises(SystemExit, match="Unexpected number"):
        main([])


@pytest.mark.parametrize(
    "script", ["check_packed_layouts", "check_torchao", "compare_gather", "verify_stack"]
)
def test_example_help_without_npu(script, monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path

    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setattr(sys, "argv", [script, "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(examples / f"{script}.py"), run_name="__main__")
    assert result.value.code == 0
    assert "--output" in capsys.readouterr().out


def test_missing_revision_leaves_output_available(tmp_path, monkeypatch):
    import subprocess
    from argparse import Namespace
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import prepare_upstream

    def check_commit(repo, *args):
        if repo == "titan":
            raise subprocess.CalledProcessError(128, args)

    monkeypatch.setattr(prepare_upstream, "git", check_commit)
    output = tmp_path / "export"
    args = Namespace(gym="gym", titan="titan", level=10, torch215=True, output=output)
    with pytest.raises(ValueError, match=f"TorchTitan commit {prepare_upstream.MAIN}"):
        prepare_upstream.prepare(args)
    assert not output.exists()


def test_preflight_failure_gives_setup_hint(monkeypatch):
    import attn_gym_ascend.__main__ as cli

    def missing(*, full):
        assert full
        raise ModuleNotFoundError("torch_npu")

    monkeypatch.setattr(cli, "registered_ops", lambda: ["test"] * 16)
    monkeypatch.setattr(cli, "check_runtime", missing)
    with pytest.raises(SystemExit, match="torch_npu.*docs/native.md"):
        cli.main(["--expect", "16", "--check-runtime"])


def test_stock_summary_rejects_partial_or_failed_device_runs(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from verify_stack import public_counts

    cases = [{"op": "chunk_kda", "name": "kda", "passed": True}]
    reports = {"matrix": {"cases": cases}}
    with pytest.raises(ValueError, match="Missing"):
        public_counts(reports, stock=True)
    cases.append({"op": "chunk_gdn", "name": "gdn", "passed": False})
    with pytest.raises(ValueError, match="Failed"):
        public_counts(reports, stock=True)
    cases[-1]["passed"] = True
    assert public_counts(reports, stock=True) == {"chunk_gdn": 1, "chunk_kda": 1}


def test_file_level_attribution_is_retained():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    notice = (root / "NOTICE").read_text()
    for item in (
        "Copyright (c) 2025 Meta Platforms, Inc. and affiliates.",
        "Copyright (c) 2026 Tianjin University, Ltd.",
        "_delta_rule/gate.py",
        "kda/__init__.py",
        "kda/api.py",
        "kda/gate.py",
        "short_conv/api.py",
        "short_conv/validation.py",
        "aclnn_chunk_kda_bwd_v2.cpp",
        "chunk_kda_bwd_finalize_gate.h",
        "chunk_kda_bwd_finalize_vector.h",
        "chunk_kda_bwd_finalize.cpp",
    ):
        assert item in notice
    sparse = (root / "attn_gym_ascend/ops/sparse.py").read_text()
    assert "Meta Platforms, Inc. and affiliates." in sparse
    assert "Huawei Technologies Co., Ltd." in sparse
