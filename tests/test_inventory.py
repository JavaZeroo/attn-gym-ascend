# SPDX-License-Identifier: BSD-3-Clause
"""Decoupling checks run without TorchTitan, Triton-Ascend or a local NPU."""

import ast
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]


def test_plugin_has_no_framework_or_process_group_imports():
    for path in (ROOT / "attn_gym_ascend").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.Import):
                modules.extend(name.name for name in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
                if node.module == "torch":
                    modules.extend("torch." + item.name for item in node.names)
            for module in modules:
                assert not module.startswith(
                    ("torchtitan", "spmd_types", "torch.distributed", "torch_remat", "vllm")
                ), (path, module)


def test_scan_aliases_and_optional_backends(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from audit_fused_ops import scan

    tree = tmp_path / "torchtitan"
    tree.mkdir()
    (tree / "ops.py").write_text("""
import torch as t
import triton as tr
from torch_npu import npu_rms_norm as rms
from torchtitan.config import override as transform
from torchtitan.models.common.attn_gym import chunk_gdn
from attn_gym_ascend.ops.kda import fused_kda as raw
@tr.jit
def kernel(): pass
@t.library.custom_op('example::scale',mutates_args=())
def scale(): pass
@transform(target=Layer.Config)
def register():
    rms()
    raw()
    chunk_gdn()
""")
    (tree / "tests").mkdir()
    (tree / "tests" / "test.py").write_text("not python")
    (tree / "ops.cu").write_text("")
    report = scan(tmp_path)
    assert report["native_files"] == ["torchtitan/ops.cu"]
    assert report["python_files"] == 1
    assert report["counts"] == {
        "attention-gym": 1,
        "binding": 3,
        "device-library": 1,
        "kernel": 1,
        "override": 1,
        "plugin": 1,
        "registration": 1,
    }
    by_kind = {hit["kind"]: hit for hit in report["sites"]}
    assert by_kind["device-library"]["symbol"] == "torch_npu.npu_rms_norm"
    assert by_kind["override"]["detail"] == "Layer.Config"
    assert by_kind["registration"]["detail"] == "example::scale"
    with pytest.raises(ValueError, match="No recognized package"):
        scan(tree)


def test_operator_aliases_and_compiler_annotations_are_distinct(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from audit_fused_ops import scan

    tree = tmp_path / "torchtitan"
    tree.mkdir()
    (tree / "layer.py").write_text("""
import torch as t
from torchtitan.distributed import local_compile as opt
from torch._library.custom_ops import custom_op
aten = t.ops.aten
@opt("projection")
def layer(x):
    inner: object = aten.mm.default
    y = inner(x)
    inner = lambda z: z
    return inner(y)
@_register_wgrad_fusion_rule("MM", aten.mm.default)
def accumulate(): pass
@t.compile
def helper(): pass
@custom_op("paged_stash::reload", mutates_args=())
def reload(): pass
""")
    report = scan(tmp_path)
    assert report["counts"] == {"compile": 2, "fusion-rule": 1, "torch.ops": 1, "registration": 1}
    _, call, rule, _, op = report["sites"]
    assert op["detail"] == "paged_stash::reload"
    assert call["symbol"] == rule["detail"] == "torch.ops.aten.mm.default"
    assert call["scope"] == "layer"


def test_host_boundaries_are_independent_and_contiguous():
    from attn_gym_ascend.ops.graph import host_sequence_boundaries

    source = torch.arange(20, dtype=torch.int32)[::2]
    result = host_sequence_boundaries(source)
    assert result.device.type == "cpu" and result.is_contiguous()
    torch.testing.assert_close(result, source)
    result.zero_()
    assert source[-1] == 18
