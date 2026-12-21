# SPDX-License-Identifier: BSD-3-Clause
"""Inventory operator definitions and call sites in one or more source trees.

Uses Python ASTs. No target module is imported, so optional NPU, CUDA and
distributed dependencies cannot hide operators. A hit is a source location,
not a performance claim or evidence that a model ran that code.
"""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

PACKAGES = (
    "torchtitan",
    "torchtitan_recipes",
    "torchtitan_ascend",
    "torchtitan_ascend_recipes",
    "attn_gym_ascend",
)
NATIVE = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".cce")
EXTERNAL = (
    "torch_npu",
    "fsdp_turbo",
    "fla",
    "fla_npu",
    "cann_ops_nn",
    "cann_ops_transformer",
    "cann_ops_transformer_custom",
    "cannbot_dsl_ops",
    "tile_kernels",
    "torchao",
    "torchao_ascend",
    "vllm_ascend",
    "flash_attn",
    "deep_ep",
    "transformer_engine",
    "cutlass",
    "quack",
    "xformers",
)
FUSED_NAMES = re.compile(
    r"(^|_)(fused|flash|flex_attention|causal_conv1d|chunk_kda|chunk_gdn|"
    r"lightning_indexer|gather_attn|l2norm|gate_transform|varlen_attn|"
    r"scaled_dot_product_attention|grouped_mm|scaled_mm|rms_norm|"
    r"softmax_topk|sparse_attention|paged_attention)(_|$)",
    re.IGNORECASE,
)
DEFINERS = (
    "torch.library.custom_op",
    "torch.library.triton_op",
    "torch.library.define",
    "torch.library.impl",
    "torch.library.register_kernel",
    "torch.library.register_autograd",
    "torch.library.register_fake",
    "torch.library.register_vmap",
    "torch.library.register_torch_dispatch",
    "torch._custom_ops.custom_op",
    "torch._library.custom_ops.custom_op",
)
KERNELS = (
    "triton.jit",
    "triton.autotune",
    "cutlass.cute.kernel",
    "cutlass.cute.jit",
    "tilelang.jit",
)


def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return (name(node.value) + "." + node.attr).lstrip(".")
    if isinstance(node, ast.Subscript):
        return name(node.value)
    return ""


def tag(fn):
    leaf = fn.rsplit(".", 1)[-1]
    if fn in KERNELS:
        return "kernel"
    if leaf in ("local_compile", "inference_local_compile") or fn == "torch.compile":
        return "compile"
    if leaf == "_register_wgrad_fusion_rule":
        return "fusion-rule"
    if fn in DEFINERS or fn.endswith((".register_fake", ".register_autograd")):
        return "registration"
    if fn.startswith("torch.ops."):
        return "torch.ops"
    if fn.startswith("attn_gym_ascend."):
        return "plugin"
    if fn.startswith("attn_gym.") or ".attn_gym." in fn:
        return "attention-gym"
    if fn.partition(".")[0] in EXTERNAL:
        return "device-library"
    if fn.startswith("torch.") and (FUSED_NAMES.search(leaf) or leaf.startswith("_fused")):
        return "torch-kernel"
    if FUSED_NAMES.search(leaf) or leaf.startswith(("Fused", "FlashAttention")):
        return "candidate"
    return None


class Scanner(ast.NodeVisitor):
    def __init__(self, file):
        self.file = file
        self.scopes = [{}]
        self.parents = []
        self.hits = []

    def resolve(self, node):
        value = name(node)
        root, dot, tail = value.partition(".")
        for scope in reversed(self.scopes):
            if root in scope:
                return scope[root] + dot + tail
        return value

    def add(self, node, kind, symbol, detail=""):
        self.hits.append(
            {
                "path": self.file,
                "line": node.lineno,
                "scope": ".".join(self.parents),
                "kind": kind,
                "symbol": symbol,
                "detail": detail,
            }
        )

    def visit_ImportFrom(self, node):
        if node.module is None or node.level:
            return
        for alias in node.names:
            qualified = f"{node.module}.{alias.name}"
            self.scopes[-1][alias.asname or alias.name] = qualified
            if tag(qualified) in ("device-library", "plugin", "attention-gym"):
                self.add(node, "binding", qualified)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.asname:
                self.scopes[-1][alias.asname] = alias.name
            if alias.name.partition(".")[0] in EXTERNAL:
                self.add(node, "binding", alias.name)

    def visit_Assign(self, node):
        # Handles both namespaces (ops = torch.ops.aten) and specific overloads.
        self.generic_visit(node)
        self.bind_ops(node.targets, node.value)

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is not None:
            self.bind_ops([node.target], node.value)

    def bind_ops(self, targets, value):
        symbol = self.resolve(value)
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if symbol.startswith("torch.ops.") or symbol == "torch.ops":
                self.scopes[-1][target.id] = symbol
            elif any(target.id in scope for scope in self.scopes):
                # A reassignment can shadow a previous alias.
                self.scopes[-1][target.id] = target.id

    def definition(self, node):
        self.parents.append(node.name)
        self.scopes.append({})
        for deco in node.decorator_list:
            if not isinstance(deco, ast.Call):
                fn = self.resolve(deco)
                if tag(fn) in ("kernel", "compile"):
                    self.add(deco, tag(fn), fn)
                elif fn.endswith(".override"):
                    self.add(deco, "override", fn)
        self.generic_visit(node)
        self.scopes.pop()
        self.parents.pop()

    visit_FunctionDef = definition
    visit_AsyncFunctionDef = definition
    visit_ClassDef = definition

    def visit_Call(self, node):
        fn = self.resolve(node.func)
        kind = tag(fn)
        if fn.rsplit(".", 1)[-1] == "override":
            target = next((x.value for x in node.keywords if x.arg == "target"), None)
            if target is None and node.args:
                target = node.args[0]
            self.add(node, "override", fn, self.resolve(target) if target else "")
        elif kind in ("registration", "kernel", "compile", "fusion-rule") or fn.endswith(
            ".define"
        ):
            sig = ""
            if node.args and isinstance(node.args[0], ast.Constant):
                sig = str(node.args[0].value).split("(", 1)[0]
            if kind == "fusion-rule" and len(node.args) > 1:
                sig = self.resolve(node.args[1])
            elif kind == "compile" and not sig and node.args:
                sig = self.resolve(node.args[0])
            self.add(node, kind or "registration", fn, sig)
        elif kind:
            self.add(node, kind, fn)
        elif any(
            x.arg in ("impl", "fused")
            and isinstance(x.value, ast.Constant)
            and x.value.value in (True, "fused")
            for x in node.keywords
        ):
            self.add(node, "candidate", fn, "explicit fused option")
        self.generic_visit(node)


def scan(root):
    packages = [root / p for p in PACKAGES if (root / p).is_dir()]
    if not packages:
        raise ValueError(f"No recognized package under {root}")
    sites = []
    native = []
    files = 0
    for package in packages:
        for file in sorted(package.rglob("*")):
            path = file.relative_to(root)
            if {"test", "tests", "__pycache__"}.intersection(path.parts):
                continue
            if file.suffix in NATIVE:
                native.append(path.as_posix())
            if file.suffix != ".py" or not file.is_file():
                continue
            files += 1
            scanner = Scanner(path.as_posix())
            scanner.visit(ast.parse(file.read_text(encoding="utf-8"), filename=path.as_posix()))
            sites += scanner.hits
    sites.sort(key=lambda item: (item["path"], item["line"], item["symbol"]))
    return {
        "packages": [p.name for p in packages],
        "python_files": files,
        "native_files": native,
        "counts": dict(sorted(Counter(s["kind"] for s in sites).items())),
        "sites": sites,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trees", nargs="+", metavar="NAME=ROOT")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reports = {}
    for item in args.trees:
        key, sep, path = item.partition("=")
        if not sep or not key or not path or key in reports:
            parser.error("specify distinct NAME=ROOT source trees")
        reports[key] = scan(Path(path))
        print(key, reports[key]["python_files"], reports[key]["counts"])
    args.output.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
