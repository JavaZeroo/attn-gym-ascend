# SPDX-License-Identifier: BSD-3-Clause
"""Report installed Attention Gym hooks without executing device kernels."""

import argparse
from importlib.metadata import PackageNotFoundError, version


def registered_ops():
    try:
        from attn_gym import backends
    except ImportError as exc:
        raise SystemExit(
            "Cannot import attn_gym.backends. Install the plugin-enabled Attention Gym "
            f"revision in README.md. Import error: {exc}"
        ) from exc
    hooks = getattr(backends, "SUPPORTED_OPS", ("chunk_gdn", "chunk_kda"))
    return sorted(
        name
        for name in hooks
        if getattr(backends.get_device_backend(name, "npu"), "__module__", "").startswith(
            "attn_gym_ascend."
        )
    )


def check_runtime(*, full):
    """Preflight for the two tested wheelhouses. Leave normal discovery CPU-safe."""
    import shutil
    import sysconfig
    from pathlib import Path

    import torch
    import torch_npu  # noqa: F401
    import fla_npu

    from ._native import _has_overlay, _load_library

    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        raise RuntimeError("Expected one visible Ascend 950 device")
    print("Device", torch.npu.get_device_name(0))
    print("Active FLA-NPU overlays", fla_npu.overlay_vendor_names())
    for vendor in ("fla_npu_overlay_attn_gym_kda", "fla_npu_overlay_gdn921"):
        if not _has_overlay(vendor):
            raise RuntimeError(
                f"Missing or inactive {vendor}. Install both local wheels in a fresh venv, "
                "remove FLA_NPU_OVERLAY_VENDOR overrides and restart Python."
            )
    _load_library()
    if not hasattr(torch.ops.attn_gym_ascend, "chunk_kda_bwd"):
        raise RuntimeError("Missing the attn_gym_ascend::chunk_kda_bwd launcher")
    if full:
        if version("triton-ascend") != "3.6.0.post2+ascend950.cxx20":
            raise RuntimeError("Use the C++20 Triton-Ascend build from native/build_stack.sh")
        if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
            raise RuntimeError("Install the development headers for this Python (Python.h)")
        for tool in ("ninja", "g++"):
            if not shutil.which(tool):
                raise RuntimeError(f"Missing {tool} on PATH for runtime compilation")
        import triton
        from cann_ops_transformer import ops

        for name in ("sparse_flash_mla", "sparse_flash_mla_grad"):
            if not hasattr(ops, name):
                raise RuntimeError(f"Missing cann_ops_transformer.ops.{name}")
        print("Triton", triton.__version__, "Triton-Ascend", version("triton-ascend"))
    print("Runtime preflight passed. Run examples/verify_stack.py for device checks.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", type=int, help="require this many registered NPU handlers")
    parser.add_argument(
        "--check-runtime", action="store_true", help="also check the reference Ascend 950 stack"
    )
    args = parser.parse_args(argv)
    ops = registered_ops()
    for package in ("attn-gym", "attn-gym-ascend", "attn-gym-ascend-native"):
        try:
            value = version(package)
        except PackageNotFoundError:
            value = "not installed"
        print(package, value)
    print(f"{len(ops)} registered NPU handlers")
    print(*ops, sep="\n")
    if not ops or (args.expect is not None and len(ops) != args.expect):
        raise SystemExit("Unexpected number of registered NPU handlers")
    if args.check_runtime:
        try:
            check_runtime(full=len(ops) > 2)
        except (ImportError, PackageNotFoundError, OSError, RuntimeError) as error:
            raise SystemExit(f"Runtime preflight failed: {error}. See docs/native.md.") from error
    else:
        print("Registration only. See docs/native.md before training on Ascend 950.")


if __name__ == "__main__":
    main()
