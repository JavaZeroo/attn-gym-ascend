# SPDX-License-Identifier: BSD-3-Clause
"""Build the optional Ascend 950 training wheel from verified inputs."""

import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from build_launcher import compile_launcher
from sources import A5_WHEEL, ARCHIVES, REPOSITORIES, prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENDORS = {"kda": "fla_npu_overlay_attn_gym_kda", "gdn": "fla_npu_overlay_gdn921"}
OPS = {
    "kda": "chunk_kda_bwd",
    "gdn": (
        "chunk_gated_delta_rule_fwd,chunk_gated_delta_rule_bwd,chunk_gated_delta_rule_fwd_prepare,"
        "chunk_fwd_h,chunk_fwd_o,chunk_gdn_bwd_intra,chunk_gated_delta_rule_bwd_dhu,"
        "chunk_gated_delta_rule_bwd_finalize"
    ),
}
ABI = "torch_custom/fla_npu/fla_npu/_op_abi.py"
TBE = "op_impl/ai_core/tbe"
FINALIZE = "chunk_kda_bwd_finalize"
HEADER = f"{FINALIZE}/arch35/{FINALIZE}_vector.h"
INPUTS = [
    "CMakeLists.txt",
    "build.sh",
    "cmake",
    "common",
    "fla/ops/ascendc",
    "scripts",
    "torch_custom",
    "version.cmake",
    "version.info",
]


def export(cache, project, dest, *paths):
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", cache / project, "archive", REPOSITORIES[project][1], *paths],
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=archive, check=True)


def stage(cache, name, source):
    export(cache, name, source, *INPUTS)
    # Both projects use the same ABI checker as the reference build.
    export(cache, "abi", source, ABI)
    if name == "kda":
        for directory, patch in [
            (source, "kda.patch"),
            (source / "torch_custom/fla_npu/csrc", "launcher.patch"),
        ]:
            subprocess.run(["git", "apply", "--no-index", HERE / patch], cwd=directory, check=True)
    else:
        # The upstream checker misses FLA_STABLE_EXEC calls with a comment
        # before the symbol. Keep the check enabled and parse all eight calls.
        subprocess.run(
            ["git", "apply", "--no-index", HERE / "gdn-abi.patch"], cwd=source, check=True
        )
    deps = source / "third_party"
    for project in ("opbase", "catlass"):
        export(cache, project, deps / project)
    (deps / "pkg").mkdir()
    (deps / "makeself").mkdir()
    for key in ARCHIVES:
        archive = cache / Path(key).name
        if key.startswith("makeself/"):
            with tarfile.open(archive) as tar:
                for script in ("makeself.sh", "makeself-header.sh"):
                    member = tar.getmember("makeself-release-2.5.0/" + script)
                    if not member.isfile():
                        raise ValueError(f"Not a regular file: {script}")
                    dest = deps / "makeself" / script
                    dest.write_bytes(tar.extractfile(member).read())
                    dest.chmod(0o755)
        else:
            shutil.copyfile(archive, deps / "pkg" / archive.name)


def verify_objects(kernels, expected, *, compare):
    objects = {p.relative_to(kernels).as_posix(): p for p in kernels.rglob("*.o")}
    if not objects or set(objects) != set(expected):
        raise ValueError(f"Unexpected kernel set: {sorted(set(objects) ^ set(expected))}")
    if {p.with_suffix(".json") for p in objects.values()} != set(kernels.rglob("*.json")):
        raise ValueError(f"Mismatched object and JSON pairs in {kernels}")
    differences = []
    for key, path in objects.items():
        data = json.loads(path.with_suffix(".json").read_text())
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if data.get("binFileName") != path.stem or data.get("sha256") != checksum:
            raise ValueError(f"Kernel metadata mismatch: {key}")
        if checksum != expected[key]:
            differences.append(key)
    if differences and compare:
        raise ValueError(f"Different from CANN 9.2.1 reference: {differences}")
    print(f"{len(objects)} kernel manifests verified, {len(differences)} differ from reference")
    return differences


def check_launcher(fla, include):
    """Check the adapter compiled into this launcher, separate from FLA's own adapters."""
    checker = runpy.run_path(str(fla / "tools/op_abi_validate.py"))
    calls = checker["adapter_calls"](fla / "csrc/src/adapter")
    symbol = "aclnnChunkKdaBwdV2"
    if set(calls) != {symbol}:
        raise ValueError(f"Unexpected KDA launcher symbols: {sorted(calls)}")
    _, kinds = calls[symbol]
    if checker["WILDCARD"] in kinds:
        raise ValueError(f"Unclassified argument in {symbol}: {kinds}")
    signatures = checker["parse_headers"](include, {symbol})
    if symbol not in signatures:
        raise ValueError(f"Missing header for {symbol} in {include}")
    issues = checker["compare"](signatures[symbol], kinds)
    if issues:
        raise ValueError(f"Launcher ABI mismatch for {symbol}: {issues}")
    print(f"Verified {symbol} launcher ABI: {len(kinds)} arguments, no wildcards")


def build_vendor(source, name, jobs, compare):
    subprocess.run(
        [
            "bash",
            "build.sh",
            "--pkg",
            "--soc=ascend950",
            "--ops=" + OPS[name],
            "--vendor_name=fla_npu",
            f"-j{jobs}",
        ],
        cwd=source,
        check=True,
    )
    # Read the fresh CPack staging tree. Never execute the generated installer.
    directory = source / "build/_CPack_Packages"
    (vendor,) = directory.glob("**/packages/vendors/fla_npu_transformer")
    tbe = vendor / TBE
    if name == "kda":
        check_launcher(source / "torch_custom/fla_npu", vendor / "op_api/include/aclnnop")
        original = (
            source / "fla/ops/ascendc/kda" / FINALIZE / "op_kernel/arch35" / Path(HEADER).name
        )
        packaged = tbe / "fla_npu_transformer_impl/ascendc" / HEADER
        if original.read_bytes() != packaged.read_bytes():
            raise ValueError("KDA finalize header differs from the patched source")
    expected = json.loads((HERE / "reference.json").read_text())[name]
    verify_objects(tbe / "kernel/ascend950", expected, compare=compare)
    return vendor


def check_abi(cache, work, vendors):
    # Use the ABI checker and baseline from the pinned public wheel, without
    # importing FLA, initializing an NPU or modifying the Python environment.
    with zipfile.ZipFile(cache / A5_WHEEL) as wheel:
        suffix = "/fla_npu/_op_abi.py"
        (script,) = [p for p in wheel.namelist() if p.endswith(suffix)]
        base = script.removesuffix(suffix) + "/fla_npu/opp/vendors/fla_npu_transformer/"
        for path in wheel.namelist():
            if path.startswith(base) or path == script:
                wheel.extract(path, work)
    checker = runpy.run_path(str(work / script))
    issues = checker["compare_overlays_to_base"](vendors, work / base)
    if issues:
        raise ValueError("FLA-NPU ABI mismatch:\n" + "\n".join(issues))
    print("Both operator overlays passed the FLA-NPU ABI check")


def build(cache, work, output, jobs, compare):
    project = work / "wheel"
    package = project / "attn_gym_ascend_native"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Local Ascend 950 training support."""\n')
    vendors = []
    for name, folder in VENDORS.items():
        source = work / name
        stage(cache, name, source)
        if name == "kda":
            compile_launcher(
                source / "torch_custom/fla_npu/csrc", package / "libattn_gym_ascend.so"
            )
        vendor = build_vendor(source, name, jobs, compare)
        dest = project / "fla_npu/opp/vendors" / folder
        for link in vendor.rglob("*"):
            if link.is_symlink() and not link.resolve(strict=True).is_relative_to(vendor):
                raise ValueError(f"Vendor symlink escapes the build: {link}")
        shutil.copytree(vendor, dest)
        vendors.append(dest)
    check_abi(cache, work / "baseline", vendors)
    for file in ("LICENSE", "NOTICE"):
        shutil.copyfile(ROOT / file, project / file)
    shutil.copytree(ROOT / "LICENSES", project / "LICENSES")
    shutil.copyfile(HERE / "wheel.toml", project / "pyproject.toml")
    shutil.copyfile(HERE / "hatch_build.py", project / "hatch_build.py")
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", output],
        cwd=project,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument(
        "--compare-reference",
        action="store_true",
        help="also require exact CANN 9.2.1 device object hashes",
    )
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "aarch64"):
        parser.error("The native wheel requires Linux aarch64")
    if not os.environ.get("ASCEND_HOME_PATH"):
        parser.error("Source the CANN environment before building")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for tool in ("git", "tar", "bash", "cmake", "make", os.environ.get("CXX", "g++")):
        if not shutil.which(tool):
            parser.error(f"Missing {tool}")
    cache = args.cache.resolve()
    prepare(cache, download=False)
    with tempfile.TemporaryDirectory(prefix="attn-gym-build-") as tmp:
        build(cache, Path(tmp), args.output.resolve(), args.jobs, args.compare_reference)


if __name__ == "__main__":
    main()
