# SPDX-License-Identifier: BSD-3-Clause
"""Make a local C++20 build of the pinned CPython 3.12 aarch64 Triton-Ascend wheel."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

# Same one-line change as Ascend/torchtitan-ascend at 400b991b,
# fixes/triton-ascend/TA-3-cxx20-launcher.patch. See NOTICE.
LAUNCHER = "triton/backends/ascend/utils.py"
VERSION = "3.6.0.post2"
TAG = "ascend950.cxx20"
WHEEL_SHA = "66d8c315fcd1ab619f38c6250b3d28868254c606b653c098d796f707da4b5400"
LAUNCHER_SHA = "dfa50124d3859170a57d3e1ca5e19ccea5dd58a48a08df30db14037290841479"


def payload(archive):
    """Include notices and libraries. Only wheel bookkeeping may change on repack."""
    entries = {}
    for member in archive.infolist():
        name = member.filename.replace(f"{VERSION}+{TAG}.dist-info/", f"{VERSION}.dist-info/")
        if member.is_dir() or name.endswith(
            (".dist-info/RECORD", ".dist-info/METADATA", ".dist-info/WHEEL")
        ):
            continue
        if name in entries:
            raise ValueError(f"Duplicate wheel path: {name}")
        with archive.open(member) as stream:
            entries[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return entries


def patch(data):
    if data.count(b"-std=c++17") != 1:
        raise ValueError("Expected one C++17 flag in the Ascend launcher")
    result = data.replace(b"-std=c++17", b"-std=c++20")
    if hashlib.sha256(result).hexdigest() != LAUNCHER_SHA:
        raise ValueError("Unexpected Triton-Ascend launcher content")
    return result


def build(original, output):
    with original.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WHEEL_SHA:
            raise ValueError("Expected the pinned triton-ascend CPython 3.12 aarch64 wheel")
    wheel = [sys.executable, "-m", "wheel"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run([*wheel, "unpack", original, "-d", work], check=True)
        source = work / f"triton_ascend-{VERSION}"
        launcher = source / LAUNCHER
        launcher.write_bytes(patch(launcher.read_bytes()))
        subprocess.run(
            [*wheel, "pack", source, "--local-version", TAG, "-d", work],
            env=dict(os.environ, SOURCE_DATE_EPOCH="1704067200"),
            check=True,
        )
        (artifact,) = work.glob("*.whl")
        with ZipFile(original) as before, ZipFile(artifact) as after:
            expected = payload(before)
            expected[LAUNCHER] = LAUNCHER_SHA
            if payload(after) != expected:
                raise ValueError("Unexpected payload change outside the Ascend launcher")
            (meta,) = [n for n in after.namelist() if n.endswith(".dist-info/METADATA")]
            if f"Version: {VERSION}+{TAG}\n" not in after.read(meta).decode():
                raise ValueError("The local build must carry a distinct version")
        output.mkdir(parents=True, exist_ok=True)
        dest = output / artifact.name
        with artifact.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"Verified local wheel {dest.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.original, args.output)
