# SPDX-License-Identifier: BSD-3-Clause
"""Assemble the verified local Ascend 950 runtime into an offline wheelhouse."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from packaging.utils import parse_wheel_filename
from sources import A5_SHA256, A5_WHEEL, verify


def one(directory, prefix):
    (wheel,) = directory.glob(f"{prefix}-*.whl")
    return wheel


def assemble(work, level):
    expected = (work / "upstream/gym-version.txt").read_text().strip()
    gym = one(work / "gym", "attn_gym")
    if str(parse_wheel_filename(gym.name)[1]) != expected:
        raise ValueError(f"Expected Attention Gym {expected}")
    verify(work / "inputs" / A5_WHEEL, A5_SHA256)
    wheels = [
        gym,
        one(work / "dist", "attn_gym_ascend"),
        one(work / "local", "attn_gym_ascend_native"),
        work / "inputs" / A5_WHEEL,
    ]
    wheels.extend(
        p for p in (work / "downloads").glob("*.whl") if not p.name.startswith("triton_ascend-")
    )
    if level:
        wheels.append(one(work / "triton", "triton_ascend"))
    destination = work / "wheelhouse"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp) / "wheelhouse"
        folder.mkdir()
        versions, lines = {}, []
        for src in sorted(wheels, key=lambda p: p.name):
            name, version, *_ = parse_wheel_filename(src.name)
            if name in versions:
                raise ValueError(f"Multiple wheels for {name}")
            versions[name] = str(version)
            dest = folder / src.name
            shutil.copyfile(src, dest)
            with dest.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            lines.append(f"{name}=={version} --hash=sha256:{digest}\n")
        if level and versions.get("triton-ascend") != "3.6.0.post2+ascend950.cxx20":
            raise ValueError("Expected the local C++20 build of Triton-Ascend")
        if len(lines) != (38 if level else 36):
            raise ValueError(f"Unexpected package set: {sorted(versions)}")
        (folder / "requirements.txt").write_text("".join(lines))
        folder.rename(destination)
    print(f"Prepared {len(lines)} local wheels in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--level", type=int, choices=(0, 10), required=True)
    args = parser.parse_args()
    assemble(args.work, args.level)
