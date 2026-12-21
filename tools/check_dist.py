# SPDX-License-Identifier: BSD-3-Clause
"""Validate a Python wheel and source distribution against this checkout."""

import argparse
import configparser
import hashlib
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "attn_gym_ascend/**/*.py",
    "docs/*.md",
    "examples/*.py",
    "native/*.py",
    "native/*.sh",
    "native/*.txt",
    "native/*.toml",
    "native/*.json",
    "native/*.patch",
    "patches/**/*.patch",
    "tests/*.py",
    "tools/*.py",
    "*.md",
    "LICENSE",
    "LICENSES/*.txt",
    "NOTICE",
    "pyproject.toml",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_text(name, contents):
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in name, name)
    require(b"\0" not in contents, f"Unexpected binary in Python distribution: {name}")
    contents.decode("utf-8")


def check(directory):
    (wheel,) = directory.glob("attn_gym_ascend-[0-9]*.whl")
    (sdist,) = directory.glob("attn_gym_ascend-[0-9]*.tar.gz")
    require(wheel.name.endswith("-py3-none-any.whl"), "Expected a pure Python wheel")
    prefix = sdist.name.removesuffix(".tar.gz")
    require(wheel.name == f"{prefix}-py3-none-any.whl", "Wheel and sdist versions differ")

    expected = {p.relative_to(ROOT).as_posix() for pat in SOURCES for p in ROOT.glob(pat)}
    with tarfile.open(sdist) as archive:
        files = set()
        for member in archive:
            require(member.isfile(), f"Unexpected archive member: {member.name}")
            top, name = member.name.split("/", 1)
            require(top == prefix and name not in files, f"Unexpected entry: {member.name}")
            contents = archive.extractfile(member).read()
            check_text(name, contents)
            if name not in {".gitignore", "PKG-INFO"}:
                require(name in expected, f"Unexpected sdist file: {name}")
                require(contents == (ROOT / name).read_bytes(), f"Source changed: {name}")
            files.add(name)
        require(not expected - files, f"Missing sources: {sorted(expected - files)}")

    dist = f"{prefix}.dist-info"
    payload = {}
    for name in expected:
        if name.startswith("attn_gym_ascend/"):
            payload[name] = ROOT / name
        if name.startswith("LICENSES/") or name in ("LICENSE", "NOTICE"):
            payload[f"{dist}/licenses/{name}"] = ROOT / name
    metadata = {f"{dist}/{name}" for name in ("METADATA", "RECORD", "WHEEL", "entry_points.txt")}
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(set(names)) == len(names), "Duplicate wheel path")
        delta = set(names) ^ (set(payload) | metadata)
        require(not delta, f"Unexpected or missing wheel files: {sorted(delta)}")
        for name in names:
            contents = archive.read(name)
            check_text(name, contents)
            if name in payload:
                require(contents == payload[name].read_bytes(), f"Wheel differs: {name}")
        headers = BytesParser().parsebytes(archive.read(f"{dist}/METADATA"))
        require(headers["Name"] == "attn-gym-ascend", "Unexpected project")
        require(headers["Version"] == prefix.split("-", 1)[1], "Wrong package version")
        parser = configparser.ConfigParser()
        parser.read_string(archive.read(f"{dist}/entry_points.txt").decode())
        require(
            dict(parser["attn_gym.backends"]) == {"npu": "attn_gym_ascend.backend:register"},
            "Incorrect backend entry point",
        )
    for artifact in (sdist, wheel):
        print(hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
