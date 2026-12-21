# SPDX-License-Identifier: BSD-3-Clause
"""Fetch pinned inputs or verify an existing native build cache. No installation."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

FLA = "https://github.com/flashserve/flash-linear-attention-npu.git"
REPOSITORIES = {
    "kda": (FLA, "206898bc190552b7d59d1a3e8c1984a55fffba0c"),
    "gdn": (FLA, "f48ffa591cc87415a567a42461e495d5a116a8da"),
    "abi": (FLA, "4c34788ac3b03bcbff45acfd1b8a9a47313f2616"),
    "opbase": ("https://gitcode.com/cann/opbase.git", "c8cfc45e350d4e07cd8cab8448d3b40f9727ea4c"),
    "catlass": (
        "https://gitcode.com/cann/catlass.git",
        "41bf90da655bba3c66d0acd7e00abe33960ecfd6",
    ),
}
ARCHIVES = {
    "abseil-cpp/releases/download/20230802.1/abseil-cpp-20230802.1.tar.gz": "987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed",
    "json/releases/download/v3.11.3/include.zip": "a22461d13119ac5c78f205d3df1db13403e58ce1bb1794edc9313677313f4a9d",
    "protobuf/releases/download/v25.1/protobuf-25.1.tar.gz": "9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42",
    "eigen/releases/download/5.0.0-h0.trunk/eigen-5.0.0.tar.gz": "93f7f0462988b934e632a9fba58af55192ffceae38e8f46233f4f62cb1e79370",
    "makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz": "bfa730a5763cdb267904a130e02b2e48e464986909c0733ff1c96495f620369a",
}
A5_WHEEL = (
    "flash_linear_attention_npu_a5-26.11.0.dev20261207+db3d36b-py3-none-manylinux_2_34_aarch64.whl"
)
A5_URL = "https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/flash-linear-attention-npu-a5/"
A5_SHA256 = "6b104c297188112e65ec6e842ed422df0e6adcc208dd01fe205781ca4498355b"


def verify(path: Path, expected: str):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or incorrect SHA-256 for {path}")


def fetch_file(url, checksum, dest, download):
    if download and not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            target = Path(tmp) / dest.name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "2",
                    "--output",
                    target,
                    url,
                ],
                check=True,
            )
            verify(target, checksum)
            target.rename(dest)
    verify(dest, checksum)
    print(f"Verified {dest.name}")


def prepare(cache: Path, *, download: bool):
    if download:
        cache.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOSITORIES.items():
        dest = cache / name
        if download and not dest.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                repo = Path(tmp) / name
                subprocess.run(["git", "init", "--bare", "-q", repo], check=True)
                subprocess.run(
                    ["git", "-C", repo, "fetch", "--no-tags", "--depth=1", url, commit],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", repo, "update-ref", "refs/heads/pinned", commit], check=True
                )
                repo.rename(dest)
        if not dest.is_dir():
            raise ValueError(f"Missing {dest}. Run python native/sources.py --cache {cache}")
        subprocess.run(["git", "-C", dest, "cat-file", "-e", commit + "^{commit}"], check=True)
        print(f"Verified {name} {commit}")
    for key, checksum in ARCHIVES.items():
        fetch_file(
            "https://gitcode.com/cann-src-third-party/" + key,
            checksum,
            cache / Path(key).name,
            download,
        )
    fetch_file(A5_URL + A5_WHEEL, A5_SHA256, cache / A5_WHEEL, download)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="dedicated build input directory"
    )
    parser.add_argument("--verify-only", action="store_true", help="disable downloads")
    opts = parser.parse_args()
    prepare(opts.cache.resolve(), download=not opts.verify_only)
