# SPDX-License-Identifier: BSD-3-Clause
"""Export pinned Attention Gym and optional TorchTitan main sources without modifying either checkout."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

PATCHES = Path(__file__).resolve().parents[1] / "patches"
GYM = "240512c54ca16a33be20aef43366cf50e45e204e"
GYM_TREES = [
    "17b3aa474444bc0655a450442dbeb5d254c78c22",
    "fcec0c830b531f5bbe09c2d792c7a8cbd6cc85b2",
    "5e8253f42d74a47db76b19680ed0abe3c8b8045a",
    "1fad032781162c5a0211b321741d9ead8b93b901",
    "bcab447051b6b8bcd8bdd6076b334ff7db3cdce5",
    "f6ae0d3e51c23700a98b94f9e5aaecf2ab7aceea",
]
MAIN = "429b33b9fac14323c097771dfaa0ab11d246e1b7"
OPTIONAL_TREES = [
    "ac32072fccad620effc4380713290e40e95ef8f1",
    "d188763fd562bba8ab41a04d917643efac041689",
    "665e434655fa439628ee0c7c08e84553205bb6c9",
    "ee4d3cf9c3d96d9edfa936b1d33686cec0eca3bd",
]
MAIN_TREES = [
    "25542ae8685fc3166095ad5197d78bb392e895bc",
    "be9bce22b6eacca3983e44ea6868d10f933210be",
    "a24d4d3d3b89410ee9d2bf642cb58f905fdcb3c3",
    "9f482874d5a147524388db2fdaf39b5853c485c4",
    "0c664f24955972a4bbbd17f15a94f7f016c7b3a8",
    "3483312e584606784b4a64406a945dc4c6de862d",
    "a0aa8b550eca39d757e0e40785288a296a9d78b3",
]


def git(repo, *args, env=None):
    clean = dict(os.environ if env is None else env)
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
    ):
        clean.pop(name, None)
    return subprocess.check_output(
        ["git", "-C", repo, *args], env=clean, text=True, encoding="utf-8"
    ).strip()


@contextmanager
def patched_index(repo, revision, series, expected, label):
    """Apply to an isolated Git index with read-only access to the source objects."""
    objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    if len(series) != len(expected):
        raise ValueError(f"{label} expected {len(expected)} patches, found {len(series)}")
    with TemporaryDirectory() as temp:
        git(temp, "init", "-q")
        git(temp, "config", "core.autocrlf", "false")
        env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        git(temp, "read-tree", revision, env=env)
        actual = git(temp, "write-tree", env=env)
        for index, (patch, tree) in enumerate(zip(series, expected, strict=True), start=1):
            git(temp, "apply", "--cached", str(patch), env=env)
            actual = git(temp, "write-tree", env=env)
            if tree and tree != actual:
                raise ValueError(f"Tree mismatch after {patch.name}: {actual} != {tree}")
            if label:
                print(f"{label} {index} {patch.name} {actual}", flush=True)
        yield temp, env, actual


def materialize(repo, revision, series, expected, dest):
    with patched_index(repo, revision, series, expected, dest.name) as (temp, env, actual):
        dest.mkdir()
        git(temp, "checkout-index", "-a", "--prefix=" + str(dest) + os.sep, env=env)
        return actual


def prepare(args):
    if args.torch215 and args.titan is None:
        raise ValueError("--torch215 is only meaningful with --titan")
    if args.titan and args.level == 0:
        raise ValueError("The patched TorchTitan APIs need at least the six training hooks")
    for label, repo, commit in (
        ("Attention Gym", args.gym, GYM),
        ("TorchTitan", args.titan, MAIN),
    ):
        if repo is None:
            continue
        try:
            git(repo, "cat-file", "-e", commit + "^{commit}")
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                f"Cannot read {label} commit {commit} in {repo}. "
                "Fetch the pinned revision as shown in docs/upstream.md."
            ) from exc
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    names = ("main", "decode", "paged", "state", "cache")
    stack = [
        p for name in names for p in sorted((PATCHES / ("attention-gym-" + name)).glob("*.patch"))
    ]
    target = GYM_TREES + OPTIONAL_TREES
    if len(stack) != len(target):
        raise ValueError("Unexpected Attention Gym patch series")
    level = args.level
    tree = materialize(args.gym, GYM, stack[:level], target[:level], root / "attention-gym")
    version = f"0.0.22.dev{90 + level}+g{GYM[:8]}"
    if level:
        version += f".ascend{level}"
    result = {"attention-gym": {"base": GYM, "patched_tree": tree, "wheel_version": version}}
    if args.titan:
        patches = sorted((PATCHES / "torchtitan-main").glob("*.patch"))
        if args.torch215:
            patches.append(PATCHES / "torchtitan-compat/torch-2.15-collectives.patch")
        tree = materialize(
            args.titan, MAIN, patches, MAIN_TREES[: 6 + int(args.torch215)], root / "torchtitan"
        )
        result["torchtitan"] = {"base": MAIN, "patched_tree": tree, "torch215": args.torch215}
    (root / "source-trees.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "gym-version.txt").write_text(version + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=(0, 6, 7, 8, 9, 10), default=0)
    parser.add_argument(
        "--titan",
        type=Path,
        help="also export the training and sparse module patches for TorchTitan main",
    )
    parser.add_argument(
        "--torch215",
        action="store_true",
        help="add the separate collectives compatibility patch for torch 2.15",
    )
    parser.add_argument("--output", type=Path, required=True)
    try:
        prepare(parser.parse_args())
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
