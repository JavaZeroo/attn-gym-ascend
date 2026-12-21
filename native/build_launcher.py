# SPDX-License-Identifier: BSD-3-Clause
"""Compile the FLA Stable ABI extension using the target PyTorch headers."""

import os
import subprocess
from pathlib import Path


def compile_launcher(csrc: Path, output: Path):
    import torch
    from torch.utils import cpp_extension

    torch_lib = Path(torch.__file__).parent / "lib"
    command = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        f"-ffile-prefix-map={csrc}=csrc",
        f"-ffile-prefix-map={Path(torch.__file__).parent}=torch",
        "-I",
        csrc / "include",
        *[f"-I{path}" for path in cpp_extension.include_paths()],
        csrc / "src/attn_gym_ascend_ops.cpp",
        csrc / "src/runtime.cpp",
        "-L",
        torch_lib,
        "-Wl,--no-as-needed",
        "-ltorch_cpu",
        "-lc10",
        "-ltorch",
        "-ldl",
        "-o",
        output,
    ]
    subprocess.run(command, check=True)
    torch.ops.load_library(str(output))
    if not hasattr(torch.ops.attn_gym_ascend, "chunk_kda_bwd"):
        raise RuntimeError("The launcher did not register attn_gym_ascend::chunk_kda_bwd")
