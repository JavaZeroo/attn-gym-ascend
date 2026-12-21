# SPDX-License-Identifier: BSD-3-Clause
"""The optional launcher uses the PyTorch Stable ABI on Linux aarch64."""

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        build_data["pure_python"] = False
        build_data["tag"] = "py3-none-linux_aarch64"
        # FLA installs its Python package under purelib. Use the same scheme
        # for its plugins even on distributions with a separate platlib.
        project = f"attn_gym_ascend_native-{self.metadata.version}"
        vendors = "fla_npu/opp/vendors"
        build_data["force_include"][vendors] = f"{project}.data/purelib/{vendors}"
