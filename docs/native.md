# Ascend 950 build and runtime

Follow the [English](../README.md) or [Chinese](../README.zh-CN.md) quickstart from the
repository root. Use a dedicated environment. FLA-NPU overlays affect every FLA operator
in the process. This independent plugin requires no TorchTitan installation or credentials.

## Tested stack

| Stage | Environment |
| --- | --- |
| Build | Linux aarch64, CPython 3.12.16, venv and development headers, CANN Toolkit 9.2.1 with the Ascend 950 compiler |
| Host tools | Git 2.56.1 with `--path-format=absolute`, curl, GNU tar, Make 4.3, CMake 3.22.1, G++ 11.4 |
| Device | Ascend 950DT, driver 26.2.0.b020, CANN 9.2.5, `cann_ops_transformer` 1.0.0 |
| Runtime software | CPython 3.12, PyTorch 2.15.0+cpu, torch-npu 2.15.0rc1, Ninja 1.13.0, Python.h, G++ with C++20 support |
| Full build | Triton 3.6.0, local Triton-Ascend 3.6.0.post2+ascend950.cxx20 |
| Both builds | `flash-linear-attention-npu-a5==26.11.0.dev20261207+db3d36b` and the locally built `attn-gym-ascend-native` wheel |

The device checks use an isolated venv on `ascendai/cann:9.2.5-950-ubuntu22.04-py3.12`
with the host driver and one device available. Obtain and configure the SDK, runtime and
driver through your [Ascend environment](https://github.com/Ascend/pytorch). The scripts
assume these prerequisites already exist. Use writable build, temporary and runtime cache
directories. The first import of the vendor operators can compile several
C++ extensions. A cold run can take minutes. Leave the runtime compiler and cache
available for subsequent calls. The build requires access to GitHub, GitCode,
PyPI, download.pytorch.org and the Huawei Cloud mirror. The installed runtime
can run offline.

## Build flow

[`native/build_stack.sh`](../native/build_stack.sh) uses an empty work directory outside
the checkout. Its default build environment script is
`/usr/local/Ascend/cann-9.2.1/bin/setenv.bash`. For another location on the same toolkit
version, set `ATTN_GYM_CANN_ENV` to the absolute path of the script. `MAX_JOBS` controls
build parallelism and defaults to 12. Start in a clean Bash shell. Keep the runtime SDK
out of the build environment.

1. Install the [build dependencies](../native/build-requirements.txt) in a new venv.
   Export [Attention Gym at the pinned revision](upstream.md) into the work directory,
   check the Git tree after each patch and build the Python packages. The `--stock`
   alternative exports unmodified source and omits Triton and Triton-Ascend.
2. Fetch the [runtime inputs](../native/runtime-inputs.txt) with pip hash checks.
   This is a **download list**. Installing it directly would leave the original
   C++17 Triton-Ascend launcher in place. For the full build, [build_triton.py](../native/build_triton.py)
   changes its single `-std=c++17` flag to `-std=c++20` in an unpacked copy.
   The [pinned launcher](https://github.com/triton-lang/triton-ascend/blob/7ae01b08cb6bf32e56ba0acb328bb2828293dab0/third_party/ascend/backend/utils.py#L704-L716)
   conflicts with [ATen in PyTorch 2.15](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/ATen.h#L5-L12).
   The local edit follows [the upstream workaround](https://gitcode.com/Ascend/torchtitan-ascend/blob/400b991bd2dee0861eb0cb7bc9185fea4e84a42e/fixes/triton-ascend/TA-3-cxx20-launcher.patch).
   The script verifies the input wheel, resulting launcher and remaining payload including
   licenses, and gives the output a local version. Installed packages stay untouched.
3. Fetch the five Git revisions, five archives and A5 base wheel in [sources.py](../native/sources.py).
   [build_wheel.py](../native/build_wheel.py) compiles the launcher, KDA and GDN,
   validates the installed headers against the calls, checks the object manifests and
   compares both overlay ABIs to the pinned FLA wheel. It reads the CPack staging tree
   directly. No generated `.run` installer is executed.
4. [assemble.py](../native/assemble.py) puts the selected wheels and their SHA-256
   requirements into `wheelhouse/`. Install only from this directory using the README
   command. `--stock` produces 36 wheels, the full build 38. Keep the wheelhouse
   and its requirements together, under your control.

| Native source | Revision |
| --- | --- |
| [KDA and launcher](https://github.com/flashserve/flash-linear-attention-npu/tree/206898bc190552b7d59d1a3e8c1984a55fffba0c) | `206898bc` |
| [GDN](https://github.com/flashserve/flash-linear-attention-npu/commit/f48ffa591cc87415a567a42461e495d5a116a8da) | `f48ffa59` |
| [FLA-NPU ABI generator](https://github.com/flashserve/flash-linear-attention-npu/tree/4c34788ac3b03bcbff45acfd1b8a9a47313f2616) | `4c34788a` |
| [opbase](https://gitcode.com/cann/opbase) and [catlass](https://gitcode.com/cann/catlass) | `c8cfc45e` and `41bf90da` |

KDA backward consumes an already transformed gate. The local launcher registers just
`chunk_kda_bwd`. Its call to `aclnnChunkKdaBwdV2` is checked separately from the two
upstream KDA and eight GDN calls. The build rejects missing or unclassified argument
types. ABI checks cover argument categories. Numerical tests still matter.

The pinned A5 base wheel previously exceeded tolerance in 19 of 132 GDN comparisons
involving `A_log` or `dt_bias`. The local [GDN fix](https://github.com/flashserve/flash-linear-attention-npu/pull/923)
uses the revision above. The plugin rejects backward on this affected build when
`fla_npu_overlay_gdn921` is inactive. KDA backward requires `fla_npu_overlay_attn_gym_kda`.
Both overlays install into FLA's `purelib/fla_npu/opp/vendors`, including when
`platlib` is separate. The launcher uses the ordered `FLA_NPU_OP_API_LIBS` set by FLA.

## Diagnose installation problems

- **Git or mirror error.** Check access to the URL and the exact revision in the failing
  command. The GDN patch is pinned to a proposal and the A5 package is a nightly.
  Availability can change. Check a retained cache with
  `python native/sources.py --cache "$work/inputs" --verify-only`. Do not substitute a
  different nightly. Updating pins requires repeating the ABI, reference and device checks.
- **Kernel hash mismatch.** The [reference](../native/reference.json) covers 24 KDA
  and 25 GDN device objects with CANN 9.2.1. Other toolchains may change the bytes.
  Check the build SDK and compiler before rerunning. Host libraries can embed paths,
  so matching device objects do not establish byte-for-byte native wheel reproducibility.
- **Only two handlers.** Check `python -m attn_gym_ascend` outside the checkout.
  The full build uses `attn-gym==0.0.22.dev100+g240512c5.ascend10`. Check for a
  conflicting editable package, a stock installation or an unexpected `PYTHONPATH`.
- **Missing overlay or launcher.** Use a new venv, install the entire wheelhouse,
  clear stale `FLA_NPU_OVERLAY_VENDOR` and `ATTN_GYM_ASCEND_OP_API_LIB` variables and
  restart Python. Use `python -m attn_gym_ascend --expect 16 --check-runtime`
  (`--expect 2` for stock) after activating CANN. The preflight checks the device,
  libraries and required imports. Only the [device suite](validation.md) runs all APIs.
- **First decode or sparse call fails.** Confirm the local `+ascend950.cxx20` build,
  `Python.h`, `g++`, Ninja, writable caches, and that `from cann_ops_transformer import ops`
  works in the runtime shell. Start a clean process after correcting the environment.
- **pip reports SDK dependencies.** `python -I -m pip check` isolates venv packages.
  After SDK activation, also inspect `python -m pip check`. It includes packages on the
  SDK's `PYTHONPATH`, including profiling and simulation tools. Resolve SDK-specific
  requirements for the components you use. Run device commands without `-I` so the SDK
  Python modules remain visible.

## Distribution boundary

The source and pure Python plugin contain no compiled device libraries. The local native,
FLA and Triton-Ascend wheels have separate terms. Some inputs are covered by the
[CANN Open Software License Agreement 2.0](../LICENSES/CANN-Open-Software-License-Agreement-Version-2.0.txt),
including use and redistribution conditions. Review [NOTICE](../NOTICE), original file
headers and [third-party notices](../LICENSES/) before use or redistribution.
The generated wheelhouse is for a local installation. Keep it out of source control.
