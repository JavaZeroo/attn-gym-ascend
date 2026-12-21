#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Build a local wheelhouse. Leave the caller's environment and installed packages untouched.
set -eo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --stock ) ]]; then
    echo "Usage: bash native/build_stack.sh EMPTY_DIRECTORY [--stock]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$1"
work=$(cd "$1" && pwd -P)
cd "$root"
if [[ "$work/" == "$root/"* || -n "$(ls -A "$work")" ]]; then
    echo "Use an empty directory outside the checkout for build outputs." >&2
    exit 2
fi
for tool in python3.12 git curl tar make cmake "${CXX:-g++}" sha256sum; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }
done
cann_env=${ATTN_GYM_CANN_ENV:-/usr/local/Ascend/cann-9.2.1/bin/setenv.bash}
if [[ ! -r "$cann_env" || "$(uname -sm)" != "Linux aarch64" ]]; then
    echo "Expected Linux aarch64 and the build toolkit at $cann_env. See docs/native.md." >&2
    exit 2
fi
level=10
if [[ ${2:-} == --stock ]]; then
    level=0
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python3.12 -m venv "$work/builder"
source "$work/builder/bin/activate"
python -m pip install --only-binary=:all: --require-hashes -r native/build-requirements.txt
python -I -m pip check

# Keep the upstream input and the patched source separate from the user's checkout.
gym=$(python -c 'import runpy; print(runpy.run_path("examples/prepare_upstream.py")["GYM"])')
git init --bare -q "$work/gym.git"
git -C "$work/gym.git" fetch --no-tags --depth=1 https://github.com/meta-pytorch/attention-gym.git "$gym"
python examples/prepare_upstream.py --gym "$work/gym.git" --level "$level" --output "$work/upstream"
(
    cd "$work/upstream/attention-gym"
    export SETUPTOOLS_SCM_PRETEND_VERSION="$(cat ../gym-version.txt)"
    python -m hatchling build -t wheel -d "$work/gym"
)
python -m hatchling build -d "$work/dist"
python tools/check_dist.py "$work/dist"

inputs=native/runtime-inputs.txt
if [[ $level == 0 ]]; then
    grep -v '^triton' "$inputs" > "$work/stock-inputs.txt"
    inputs="$work/stock-inputs.txt"
fi
python -m pip download --only-binary=:all: --require-hashes -r "$inputs" -d "$work/downloads"
if [[ $level == 10 ]]; then
    python native/build_triton.py "$work"/downloads/triton_ascend-*.whl "$work/triton"
fi
python native/sources.py --cache "$work/inputs"
(
    source "$cann_env"
    python -u native/build_wheel.py --cache "$work/inputs" --output "$work/local" \
        --jobs "${MAX_JOBS:-12}" --compare-reference
)
python native/assemble.py "$work" --level "$level"
