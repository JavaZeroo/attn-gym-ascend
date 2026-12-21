# attn-gym-ascend

[简体中文](README.zh-CN.md) · [All operators](docs/operators.md) · [Build details](docs/native.md) · [Validation](docs/validation.md)

An independent [Attention Gym](https://github.com/meta-pytorch/attention-gym) device plugin
for **Ascend 950**. Applications keep calling the public Attention Gym APIs. The plugin
registers NPU handlers through `attn_gym.backends`. No TorchTitan installation is required.

**0.0.1a1 · Experimental source release.** The full build runs 16 public operators
on one device. It uses ten local patches to a pinned Attention Gym checkout.
Installing the Python plugin alone leaves upstream packages unchanged.

| Attention Gym source | Handlers | Coverage |
| --- | ---: | --- |
| [Stock `240512c5`](https://github.com/meta-pytorch/attention-gym/tree/240512c54ca16a33be20aef43366cf50e45e204e) | 2 | `chunk_gdn` and `chunk_kda` |
| [Patches 01–06](patches/attention-gym-main/) | 7 | Also gate transform, L2 normalization, causal convolution, Lightning Indexer and gather attention |
| [Patches 01–10](docs/upstream.md) | 16 | All seven training APIs plus three single-step decode, three paged prefill and three paged read APIs |

## Run all 16 operators

Start from a machine with the Ascend toolchain and a compatible driver. The tested build
uses Linux aarch64, CPython 3.12 with venv and headers, CANN Toolkit **9.2.1** with
Ascend 950 support, Git, curl, GNU tar, Make, CMake and G++ 11.4. The device environment
uses **Ascend 950DT**, CANN **9.2.5** with `cann_ops_transformer`, a C++20 compiler,
Python 3.12 headers and a writable cache. See [prerequisites and troubleshooting](docs/native.md)
for the reference image, build inputs and non-default paths.

### 1. Build on the toolkit host

```bash
git clone --single-branch --branch main https://github.com/JavaZeroo/attn-gym-ascend.git
cd attn-gym-ascend
```

Use a clean Bash shell with network access and an empty directory outside the checkout.
The build executes third-party code. Review the [inputs](docs/native.md) before running it.

```bash
work="$HOME/attn-gym-950"
bash native/build_stack.sh "$work"
```

This builds the patched Gym, the plugin, the GDN and KDA native extensions and a
local C++20 build of Triton-Ascend. It checks all 49 device objects against
the reference and creates `$work/wheelhouse` with 38 wheels and a hashed requirements
file. Keep the native outputs local. The published source contains no prebuilt kernels.

### 2. Install on the NPU host

Use a fresh Bash shell in the **same revision** of this repository. Make the local
`wheelhouse` directory available at `$HOME/attn-gym-950/wheelhouse` in that environment.
Use a new venv for each build. No package index is needed here.

```bash
set -eo pipefail
repo="$(pwd -P)"
work="$HOME/attn-gym-950"
test ! -e "$work/runtime"
python3.12 -m venv "$work/runtime"
source "$work/runtime/bin/activate"
python -I -m pip install --no-index --find-links "$work/wheelhouse" \
  --require-hashes -r "$work/wheelhouse/requirements.txt"
python -I -m pip check
```

### 3. Run the device checks

In the same shell, expose one Ascend 950 and source the runtime SDK. Substitute the
appropriate SDK setup script if it is installed elsewhere.

```bash
if test -r /usr/local/Ascend/ascend-toolkit/set_env.sh; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
  source /usr/local/Ascend/cann/set_env.sh
fi
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=4
export TORCH_EXTENSIONS_DIR="$work/cache/torch-extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
cd "$work"
python "$repo/examples/verify_stack.py" --output "$work/results"
```

Success ends with `Verified 16 public NPU handlers`. Inspect `$work/results/summary.json`
for per-operator counts and the other JSON files for numerical checks. The suite covers
forward and applicable backward paths, nonempty cache updates, paged reads and an
independent empty sparse KV gradient. For a repeat run, choose a new `--output`
directory. [Validation](docs/validation.md) lists individual commands and limits.

## Call KDA from Python

With the runtime above active, try a dense KDA forward pass.

```python
import torch
import torch_npu
from attn_gym.linear import chunk_kda

shape = (1, 128, 2, 128)
q, k, v = [torch.randn(shape, device="npu", dtype=torch.bfloat16) for _ in range(3)]
q, k = [torch.nn.functional.normalize(x.float(), dim=-1).bfloat16() for x in (q, k)]
gate = -torch.rand(shape, device="npu", dtype=torch.float32)
beta = torch.rand(shape[:-1], device="npu", dtype=torch.float32)
out, state = chunk_kda(q, k, v, gate, beta, impl="fused")
assert out.shape == v.shape and state is None
assert out.isfinite().all()
print(out.shape)
```

The [operator contracts](docs/operators.md) describe supported shapes, gates, dtypes
and state ownership. Run `python "$repo/examples/check_chunks.py"` for dense and packed
forward and gradient checks.

## Check unmodified upstream on CPU

In a **separate** Python environment with PyTorch installed, run this from the
checkout root. The Git pin supplies the plugin registry missing in Gym 0.0.21.

```bash
python -m pip install "attn-gym @ git+https://github.com/meta-pytorch/attention-gym.git@240512c54ca16a33be20aef43366cf50e45e204e" .
python -I -m pip check
python -I -m attn_gym_ascend --expect 2
```

This checks registration only. For both unpatched chunk APIs on an NPU, use
`--stock` on **both** the build and verification commands in a fresh work directory.
Both training paths still require the local native build.

[Upstream patches](docs/upstream.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## License

Original plugin code is under [BSD-3-Clause](LICENSE). [NOTICE](NOTICE) and the
[third-party notices](LICENSES/) identify other copyrights and the separate terms of
native build inputs. Review them before building or redistributing local outputs.
