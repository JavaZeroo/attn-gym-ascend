# Validation

## CPU coverage

With Python 3.12, PyTorch 2.15.0+cpu, NumPy 1.26.4, pytest 8.3.5 and Triton 3.6.0,
the installed 0.0.1a1 wheel produced the following results. Each row runs the
same tests in a fresh interpreter. The rows overlap and should not be added.

| Attention Gym input | NPU handlers | Passed | Skipped |
| --- | ---: | ---: | ---: |
| [`46f0fec5`](https://github.com/meta-pytorch/attention-gym/tree/46f0fec57ced46d9c18ad1887cb6a64f346ea300), unmodified | 2 | 333 | 52 |
| [`86ef9021`](https://github.com/meta-pytorch/attention-gym/tree/86ef902198922f9095f2cbd40975f6e9fcb19f51), unmodified | 2 | 333 | 52 |
| [`240512c5`](https://github.com/meta-pytorch/attention-gym/tree/240512c54ca16a33be20aef43366cf50e45e204e), unmodified | 2 | 333 | 52 |
| `240512c5` with 01–06 | 7 | 361 | 24 |
| With 01–07 | 10 | 369 | 16 |
| With 01–08 | 13 | 377 | 8 |
| With 01–09 | 13 | 377 | 8 |
| With 01–10 | 16 | 385 | 0 |

Tests for unavailable hooks are skipped. Without Triton two graph tests
also skip, leaving 331 passes with unmodified `240512c5` and 383 with all
patches. All 33 commands with argument parsers under `examples/`, `native/`
and `tools/` accepted `--help` on the stock CPU installation without `torch_npu`.
These checks cover dispatch, reference math, gradient routing and rejected
layouts. Device results appear separately below.

With the [paired TorchTitan sources](upstream.md), the CPU checks in
[`check_torchtitan.py`](../examples/check_torchtitan.py) and
[`check_layers.py`](../examples/check_layers.py) exercised the module interfaces.
The second check updated the GDN, KDA and split-projection KDA layers for
three steps each with finite gradients. These runs used `--cpu-contract`, which
substitutes reference computations for native kernels.

Run the following from a clean checkout after installing the intended
[Attention Gym build](upstream.md), PyTorch and the [test dependencies](../CONTRIBUTING.md).
Use a new environment for the wheel check if you installed an editable copy.

```bash
set -eu
work=$(mktemp -d)
uv build --sdist --wheel --out-dir "$work/dist"
python tools/check_dist.py "$work/dist"
python -m pip install "$work"/dist/attn_gym_ascend-*.whl
python -I -m pip check
python -I -m attn_gym_ascend
python -I -m pytest -q -rs tests
```

The sdist and Python wheel were also rebuilt from an extracted sdist, with
identical SHA-256 digests for each artifact. A separate pip layout test installed
the launcher in `lib64` and both overlays in `lib` next to the FLA Python package.
The FLA loader discovered both overlays and reported no ABI mismatches.

The distribution check compares the sdist, Python modules and notices to the
checkout and checks the wheel tag, entry point and exact file set. Keep the
native wheel separate.

## Ascend 950 accuracy

The [reference build](native.md) compiled the launcher and both operator packages
from the listed sources. The FLA-NPU call checks passed for two KDA and eight GDN
interfaces. A separate check verified all 42 argument types in the custom
`aclnnChunkKdaBwdV2` call without wildcards. All 49 device object files matched the reference SHA-256 digests.
This comparison does not cover host shared library bytes.

### Single-device results for 0.0.1a1

Two isolated environments used the same plugin code and independently built
native wheels on Ascend 950DT with CANN 9.2.5, PyTorch 2.15.0+cpu and torch-npu
2.15.0rc1. One used unmodified `240512c5` without Triton. The other used patches
01–10 and the [local C++20 build](native.md) of Triton-Ascend. Neither had
TorchTitan installed. All cases below passed. The four main suites for level 10
cover [all 16 handlers](operators.md) in 345 cases. These comprise 192 training,
75 decode, 39 prefill and 39 read-only cases. The remaining suites overlap
with those checks and are reported separately.

| Upstream | Suite | Verified cases |
| --- | --- | ---: |
| Unmodified | GDN and KDA chunks | 78 |
| 01–10 | Seven training entry points, three seeds | 192 |
| 01–10 | Long GDN and KDA chunks, up to 65,536 tokens | 10 |
| 01–10 | Paged prefill | 39 |
| 01–10 | Single-token decode, 300 updates | 75 |
| 01–10 | Read-only paged index, MLA and sparse attention | 39 |
| 01–10 | Additional gather layouts, including independent empty KV | 96 |
| 01–10 | Block index selection | 42 |
| 01–10 | KDA gate boundaries and extreme gain cases | 8 + 36 |

Six of the gather cases passed an independent empty sparse pool to a pure
sliding window. They checked output, log-sum-exp and four gradients, including
the empty gradient. Separate process checks confirmed that the affected GDN
build without its overlay and the obsolete KDA library override both fail
before a backward launch.

Both offline installations passed `python -I -m pip check`. After SDK
activation, the unisolated check reported 11 missing requirements across
`cannsim`, `mindstudio-kpp`, `schedule-search`, `msboost` and
`ms-service-profiler`. These tools were outside the operator suite. See
[SDK diagnostics](native.md) if you use them. The tests used an existing driver
and SDK. Installing them on a new host and moving compiled native wheels between
different machines remain untested.

On unmodified Attention Gym, maximum output relative L2 error was
0.3765% for GDN and 0.4444% for KDA.
The separate grouped GDN check with the overlay measured 0.1121% for
`A_log` and 0.1357% for `dt_bias` gradients. The expanded training suite
had zero mismatched index rows for Lightning Indexer. These measurements
apply to the listed inputs and versions.

### Reproduce the checks

After following the [quickstart](../README.md), `examples/verify_stack.py` runs the
checks in separate processes and requires a passing device case for every public
operator. Use `--stock` with the unmodified build. Use a new output directory per run.
To inspect one suite at a time, start with the two operations available on unmodified
Attention Gym.

```bash
python examples/check_chunks.py
python examples/check_operators.py --ops chunk_gdn chunk_kda --extended \
  --update-offsets --inference --seeds 42 2026 1234 --output chunks.json
```

Use the full [level 10 build](../README.md) for the following matrix. Check the
extra dependencies for sparse and Triton paths. In the reference environment
the first sparse call compiled C++ extensions. Keep a C++ compiler, Ninja and
a writable cache available at runtime. Run each command on one device in an
isolated process. Keep the generated reports outside source control.

```bash
python -m attn_gym_ascend --expect 16 --check-runtime
python examples/check_operators.py --extended --update-offsets --inference \
  --seeds 42 2026 1234 --output matrix.json
python examples/check_operators.py --long-context --seeds 2026 --output long.json
python examples/check_kda_domain.py --output kda-domain.json
python examples/check_gather.py --output gather.json
python examples/check_block_indexer.py --output index.json
python examples/check_prefill.py --output prefill.json
python examples/check_decode.py --output decode.json
python examples/check_read_cache.py --output read.json
```

The one-command verification also checks that every public operator is represented,
requires four consecutive updates in every decode case and writes `summary.json` only
after all checks pass. Raw suite reports remain in the output directory if a later
step fails.

The [input generator](../examples/operator_cases.py) covers dense and packed
sequences, empty documents, strided tensors and boundary cases. [The checks](../examples/check_operators.py)
record per-tensor errors and compare selected indices separately. Inspect the
outputs and all applicable gradients. Bias and gain gradients can expose errors
that are invisible in the raw attention output.

The raw-gate `fused_kda` helper also checks `A_log`. In the extreme-gain
test, torch-npu 2.15.0rc1 reported a CPU fallback for the `_assert_async`
check in [`check_kda_gain`](../attn_gym_ascend/_common.py). This validation
can synchronize the host. The public `chunk_kda` interface takes transformed
gates and has its own [host check](operators.md).

## Operator timing

Version files default to `/usr/local/Ascend/driver/version.info` and
`$ASCEND_HOME_PATH/share/info/runtime/version.info`. For custom installations,
set `ATTN_GYM_DRIVER_VERSION_FILE` and `ATTN_GYM_CANN_VERSION_FILE` to the actual
files. Accuracy reports record `null` for missing version data. The benchmark
requires both digests and checks the driver, CANN, package versions, device,
plugin, inputs, gradients and all requested gather LSE outputs. It resolves the
installed native extension and overlays independently of the plugin source path.

Use the exact benchmark inputs for correctness first. Keep code, shape, seed,
device, software stack and CPU affinity fixed apart from the change being evaluated.

```bash
python examples/check_operators.py --timing-cases --inference --seeds 2026 \
  --output timing-accuracy.json
python examples/benchmark_operators.py run --warmup 12 --iterations 50 \
  --repeats 7 --seed 2026 --output candidate.json
```

All 16 timing inputs for the seven training APIs passed the corresponding
accuracy checks. The 30 forward or combined forward and backward records matched the
input digests, software versions and plugin hash. Lightning Indexer has only a
forward measurement. The validation rejected 18 altered reports, including
missing gather LSE values, changed inputs and missing or mismatched runtime
metadata. This run establishes a baseline for those shapes.

To compare with a compatible `baseline.json` from an earlier run, use the following
command. The comparator checks input and runtime metadata before interpreting
latencies. Use multiple reports when drawing conclusions about a small change.

```bash
python examples/benchmark_operators.py compare --baseline baseline.json \
  --candidate candidate.json --accuracy timing-accuracy.json --output comparison.json
```

These are operator measurements. Throughput claims require a separate matched
end-to-end training experiment. A passing operator matrix cannot establish
distributed training, checkpoint recovery or convergence.
