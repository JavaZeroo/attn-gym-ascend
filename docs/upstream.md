# Upstream integration

[Attention Gym's backend policy](https://github.com/meta-pytorch/attention-gym/blob/240512c54ca16a33be20aef43366cf50e45e204e/docs/developers/external-backends.md)
places hardware implementations and their tests in external packages. The NPU
entry point calls `register_device_backend` for the hooks exposed by the installed
Attention Gym. A stock build without `SUPPORTED_OPS` gets only the two chunk handlers.
Consumers keep using the public APIs and pass through `kernel_options`.

## Build an extended Attention Gym

For all 16 operations on a device, use the [complete build](../README.md) with
the [pinned native runtime](native.md). The commands below cover Gym and plugin
registration only. These experimental patches are local proposals. The two
stock handlers need none of them. Use Git with `--path-format=absolute` support and an isolated
Python environment with PyTorch installed. Run from the plugin repository root.

```bash
set -eu
work=$(mktemp -d)
git init -q --bare "$work/gym.git"
git -C "$work/gym.git" fetch --depth=1 --no-tags \
  https://github.com/meta-pytorch/attention-gym.git \
  240512c54ca16a33be20aef43366cf50e45e204e
python examples/prepare_upstream.py --gym "$work/gym.git" --level 10 --output "$work/full"
SETUPTOOLS_SCM_PRETEND_VERSION="$(cat "$work/full/gym-version.txt")" \
  python -m pip wheel --no-deps --wheel-dir "$work/wheels" "$work/full/attention-gym"
python -m pip install "$work"/wheels/attn_gym-*.whl .
python -I -m pip check
python -m attn_gym_ascend --expect 16
```

The export script uses a temporary Git index, verifies the resulting tree after
each patch and writes `source-trees.json`. It requires a new output directory.
The exported tree lacks Git metadata, so the version file supplies the exact local
wheel version. Keep that wheel local. Its version identifies the patch stack.

| `--level` | Expected count | Change from preceding row |
| ---: | ---: | --- |
| 0 (default) | 2 | Unmodified source |
| 6 | 7 | [01–06](../patches/attention-gym-main/) add dispatch before CUDA imports, publish L2Norm, expose supported names and route sparse training |
| 7 | 10 | [07](../patches/attention-gym-decode/) dispatches recurrent and convolution decode |
| 8 | 13 | [08](../patches/attention-gym-paged/) dispatches paged prefill |
| 9 | 13 | [09](../patches/attention-gym-state/) fixes compact singleton state strides without adding an operation |
| 10 | 16 | [10](../patches/attention-gym-cache/) dispatches read-only paged index, MLA and sparse decode |

## Optional TorchTitan sources

To inspect the matching model integration, keep `work` from the preceding commands
and run the following in the plugin checkout. The export targets a specific
TorchTitan revision. The `--torch215` flag applies an additional collectives
compatibility patch for PyTorch 2.15. Omit it if your PyTorch provides the required
public namespace.

```bash
git init -q --bare "$work/titan.git"
git -C "$work/titan.git" fetch --depth=1 --no-tags \
  https://github.com/pytorch/torchtitan.git \
  429b33b9fac14323c097771dfaa0ab11d246e1b7
python examples/prepare_upstream.py --gym "$work/gym.git" --level 10 \
  --titan "$work/titan.git" --torch215 --output "$work/paired"
```

[The TorchTitan changes](../patches/torchtitan-main/) forward linear attention and
sparse options, preserve the short-convolution and KDA layout contracts, and handle
QSA and Lightning Indexer. The export produces source only. Installing TorchTitan
with its own dependency pins can replace the chosen Attention Gym. Check versions
and registered handlers again in the final environment.

Model configuration, checkpoint state, context parallelism, routing across ranks
and collectives remain with the consumer. There is no runtime import of TorchTitan
or TorchTitan-Ascend in this plugin. Use [the operator list](operators.md) to decide
which calls can go through Attention Gym and which require an explicit local API.
