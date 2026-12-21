# Contributing

Start with an isolated Python environment and the [base installation](README.md).
To work on a handler outside the two chunk operations, select the corresponding
[Attention Gym build](docs/upstream.md) in a separate environment.

```bash
python -m pip install -e ".[test]"
python -m pip check
python -m attn_gym_ascend
python -m pytest -q tests
```

Tests that exercise unavailable dispatch hooks are skipped. The graph attention
residual tests also need Triton. Use `python -m pytest -q -rs tests` to review skips.
For packaging changes, repeat the tests outside the checkout against the built
wheel, following [the release check](docs/validation.md).

## Changes to an operator

1. Describe the public signature, dtype, layout, device and a minimal input. Keep
   vendor imports lazy. Device registration belongs in [backend.py](attn_gym_ascend/backend.py).
2. Add CPU contract tests for registration, the reference path and invalid inputs.
   For a differentiable operator, check all input gradients against a reference.
   For stateful operators, include inactive slots, aliasing and boundary cases.
3. Add representative inputs to the [device checks](examples/). Record hardware,
   versions, seeds, shapes, tolerances and actual results. State which checks
   were unavailable. Keep benchmark inputs identical across comparisons.
4. Keep collectives, process groups and model configuration in the consumer.
   Update the [support table](docs/operators.md) and any affected examples.

Keep third-party notices intact. Submit source changes and reproducible build
instructions. Exclude local binaries, compiler outputs, credentials, machine paths
and raw training data. For sensitive issues follow [SECURITY.md](SECURITY.md).
