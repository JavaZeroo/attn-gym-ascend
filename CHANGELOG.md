# Changelog

## 0.0.1a1

Initial source preview for Ascend 950.

- Register GDN and KDA through the Attention Gym device backend entry point.
- Provide optional source patches for training, decode, prefill and paged reads.
- Include direct local operators and optional TorchTitan integration examples.
- Separate the Python package from the local KDA launcher and GDN/KDA device
  builds. Reconstruct native inputs from pinned public sources and verify
  device object hashes and FLA-NPU ABI contracts.
- Provide a hash-pinned local wheelhouse build, including a C++20-compatible
  Triton-Ascend launcher, and a single verification command for all 16 handlers.
- Preserve gradients for independent empty sparse pools in pure sliding windows.
  Reject GDN backward without the fix on the known affected FLA build.
- Check the KDA launcher against its own headers and require matching library
  order, driver metadata and gather LSE results for performance evidence.
- Include CPU checks and NPU accuracy and timing programs.

See [supported inputs](docs/operators.md) and [validation limits](docs/validation.md)
before using the preview for training.
