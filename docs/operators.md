# Operator support

This table counts the public training and generation entry points in
`attn_gym.linear`, `attn_gym.sparse` and `attn_gym.mla` that the plugin implements.
It excludes masks, utilities, autograd helpers and explicitly imported local
operators. Check the installed set with `python -m attn_gym_ascend`.
The levels refer to [these exact source builds](upstream.md). The last column
counts the 345 passing cases in the main [Ascend 950 suite](validation.md)
with all ten patches. It excludes supplemental checks and counts a sequence
of four decode updates as one case.

| Entry point | Since level | Supported path | Cases passed |
| --- | ---: | --- | ---: |
| [`chunk_gdn`](../attn_gym_ascend/gdn.py) | 0 | Dense and packed BF16 GDN, including grouped value heads | 39 |
| [`chunk_kda`](../attn_gym_ascend/kda.py) | 0 | Dense and packed BF16 KDA with transformed gates | 39 |
| [`gate_transform`](../attn_gym_ascend/primitives.py) | 6 | Softplus and bounded gate transforms | 18 |
| [`l2norm`](../attn_gym_ascend/primitives.py) | 6 | Row normalization with optional active token boundary | 30 |
| [`causal_conv1d`](../attn_gym_ascend/short_conv.py) | 6 | Batch-one BF16 training with optional SiLU | 30 |
| [`lightning_indexer`](../attn_gym_ascend/indexer.py) | 6 | Causal top-k selection, BF16 or FP16, width 64 or 128 | 24 |
| [`gather_attn`](../attn_gym_ascend/swa.py) | 6 | Sliding windows, gathered keys, shared KV and supported MLA layouts | 12 |
| [`causal_conv1d_decode`](../attn_gym_ascend/decode.py) | 7 | One-token convolution with caller-owned cache | 6 |
| [`recurrent_gdn_decode`](../attn_gym_ascend/decode.py) | 7 | One GDN state update per active request | 27 |
| [`recurrent_kda_decode`](../attn_gym_ascend/decode.py) | 7 | One KDA state update per active request | 42 |
| [`paged_causal_conv1d`](../attn_gym_ascend/paged.py) | 8 | Multi-token convolution prefill | 6 |
| [`paged_chunk_gdn`](../attn_gym_ascend/paged.py) | 8 | GDN prefill across request slots | 18 |
| [`paged_chunk_kda`](../attn_gym_ascend/paged.py) | 8 | KDA prefill across request slots | 15 |
| [`paged_lightning_indexer`](../attn_gym_ascend/cache.py) | 10 | Read-only paged index selection | 12 |
| [`paged_mla_decode`](../attn_gym_ascend/cache.py) | 10 | Read-only paged MLA | 9 |
| [`paged_sparse_decode`](../attn_gym_ascend/cache.py) | 10 | Read-only paged sparse attention | 18 |

The full patch set covers 16 of the 18 entry points in this scope. General
`recurrent_gdn` and `recurrent_kda` have no NPU handler. Their single-step
`*_decode` variants have separate state and layout contracts. Level 9 fixes
a singleton stride issue. Use level 10 for the complete generation path.

## Important input contracts

- **Chunk training** uses batch one, K and V width 128, BF16 Q/K/V and FP32 gates.
  GDN accepts BF16 or FP32 beta. KDA requires FP32 beta, `fastmath=True` and
  finite transformed gates in `[-5, 0]`. The public handlers expect normalized
  Q/K and return `(output, None)`. They reject initial and final recurrent state.
  The chunk and paged KDA paths check gate extrema on the host before
  launching work. They reject stream capture during this check.
  See [native dependencies](native.md) before running backward.
- **Packing** uses contiguous int32 cumulative offsets on the input device, starting
  at zero and ending at T. Repeated offsets permit empty documents. The host metadata
  cache observes tensor identity and version. Update offsets using normal PyTorch
  operations or a new tensor. Direct storage writes can bypass the version counter.
- **Sparse training** supports a subset of Attention Gym layouts. The generic
  [gather path](../attn_gym_ascend/ops/gather.py) accepts BF16 head widths 64,
  128, 256 and 512. Its FP32 log-sum-exp is auxiliary. The atomic backward rejects
  a deterministic execution requirement. Pure windows with width 512, shared KV,
  a sink and no sparse slots use SparseFlashMLA. An independent trainable empty
  sparse pool receives a matching empty gradient. A paged read has different shape limits.
- **Stateful generation** is inference-only. Keep state pools and output buffers
  separate from read-only inputs. The caller owns the allocation and lifetime of
  state slots. Paged prefill needs host metadata. Do not assume full graph capture.
  See [decode](../examples/check_decode.py), [prefill](../examples/check_prefill.py)
  and [read-only cache](../examples/check_read_cache.py) for complete examples.

## Explicit local APIs

These helpers are called directly by a framework when its layout or signature
falls outside the public Attention Gym API. Import individual
[`attn_gym_ascend.ops` modules](../attn_gym_ascend/ops/) on demand. Optional
packages are required only for the paths that use them.

| Family | Starting points | What the consumer supplies |
| --- | --- | --- |
| Projection and state | `gdn.fused_gdn`, `short_conv.packed_conv1d`, `ops.kda`, `ops.kda_scan.KDAStateScan` | Projections, packed offsets, state exchange callback |
| Sparse and compressed | `ops.sparse`, `ops.sparse_attention`, `ops.indexer_kl`, `ops.compressed`, `ops.quant_indexer` | Document boundaries, selected keys, teacher and cache layout |
| Attention and position | `ops.fusion`, `ops.varlen`, `ops.qsa`, `ops.mla`, `ops.rope`, `ops.rotary_mul` | Mask, positions, head layout and rotary cache |
| Normalization and residuals | `ops.norm`, `ops.gated_norm`, `ops.grouped_norm`, `ops.activation`, `ops.residual`, `ops.mhc` | Precision policy, gates and residual stream |
| Local expert computation | `ops.gmm`, `ops.permute`, `ops.router`, `ops.mxfp4`, `ops.mxfp8` | Local tokens, scales, routing choices and expert weights |
| Training utilities | `ops.loss`, `ops.graph`, `ops.conv_graph`, `ops.attention_residual` | Label policy, graph boundaries and recomputation policy |

Depending on the chosen implementation, these paths can require
`cann_ops_transformer`, `cann_ops_nn`, Triton-Ascend, TileKernels, FSDPTurbo,
TorchAO-Ascend or `cannbot-dsl-ops`. Having a Python adapter does not establish
device coverage for every kernel. Distributed MoE communication and context
parallel scheduling stay with the consumer.

The 16 public checks exclude the following model-specific paths.

- `ops.residual.gated_residual(triton_mix=False)` requires
  `cann_ops_transformer_custom.ops.mhc.text_gated_residual` and the matching
  TextGatedResidual forward and backward OPP components. The Triton path uses
  `fsdp_turbo.ops.text_gated_residual`.
- mHC pre-mix training requires both `cann_ops_transformer.ops.mhc_pre_sinkhorn`
  and `mhc_pre_sinkhorn_backward_v2`. The post operator is independent. The public
  suite does not validate mHC pre-mix training, TextGatedResidual or quantized
  QLI/QSLI block selection on a device.
- The partial rotary and mHC adapters import the vendor operators on use. Importing
  those Python modules alone is insufficient to check the installed kernel versions.
