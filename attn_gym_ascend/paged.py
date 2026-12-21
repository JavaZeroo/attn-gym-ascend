# SPDX-License-Identifier: BSD-3-Clause
"""Ascend multi-token prefill over the same value-major pools as one-token decode.

FLA consumes host sequence boundaries. Slot ids, initial masks and states stay
on the device. A private workspace isolates padding, null and reused slots.
"""

from itertools import pairwise

import torch

from ._common import check_kda_gate, chunk_indices
from .decode import _checked, _declare, _device, _gather, _inference, _validate

_chunk = _declare(
    "paged_chunk",
    "(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) state, "
    "Tensor slots, Tensor? initial, Tensor? cu, Tensor(b!) out, float scale) -> ()",
    (5, 9),
)
_conv = _declare(
    "paged_conv",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor slots, Tensor? initial, Tensor? cu, "
    "str? activation) -> Tensor",
    (2,),
)


def _options(options):
    opts = dict(options or {})
    if (
        opts.pop("backend", "auto") not in ("auto", "fused")
        or opts.pop("batch_invariant", False) is not False
        or opts
    ):
        raise ValueError("Unsupported Ascend paged kernel_options")


def _routes(x, cu, state, slots, initial):
    if x.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise NotImplementedError("Ascend paged prefill needs host metadata outside graph capture")
    b, t = x.shape[:2]
    if cu is None:
        ends = [i * t for i in range(b + 1)]
    else:
        ends = cu.cpu().tolist()
    if (
        len(ends) != slots.shape[0] + 1
        or ends[0] != 0
        or ends[-1] > b * t
        or any(a > z for a, z in pairwise(ends))
    ):
        raise ValueError("Invalid packed offsets for Ascend prefill")
    # Repeated ends are empty requests. A fresh one must still clear its slot.
    active = [i for i, (a, z) in enumerate(pairwise(ends), 1) if z > a]
    starts = [0, *(ends[i] for i in active)]
    local = _gather(state, len(slots), slots, initial)
    return starts, active, local


def _finish(state, local, slots, cu, result, out):
    from .ops._state_slots import copy_slots

    if result is not None:
        live = (slots > 0) & (slots < state.size(0))
        if cu is None:
            live = live[:, None].expand(-1, out.size(1)).reshape(-1)
        else:
            live = torch.repeat_interleave(live, cu[1:] - cu[:-1], output_size=result.size(0))
        result.masked_fill_(~live.view(-1, *([1] * (result.ndim - 1))), 0)
        out.view(-1, *out.shape[2:])[: result.size(0)].copy_(result)
    copy_slots(state, local[1:], slots, write=True)


def _forward(q, k, v, gate, beta, scale, starts, active, local):
    from fla_npu.ops import ascendc

    n = starts[-1]
    rows = torch.tensor(active, dtype=torch.long, device=q.device)
    inputs = [t.flatten(0, 1)[:n].contiguous() for t in (q, k, v, gate.float(), beta.float())]
    kwargs = {
        "initial_state": local.index_select(0, rows).float(),
        "output_final_state": True,
        "scale": scale,
        "cu_seqlens": starts,
        "state_v_first": True,
        "chunk_size": 64,
    }
    if gate.ndim == 4:
        check_kda_gate(inputs[3])
        result, final, *_ = ascendc.npu_chunk_kda_fwd(
            *inputs,
            layout="TND",
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=False,
            **kwargs,
        )
    else:
        group = v.size(2) // q.size(2)
        if group > 1:
            for i in (0, 1):
                inputs[i] = inputs[i].repeat_interleave(group, dim=1)
        result, final, *_ = ascendc.npu_chunk_gated_delta_rule_fwd(
            *(t.unsqueeze(0) for t in inputs),
            layout="BSND",
            chunk_indices=chunk_indices(tuple(starts), 64),
            **kwargs,
        )
        result = result.squeeze(0)
    local.index_copy_(0, rows, final.to(local.dtype))
    return result


@torch.library.register_kernel(_chunk, None)
def _chunk_impl(q, k, v, gate, beta, state, slots, initial, cu, out, scale):

    _validate(state, (q, k, v, gate, beta, slots, initial, cu), out, paged=True)
    with _device(state):
        starts, active, local = _routes(q, cu, state, slots, initial)
        result = None
        if active:
            result = _forward(q, k, v, gate, beta, scale, starts, active, local)
        _finish(state, local, slots, cu, result, out)


@torch.library.register_fake(_chunk)
def _fake_chunk(*args):
    return None


def _paged_chunk(
    q,
    k,
    v,
    gate,
    beta,
    state,
    slots,
    *,
    has_initial_state,
    cu_seqlens,
    scale,
    kernel_options,
    state_checkpoints,
    replay_state,
    out,
):
    _inference(q, k, v, gate, beta, state, out)
    _options(kernel_options)
    if state_checkpoints is not None or replay_state is not None:
        raise NotImplementedError("Ascend paged prefill does not support checkpoints or replay")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)) or state.shape[-2:] != (128, 128):
        raise ValueError("Ascend prefill requires BF16 QKV and K=V=128")
    if any(t.dtype not in (torch.bfloat16, torch.float32) for t in (gate, beta)):
        raise TypeError("Ascend prefill expects BF16 or FP32 gate and beta")
    if out is None:
        out = v.new_zeros(v.shape) if cu_seqlens is not None else v.new_empty(v.shape)
    slots = _checked(
        state, slots, (q, k, v, gate, beta, has_initial_state, cu_seqlens), out, paged=True
    )
    _chunk(q, k, v, gate, beta, state, slots, has_initial_state, cu_seqlens, out, scale)
    return out


# The validated scalar/channel gate ranks distinguish the two state equations.
paged_chunk_gdn = paged_chunk_kda = _paged_chunk


@torch.library.register_kernel(_conv, None)
def _conv_impl(x, weight, state, slots, initial, cu, activation):
    from fla_npu.ops import ascendc

    _validate(state, (x, weight, slots, initial, cu), paged=True)
    with _device(state):
        starts, active, local = _routes(x, cu, state, slots, initial)
        result = None
        if active:
            result = ascendc.npu_causal_conv1d_fn(
                x.flatten(0, 1)[: starts[-1]].contiguous(),
                weight.T.contiguous(),
                None,
                conv_states=local,
                query_start_loc_cpu=starts,
                cache_indices_cpu=active,
                has_initial_state_cpu=[1] * len(active),
                activation=activation,
                null_block_id=0,
                pad_slot_id=-1,
            )
        out = x.new_zeros(x.shape) if cu is not None else x.new_empty(x.shape)
        _finish(state, local, slots, cu, result, out)
        return out


@torch.library.register_fake(_conv)
def _fake_conv(x, weight, state, slots, initial, cu, activation):
    return x.new_empty(x.shape)


def paged_causal_conv1d(
    x, weight, state, slots, *, has_initial_state, cu_seqlens, activation, kernel_options
):
    _inference(x, weight, state)
    _options(kernel_options)
    if x.dtype != torch.bfloat16 or weight.size(1) != 4 or x.size(2) % 16:
        raise ValueError(
            "Ascend paged convolution requires BF16, width four and C divisible by 16"
        )
    if activation not in (None, "silu"):
        raise ValueError("Ascend paged convolution supports only SiLU or no activation")
    slots = _checked(state, slots, (x, weight, has_initial_state, cu_seqlens), paged=True)
    return _conv(x, weight, state, slots, has_initial_state, cu_seqlens, activation)
