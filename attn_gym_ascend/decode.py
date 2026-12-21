# SPDX-License-Identifier: BSD-3-Clause
"""One-token Attention Gym decode hooks on caller-owned value-major state pools.

GDN/KDA pools are [slots,H,V,K], convolution pools [slots,W-1,C]. The
public Attention Gym APIs check the shapes, placement, and index dtypes.
There is no hidden per-request state or host read of live token counts.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch._subclasses.functional_tensor import (
    FunctionalTensor,
    FunctionalTensorMode,
    PythonFunctionalizeAPI,
)

from ._common import require_a5

# Mutating custom_op bumps versions before the backend can reject aliases.
# Like Gym's history-pool ops, bump only after a successful dispatch.
_LIBRARY = torch.library.Library("attn_gym_ascend", "FRAGMENT")


def _declare(name, schema, mutable):
    _LIBRARY.define(name + schema)
    op = getattr(torch.ops.attn_gym_ascend, name).default

    def run(keys, *args, **kwargs):
        result = op.redispatch(keys & torch._C._after_ADInplaceOrView_keyset, *args, **kwargs)
        torch.autograd.graph.increment_version([args[i] for i in mutable])
        return result

    _LIBRARY.impl(name, run, "ADInplaceOrView", with_keyset=True)
    return op


_step = _declare(
    "decode_step",
    "(Tensor packed, Tensor gate, Tensor beta, Tensor a, Tensor bias, Tensor(a!) state, "
    "Tensor slots, Tensor? initial, Tensor(b!) out, float scale, float? lower_bound) -> ()",
    (5, 8),
)
_conv = _declare(
    "conv_decode",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor? slots, Tensor? initial, str? activation) -> Tensor",
    (2,),
)


def _device(state):
    return torch.npu.device(state.device) if state.device.type == "npu" else nullcontext()


def _inference(*tensors):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise ValueError("Ascend stateful execution is inference-only")


def _storage_overlaps(left, right):
    # Independently wrapped DLPack buffers can alias despite different
    # StorageImpl identities. Decode requires separate storage for writes.
    a, b = left.untyped_storage(), right.untyped_storage()
    return a.data_ptr() < b.data_ptr() + b.nbytes() and b.data_ptr() < a.data_ptr() + a.nbytes()


def _validate(pool, inputs, out=None, paged=False):
    # Inside the opaque boundary so storage checks see the actual operands.
    require_a5(pool.device)
    if not torch.is_inference_mode_enabled() and (
        pool.is_inference() or (out is not None and out.is_inference())
    ):
        raise RuntimeError(
            "An inference pool or output must be written under torch.inference_mode()"
        )
    if paged:
        # The paged API permits disjoint token views of one allocation.
        from attn_gym.linear._delta_rule.paged_state import tensors_overlap as overlaps
    else:
        overlaps = _storage_overlaps
    if any(overlaps(pool, t) for t in inputs if t is not None):
        raise ValueError("The state pool must not alias a read-only input")
    if out is not None and any(overlaps(out, t) for t in (*inputs, pool) if t is not None):
        raise ValueError("The output buffer must not alias a read-only input or state")
    if not pool.size(0) or not pool[0].is_contiguous():
        raise ValueError("Ascend requires contiguous rows within each slot")


# Functionalization clones mutable inputs before calling their kernel. Read
# the actual buffers first. The small immutable routing vector (or a decode
# weight) feeds the kernel, so the compiler cannot drop or reorder the check.
_LIBRARY.define("validate_cache(Tensor pool, Tensor?[] inputs, Tensor? out, bool paged) -> Tensor")
_check = torch.ops.attn_gym_ascend.validate_cache.default


@torch.library.register_kernel(_check, None)
def _check_impl(pool, inputs, out, paged):
    _validate(pool, inputs, out, paged)
    return inputs[0].clone()


@torch.library.register_fake(_check)
def _fake_check(pool, inputs, out, paged):
    return inputs[0].clone()


def _original(wrapper, value):
    # Remember the graph input on the temporary functionalization wrapper
    # only. Never retain a reference on the user's tensor or between graphs.
    if not isinstance(wrapper, FunctionalTensor):
        return value
    if not hasattr(wrapper, "_gym_original"):
        wrapper._gym_original = value
    return wrapper._gym_original


@torch.library.register_torch_dispatch(_check, FunctionalTensorMode)
def _check_functional(mode, op, types, args, kwargs):
    # After an earlier write in this graph, the current pool is a clone.
    # Check that version (for views made in the graph) and the initial one
    # (for aliases supplied as distinct graph inputs, including DLPack).
    ctx = PythonFunctionalizeAPI(mode)
    pool, inputs, out, paged = args
    current, xs, result = ctx.unwrap_tensors((pool, inputs, out))
    initial = _original(pool, current)
    original_out = _original(out, result)
    with ctx.redispatch_to_next():
        checked = op(current, xs, result, paged)
        if initial is not current or original_out is not result:
            checked = op(initial, [checked, *xs], original_out, paged)
    return ctx.wrap_tensors((checked,))[0]


def _checked(pool, first, inputs, out=None, *, paged=False):
    if torch.compiler.is_compiling():
        return _check(pool, [first, *inputs], out, paged)
    return first


def _gather(pool, count, slots, initial):
    from .ops._state_slots import copy_slots

    # FLA reserves slot zero in some kernels. Give every row a private
    # positive slot so inactive rows can never race with a real request.
    if count < 1 or pool[0].numel() < 1 or (pool.size(0) > 1 and pool.stride(0) < pool[0].numel()):
        raise ValueError("Ascend expects nonempty, disjoint state slots")
    for name, value, dtype in (("slots", slots, torch.int32), ("initial", initial, torch.bool)):
        if value is not None and (
            value.device != pool.device
            or value.shape != (count,)
            or value.dtype != dtype
            or not value.is_contiguous()
        ):
            raise ValueError(f"Invalid {name} vector for {count} state slots")
    local = pool.new_empty((count + 1, *pool.shape[1:]))
    copy_slots(pool, local[1:], slots, initial)
    return local


def _workspace(pool, count, slots, initial):
    local = _gather(pool, count, slots, initial)
    offsets = torch.arange(count + 1, device=pool.device, dtype=torch.int32)
    return local, offsets


def _commit(pool, local, slots, output):
    from .ops._state_slots import copy_slots

    copy_slots(pool, local[1:], slots, write=True)
    if slots is not None:
        inactive = (slots <= 0) | (slots >= pool.size(0))
        output.masked_fill_(inactive.view(-1, *([1] * (output.ndim - 1))), 0)


@torch.library.register_kernel(_step, None)
def _step_impl(
    packed: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    a: torch.Tensor,
    bias: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    initial: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
    lower_bound: float | None,
) -> None:
    _validate(state, (packed, gate, beta, a, bias, slots, initial), out)
    with _device(state):
        from fla_npu.ops import ascendc

        n, heads = packed.size(0), state.size(1)
        width = (packed.size(1) - heads * 128) // 2
        q, k, v = (
            t.reshape(n, -1, 128).contiguous()
            for t in packed.split([width, width, heads * 128], 1)
        )
        local, offsets = _workspace(state, n, slots, initial)
        # The fused softplus forms log(1 + exp(x)). It loses small negative
        # tails before multiplying by exp(A_log) and can overflow on GDN.
        # Only the vendor's bounded interval can use the raw-gate path.
        # The vendor validates the bound after narrowing to FP32. Negative
        # subnormal bounds give exactly unit retention at this precision.
        if lower_bound is not None and -torch.finfo(torch.float32).tiny < lower_bound <= 0:
            lower_bound = 0.0
        bounded = lower_bound is not None and -5.0 <= lower_bound < 0
        gain = None
        raw = gate[0].float()
        if lower_bound == 0.0:
            value = torch.zeros_like(gate[0], dtype=torch.float32)
        elif lower_bound is not None:
            # Split exp(A_log) to keep a zero argument at zero even when
            # exp(A_log) alone would overflow. Beyond +/-160 the sigmoid
            # rounds to a constant at each sign for normal FP32 arguments.
            half = (0.5 * a).clamp(-80.0, 80.0)
            factor = half.exp()[:, None]
            # Two finite inputs can overflow before a small gain scales
            # them back into range. Avoid rescaling each operand in the
            # normal case, where large opposite terms may cancel exactly.
            argument = raw + bias
            value = torch.where(argument.isinf(), raw * factor + bias * factor, argument * factor)
            if bounded:
                gain = half
            else:
                logits = value * factor
                # Negative sigmoid tails may underflow before a large bound
                # rescales them. Below -40 the denominator rounds to one.
                half_tail = (0.5 * logits.clamp_max(-40.0)).exp()
                value = torch.where(
                    logits < -40.0,
                    (lower_bound * half_tail) * half_tail,
                    lower_bound * torch.sigmoid(logits),
                )
        else:
            argument = raw + bias
            log_gain = a if gate.ndim == 3 else a[:, None]
            # A5 flushes subnormal exp(x) to zero. For x < -40,
            # softplus(x) / exp(x) differs from one by < 3e-18.
            # Split the gain so a large positive argument can bring a
            # subnormal exp(log_gain) back into the normal range.
            factor = (0.5 * log_gain).clamp(-80.0, 80.0).exp()
            # softplus(x) rounds to x at the positive overflow boundary.
            scaled = torch.where(
                argument.isposinf(), raw * factor + bias * factor, factor * F.softplus(argument)
            )
            value = torch.where(
                argument < -40.0,
                -(log_gain + argument.clamp_max(-40.0)).exp(),
                -scaled * factor,
            )
        value = value.contiguous()
        common = {
            "ssm_state_indices": offsets[1:],
            "A_log": gain,
            "dt_bias": None,
            "use_qk_l2norm_in_kernel": True,
            "use_gate_in_kernel": bounded,
            "use_beta_sigmoid_in_kernel": True,
            "scale": scale,
        }
        if gate.ndim == 4:
            result, _ = ascendc.npu_recurrent_kda(
                q,
                k,
                v,
                value,
                beta[0].contiguous(),
                local,
                cu_seqlens=offsets,
                layout="TND",
                safe_gate=bounded,
                lower_bound=lower_bound if bounded else None,
                state_v_first=True,
                output_final_state=True,
                **common,
            )
        else:
            # GDN consumes [0, length_0, ..., length_N-1], not cumulative ends.
            lengths = offsets.clamp_max(1)
            result = ascendc.npu_recurrent_gated_delta_rule(
                q,
                k,
                v,
                local,
                beta=beta[0].contiguous(),
                g=value,
                actual_seq_lengths=lengths,
                **common,
            )
        _commit(state, local, slots, result)
        out.copy_(result.unsqueeze(0))


@torch.library.register_fake(_step)
def _fake_step(*args):
    return None


def _decode(packed, gate, beta, a, bias, state, slots, initial, out, scale, bound, invariant):
    _inference(packed, gate, beta, a, bias, state, out)
    if invariant:
        raise NotImplementedError("Ascend decode does not guarantee batch-invariant arithmetic")
    if packed.dtype != torch.bfloat16 or state.shape[-2:] != (128, 128):
        raise ValueError("Ascend decode requires BF16 QKV and K=V=128")
    if any(t.dtype not in (torch.bfloat16, torch.float32) for t in (gate, beta)):
        raise TypeError("Ascend decode expects BF16 or FP32 gate and beta")
    if bound is not None and bound < -torch.finfo(torch.float32).max:
        raise ValueError("Ascend KDA lower_bound must fit in FP32")
    heads = state.size(1)
    key_heads = (packed.size(1) // 128 - heads) // 2
    if gate.ndim == 3 and heads > 16 * key_heads:
        raise ValueError("Ascend GDN supports at most 16 value heads per key head")
    if gate.ndim == 4 and heads > 256:
        raise ValueError("Ascend KDA supports at most 256 heads")
    slots = _checked(state, slots, (packed, gate, beta, a, bias, initial), out)
    _step(packed, gate, beta, a, bias, state, slots, initial, out, scale, bound)
    return out


def recurrent_gdn_decode(
    packed, gate, beta, a, bias, state, slots, initial, spec_decode, out, scale, batch_invariant
):
    if spec_decode is not None:
        raise NotImplementedError("Ascend decode does not support speculative checkpoints")
    return _decode(
        packed, gate, beta, a, bias, state, slots, initial, out, scale, None, batch_invariant
    )


def recurrent_kda_decode(
    packed,
    gate,
    beta,
    a,
    bias,
    state,
    slots,
    initial,
    out,
    lower_bound,
    use_lower_bound,
    scale,
    batch_invariant,
):
    return _decode(
        packed,
        gate,
        beta,
        a,
        bias,
        state,
        slots,
        initial,
        out,
        scale,
        lower_bound if use_lower_bound else None,
        batch_invariant,
    )


@torch.library.register_kernel(_conv, None)
def _conv_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor | None,
    initial: torch.Tensor | None,
    activation: str | None,
) -> torch.Tensor:
    _validate(state, (x, weight, slots, initial))
    with _device(state):
        from fla_npu.ops import ascendc

        local, offsets = _workspace(state, x.size(0), slots, initial)
        result = ascendc.causal_conv1d_update(
            x.contiguous(),
            local,
            weight.T.contiguous(),
            bias=None,
            activation=activation,
            conv_state_indices=offsets[1:],
            query_start_loc=offsets,
            max_query_len=1,
            null_block_id=0,
            out=torch.empty_like(x, memory_format=torch.contiguous_format),
        )
        _commit(state, local, slots, result)
        return result


@torch.library.register_fake(_conv)
def _fake_conv(x, weight, state, slots, initial, activation):
    return x.new_empty(x.shape)


def causal_conv1d_decode(
    x, weight, state, *, state_indices, has_initial_state, activation, kernel_options
):
    _inference(x, weight, state)
    if x.dtype != torch.bfloat16 or weight.size(1) != 4:
        raise ValueError("Ascend convolution decode requires BF16 and width four")
    if x.size(1) % 16:
        raise ValueError("Ascend convolution channels must be a multiple of 16")
    if activation not in (None, "silu"):
        raise ValueError("Ascend convolution decode supports only SiLU or no activation")
    options = dict(kernel_options or {})
    if (
        options.pop("backend", "auto") not in ("auto", "fused")
        or options.pop("batch_invariant", False) is not False
        or options
    ):
        raise ValueError("Unsupported Ascend convolution decode kernel_options")
    weight = _checked(state, weight, (x, state_indices, has_initial_state))
    return _conv(x, weight, state, state_indices, has_initial_state, activation)
