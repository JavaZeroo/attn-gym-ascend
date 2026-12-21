from functools import cache, lru_cache
from itertools import pairwise
from threading import local
from weakref import ref

import torch


@cache
def _device_name(index: int) -> str:
    return torch.npu.get_device_name(index)


@torch.compiler.assume_constant_result
def _check_device_model(index: int) -> bool:
    # Graphs guard the input device. Its model is fixed and the underlying
    # torch_npu query cannot be traced by Dynamo.
    return _device_name(index).startswith("Ascend950")


def require_a5(device: torch.device) -> None:
    if device.type != "npu":
        raise ValueError(f"Ascend backends require NPU tensors, got {device}")
    index = torch.npu.current_device() if device.index is None else device.index
    if not _check_device_model(index):
        raise ValueError(
            f"This backend currently supports A5/Ascend950 only, got {_device_name(index)}"
        )


_last_offsets = local()


def host_offsets(cu_seqlens: torch.Tensor | None, tokens: int) -> list[int]:
    if cu_seqlens is None:
        return [0, tokens]
    # Q/K/V convolutions and the following chunk share the same packed
    # metadata. Read it once, without retaining the batch or its device storage.
    # Inference tensors lack a version counter, so always re-read them.
    tracked = not cu_seqlens.is_inference()
    if tracked:
        previous = getattr(_last_offsets, "entry", None)
        version = cu_seqlens._version
        if previous is not None:
            source, revision, ends = previous
            if source() is cu_seqlens and revision == version and ends[-1] == tokens:
                return list(ends)
    offsets = cu_seqlens.cpu().tolist()
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != tokens
        or any(end < start for start, end in pairwise(offsets))
    ):
        raise ValueError("Ascend requires nondecreasing offsets covering all tokens")
    unique = list(dict.fromkeys(offsets))
    if tracked:
        _last_offsets.entry = (ref(cu_seqlens), version, tuple(unique))
    return unique


@lru_cache(maxsize=1)
def chunk_indices(offsets: tuple[int, ...], chunk_size: int) -> tuple[int, ...]:
    """Sequence-major (document, chunk) pairs shared by the two FLA kernels."""
    return tuple(
        entry
        for seq, (start, end) in enumerate(pairwise(offsets))
        for chunk in range((end - start + chunk_size - 1) // chunk_size)
        for entry in (seq, chunk)
    )


def validate_chunk_options(op, initial_state, output_final_state, kernel_options):
    if kernel_options not in (None, {}, {"backend": "fused"}):
        raise ValueError(f"Ascend {op} supports only backend='fused'")
    if initial_state is not None or output_final_state:
        raise ValueError(f"Ascend {op} does not support recurrent state")


def check_kda_bound(lower_bound):
    if lower_bound is None or not -5.0 <= lower_bound < 0.0:
        raise ValueError("Ascend chunk KDA requires -5 <= lower_bound < 0")


def check_kda_gain(log_gain, *, bounded):
    """FLA computes the gain in FP32, before multiplying by the raw activation."""
    # +/-80 keeps exp(a) normal on devices that flush subnormals. Softplus
    # also exponentiates the input. Limit its gain so a flushed tail below
    # 2**-126 contributes less than one FP32 ulp to unit retention.
    limit = 80 if bounded else 64
    torch._assert_async(
        log_gain.detach().abs().amax() <= limit,
        f"Ascend raw KDA requires finite A_log in [-{limit}, {limit}]",
    )


def bounded_kda_limits(gain, bias):
    """Read both channel extrema once. Backward must not wait for queued work."""
    if gain.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise NotImplementedError("Raw KDA parameter validation requires a host check")
    # Equalize dtypes before reduction, especially for BF16 checkpoint parameters.
    limits = torch.stack([t.detach().float().abs().amax() for t in (gain, bias)]).cpu()
    a, b = limits.tolist()
    if not a <= 80:
        raise RuntimeError("Ascend raw KDA requires finite A_log in [-80, 80]")
    if not b < float("inf"):
        raise RuntimeError("Ascend raw KDA requires finite dt_bias")
    return limits


def kda_backward_gate(raw, bias, limits):
    """Prevent 0 * inf in FLA's bounded gain derivative for finite FP32 operands."""
    # Half an ulp at the FP32 ceiling is 2**103. Only inspect the channel
    # bias on the common path, never a token-sized activation. A finite bias
    # below that threshold cannot overflow even when added to FLT_MAX.
    if limits[1].item() < 2.0**103:
        return raw, bias
    # FLA computes dA = sum(dg * (raw + bias)). Even at A_log=-80,
    # |1e38 * exp(A_log)| > 1800, so both sigmoid derivatives are zero
    # there. Combining in FP32 before clamping preserves cancellation and
    # all unsaturated entries. The derivatives for raw and bias are equal
    # before the reduction over tokens.
    logits = raw.float() + bias.view(raw.shape[-2:])
    return logits.clamp_(-1e38, 1e38), torch.zeros_like(bias)


def check_kda_gate(gate):
    """Validate before FLA rescaling. Stronger decays can silently zero live outputs."""
    if gate.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise NotImplementedError("KDA gate validation requires a host check")
    if not gate.numel():
        return
    # One reduction and two host scalars. The previous boolean mask path
    # materialized three full-size temporaries. NaN must fail both bounds.
    low, high = torch.stack(torch.aminmax(gate.detach())).tolist()
    if not (-5.0 <= low and high <= 0.0):
        raise ValueError("Ascend chunk KDA requires finite log gates in [-5, 0]")
