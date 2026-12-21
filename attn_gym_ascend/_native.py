import os
from functools import cache, lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path

import torch

from ._common import chunk_indices


def _has_overlay(name):
    import fla_npu

    # The Stable ABI launcher opens the plural list in order. Check the
    # actual package paths, including the base library at the end.
    overlays = fla_npu.overlay_vendor_names()
    if name not in overlays:
        return False
    root = Path(files("fla_npu")) / "opp/vendors"
    expected = [
        (root / vendor / "op_api/lib/libcust_opapi.so").resolve()
        for vendor in (*overlays, "fla_npu_transformer")
    ]
    libraries = os.environ.get("FLA_NPU_OP_API_LIBS", "").split(os.pathsep)
    return libraries == list(map(str, expected)) and all(lib.is_file() for lib in expected)


@cache
def check_gdn_backward():
    """Block training with known incorrect gate gradients on the pinned build."""
    try:
        installed = version("flash-linear-attention-npu-a5")
    except PackageNotFoundError:
        return
    if installed == "26.11.0.dev20261207+db3d36b" and not _has_overlay("fla_npu_overlay_gdn921"):
        raise RuntimeError(
            "GDN backward on this FLA-NPU build can produce inaccurate A_log and dt_bias "
            "gradients. Install and enable fla_npu_overlay_gdn921, then restart Python. "
            "See docs/native.md."
        )


@cache
def _load_library():
    try:
        path = files("attn_gym_ascend_native").joinpath("libattn_gym_ascend.so")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "KDA backward requires the local attn-gym-ascend-native wheel. See docs/native.md."
        ) from exc

    import torch_npu  # noqa: F401

    if os.environ.get("ATTN_GYM_ASCEND_OP_API_LIB"):
        raise RuntimeError(
            "Unset ATTN_GYM_ASCEND_OP_API_LIB and restart Python. "
            "The launcher uses FLA-NPU's active overlays."
        )

    # The optional Ascend 950 backward accepts already-transformed gates. Loading the
    # stock tiling implementation instead would require raw gates and A_log.
    vendor = "fla_npu_overlay_attn_gym_kda"
    if not _has_overlay(vendor):
        raise RuntimeError(
            f"Missing {vendor} in FLA-NPU's active overlays. KDA backward requires "
            "the local Ascend 950 wheel. See docs/native.md and restart Python after installation."
        )

    if not path.is_file():
        raise RuntimeError(
            f"Missing {path}. Build and install the local Ascend 950 wheel (docs/native.md)."
        )
    torch.ops.load_library(str(path))


def _op(name):
    _load_library()
    return getattr(torch.ops.attn_gym_ascend, name).default


@lru_cache(maxsize=1)
def _kda_metadata(offsets, chunk_size):
    # The native operator reads these two host arrays. Key by value so a
    # new packed layout cannot reuse the previous chunk schedule.
    return (
        torch.tensor(offsets, dtype=torch.int64, device="cpu"),
        torch.tensor(chunk_indices(offsets, chunk_size), dtype=torch.int64, device="cpu"),
    )


def _stream():
    return torch.npu.current_stream().npu_stream


def chunk_kda_fwd(q, k, v, gate, beta, *, cu_seqlens, scale, chunk_size):
    from fla_npu.ops import ascendc

    # FLA appends the caller's initial state to the eleven kernel results.
    return ascendc.npu_chunk_kda_fwd(
        q,
        k,
        v,
        gate,
        beta,
        layout="NTD",
        cu_seqlens=cu_seqlens,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=True,
        lower_bound=-5.0,
        use_gate_in_kernel=False,
        disable_recompute=True,
    )[:-1]


def chunk_kda_bwd(
    q,
    k,
    v,
    beta,
    gk,
    Aqk,
    Akk,
    w,
    qg,
    kg,
    v_new,
    h,
    d_o,
    raw_g,
    *,
    cu_seqlens,
    scale,
    chunk_size,
):
    offsets, indices = _kda_metadata(tuple(cu_seqlens), chunk_size)
    return _op("chunk_kda_bwd")(
        q,
        k,
        v,
        beta,
        gk,
        Aqk,
        Akk,
        w,
        qg,
        kg,
        v_new,
        h,
        d_o,
        raw_g,
        offsets,
        indices,
        scale,
        chunk_size,
        3,
        _stream(),
    )


def causal_conv1d_fwd(x, weight, *, cu_seqlens):
    from fla_npu.ops import ascendc

    return ascendc.causal_conv1d_fn(
        x, weight, None, query_start_loc_cpu=cu_seqlens, activation=None
    )


def causal_conv1d_bwd(x, weight, grad_output, *, cu_seqlens, preactivation):
    from fla_npu.ops import ascendc

    return ascendc.causal_conv1d_bwd(
        x,
        preactivation,
        weight,
        grad_output,
        query_start_loc=cu_seqlens,
        activation=int(preactivation is not None),
        input_layout="TND",
    )
