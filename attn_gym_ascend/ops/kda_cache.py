# SPDX-License-Identifier: BSD-3-Clause
"""KDA on a caller-managed cache with a decode prefix and a packed prefill suffix."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from .._common import check_kda_bound, check_kda_gain


class Decode(NamedTuple):
    kernel: Callable
    tokens: int
    starts: torch.Tensor
    slots: torch.Tensor


class Prefill(NamedTuple):
    kernel: Callable
    starts: torch.Tensor | list
    chunks: torch.Tensor | list
    slots: torch.Tensor
    resume: torch.Tensor


def cached_kda(
    packed_TC,
    gate_THK,
    beta_TH,
    a_H,
    bias_HK,
    state,
    out_THK,
    *,
    lower_bound,
    decode: Decode | None = None,
    prefill: Prefill | None = None,
):
    """Call vendor kernels without importing their serving runtime.

    Each projection has shape [T,H,K]. The caller owns routing, live
    token counts, slot validity/uniqueness and the cache layout. The
    recurrent kernel updates its own slots. Prefill returns one final
    state per selected sequence. The caller may supply a padded output.
    """
    tokens = packed_TC.size(0)
    split = 0 if decode is None else decode.tokens
    if not 0 <= split <= tokens or (split < tokens) != (prefill is not None):
        raise ValueError("decode and prefill must cover the projected tokens")
    if tokens == 0:
        return
    check_kda_bound(lower_bound)
    check_kda_gain(a_H, bounded=True)
    heads, width = gate_THK.shape[-2:]
    q, k, v = (part.reshape(1, tokens, heads, width) for part in packed_TC.chunk(3, dim=-1))
    gate = gate_THK[:tokens].unsqueeze(0)
    beta = beta_TH[:tokens].float().sigmoid().unsqueeze(0)
    a, bias = a_H.float(), bias_HK.flatten().float()
    if decode is not None and split:
        y = decode.kernel(
            q[:, :split],
            k[:, :split],
            v[:, :split],
            gate[:, :split],
            beta[:, :split],
            state,
            decode.starts,
            decode.slots,
            a,
            bias,
            lower_bound=lower_bound,
        )
        out_THK[:split].copy_(y[0])
    if prefill is not None:
        ids = prefill.slots.long()
        initial = state.index_select(0, ids)
        # Allocators can recycle stale or NaN contents. Multiplying by
        # a zero mask would still leak NaNs into a new document.
        initial.masked_fill_(~prefill.resume.reshape(-1, 1, 1, 1), 0)
        y, final = prefill.kernel(
            q[:, split:],
            k[:, split:],
            v[:, split:],
            gate[:, split:],
            beta[:, split:],
            initial,
            prefill.starts,
            prefill.chunks,
            a,
            bias,
            lower_bound=lower_bound,
        )
        state.index_copy_(0, ids, final.to(state.dtype))
        out_THK[split:tokens].copy_(y[0])
