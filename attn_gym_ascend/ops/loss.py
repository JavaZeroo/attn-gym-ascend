# SPDX-License-Identifier: BSD-3-Clause
"""Unnormalized local training loss for an explicit language model head."""

import torch


def chunked_cross_entropy(hidden_TD, weight_VD, labels, *, vt, ignore_index, store_logits):
    from fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused import (
        chunk_loss_cce_fused,
    )

    if hidden_TD.dtype != torch.bfloat16 or weight_VD.dtype != torch.bfloat16:
        raise TypeError("Fused CCE requires BF16 activations and weights")
    return chunk_loss_cce_fused(
        hidden_TD,
        weight_VD,
        labels,
        vt=vt,
        ignore_index=ignore_index,
        store_logits=store_logits,
    )
