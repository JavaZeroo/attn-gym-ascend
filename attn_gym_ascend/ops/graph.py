# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""FX boundary transfers for the optional graph operators."""

import logging

import torch

logger = logging.getLogger(__name__)

# A consumer chooses its checkpointing policy. Keep the symbolic names lazy
# because optional implementations may be loaded after the graph passes.
SAVE_OP_PATHS = (
    "attn_gym_ascend.varlen_attention.default",
    "attn_gym_ascend.attn_res_fwd.default",
    "attn_gym_ascend.causal_conv1d_fwd.default",
    "attn_gym_ascend.kda_fwd.default",
)


@torch.library.custom_op("attn_gym_ascend::host_sequence_boundaries", mutates_args=())
def host_sequence_boundaries(boundaries: torch.Tensor) -> torch.Tensor:
    return boundaries.to("cpu", copy=True, memory_format=torch.contiguous_format)


@host_sequence_boundaries.register_fake
def _(boundaries):
    return torch.empty_like(boundaries, device="cpu", memory_format=torch.contiguous_format)


host_sequence_boundaries.register_effect(torch.library.EffectType.ORDERED)


def boundary_arguments():
    # Optional kernels may be registered after the pipeline has been imported.
    namespace = torch.ops.attn_gym_ascend
    result = {}
    for name, arguments in (
        ("causal_conv1d_fwd", ("cu_seqlens",)),
        ("causal_conv1d_bwd", ("cu_seqlens",)),
        ("kda_fwd", ("cu_seqlens",)),
        ("kda_bwd", ("cu_seqlens",)),
        ("varlen_attention", ("cu_q", "cu_k")),
        ("varlen_attention_backward", ("cu_q", "cu_k")),
    ):
        packet = getattr(namespace, name, None)
        if packet is not None:
            result[packet.default] = arguments
    return result


def share_host_sequence_boundaries_pass(gm, example_inputs=None):
    """Copy each distinct device boundary tensor once before its first consumer."""
    del example_inputs
    arguments_by_op = boundary_arguments()
    copies = {}
    for node in list(gm.graph.nodes):
        names = arguments_by_op.get(node.target, ())
        if not names:
            continue
        arguments = {arg.name: i for i, arg in enumerate(node.target._schema.arguments)}
        for name in names:
            index = arguments[name]
            source = node.kwargs.get(name) if name in node.kwargs else node.args[index]
            if not isinstance(source, torch.fx.Node):
                continue
            value = source.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.device.type == "cpu":
                continue
            if source not in copies:
                with gm.graph.inserting_before(node):
                    copied = gm.graph.call_function(
                        torch.ops.attn_gym_ascend.host_sequence_boundaries.default,
                        (source,),
                    )
                copied.meta = dict(source.meta)
                copied.meta["val"] = torch.empty_like(
                    value, device="cpu", memory_format=torch.contiguous_format
                )
                copies[source] = copied
            if name in node.kwargs:
                node.kwargs = {**node.kwargs, name: copies[source]}
            else:
                args = list(node.args)
                args[index] = copies[source]
                node.args = tuple(args)
    gm.graph.lint()
    gm.recompile()
    logger.info("Shared %d host sequence-boundary copies", len(copies))
    return gm
