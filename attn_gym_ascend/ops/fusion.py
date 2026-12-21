# SPDX-License-Identifier: BSD-3-Clause
"""Dense attention using explicit BNSD masks or TND item ends."""

import torch
import torch.nn.functional as F


class SavedFusionAttention(torch.autograd.Function):
    """Expose FA output and statistics to the caller's saved-tensor hooks."""

    @staticmethod
    def forward(ctx, q_BHTK, k_BHSK, v_BHSK, mask_BHTS, scale):
        import torch_npu

        output_BHTK, softmax_max, softmax_sum, *_ = torch_npu.npu_fusion_attention(
            q_BHTK,
            k_BHSK,
            v_BHSK,
            head_num=q_BHTK.shape[1],
            input_layout="BNSD",
            atten_mask=mask_BHTS,
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
        )
        ctx.save_for_backward(
            q_BHTK,
            k_BHSK,
            v_BHSK,
            output_BHTK,
            softmax_max,
            softmax_sum,
        )
        ctx.mask = mask_BHTS
        ctx.scale = scale
        return output_BHTK

    @staticmethod
    def backward(ctx, grad_BHTK):
        import torch_npu

        (
            q_BHTK,
            k_BHSK,
            v_BHSK,
            output_BHTK,
            softmax_max,
            softmax_sum,
        ) = ctx.saved_tensors
        grad_q, grad_k, grad_v, *_ = torch_npu.npu_fusion_attention_grad(
            q_BHTK,
            k_BHSK,
            v_BHSK,
            grad_BHTK.contiguous(),
            head_num=q_BHTK.shape[1],
            input_layout="BNSD",
            atten_mask=ctx.mask,
            scale_value=ctx.scale,
            keep_prob=1.0,
            sparse_mode=0,
            attention_in=output_BHTK,
            softmax_max=softmax_max,
            softmax_sum=softmax_sum,
        )
        return grad_q, grad_k, grad_v, None, None


def fusion_attention(q_THK, k_THK, v_THV, mask_1HSS, scale=None, *, cpu_offload=True):
    """Preserve the token mask and MLA's unequal query/value head dims."""
    import torch_npu

    value_dim = v_THV.shape[-1]
    # Match the fused kernel head width; padding leaves attention scores unchanged.
    # Slice off the extra output channels below to restore MLA value dimensions.
    v_THK = F.pad(v_THV, (0, q_THK.shape[-1] - value_dim))
    q_1HTK = q_THK.transpose(0, 1).unsqueeze(0).contiguous()
    k_1HSK = k_THK.transpose(0, 1).unsqueeze(0).contiguous()
    v_1HSK = v_THK.transpose(0, 1).unsqueeze(0).contiguous()
    scale = q_THK.shape[-1] ** -0.5 if scale is None else scale
    if (
        cpu_offload
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q_1HTK, k_1HSK, v_1HSK))
    ):
        out_1HTK = SavedFusionAttention.apply(q_1HTK, k_1HSK, v_1HSK, mask_1HSS, scale)
    else:
        out_1HTK = torch_npu.npu_fusion_attention(
            q_1HTK,
            k_1HSK,
            v_1HSK,
            head_num=q_THK.shape[1],
            input_layout="BNSD",
            atten_mask=mask_1HSS,
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
    return out_1HTK.squeeze(0).transpose(0, 1)[..., :value_dim]


def packed_attention(q_THK, k_THK, v_THV, ends):
    """Run independent non-causal items from a cumulative list of token ends."""
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q_THK.contiguous(),
        k_THK.contiguous(),
        v_THV.contiguous(),
        q_THK.size(1),
        "TND",
        scale=q_THK.size(-1) ** -0.5,
        actual_seq_qlen=ends,
        actual_seq_kvlen=ends,
        sparse_mode=0,
    )[0]
