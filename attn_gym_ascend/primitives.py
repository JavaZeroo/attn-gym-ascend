import torch
import torch.nn.functional as F

from ._common import require_a5


def gate_transform(
    raw_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    kind: str,
    lower_bound: float | None,
    fastmath: bool,
    kernel_options,
) -> torch.Tensor:
    require_a5(raw_gate.device)
    if kernel_options:
        raise ValueError("Ascend gate_transform does not accept kernel options")
    # Standard PyTorch arithmetic is valid with either fastmath policy.
    gate_input = raw_gate.float() + dt_bias
    amplitude = A_log.exp().view(1, 1, -1, *([1] * (raw_gate.ndim - 3)))
    if kind == "bounded":
        return lower_bound * torch.sigmoid(amplitude * gate_input)
    if kind == "softplus":
        return -amplitude * F.softplus(gate_input)
    raise ValueError(f"unknown gate transform {kind!r}")


def l2norm(
    x: torch.Tensor,
    eps: float,
    *,
    cu_seqlens: torch.Tensor | None,
    kernel_options,
) -> torch.Tensor:
    require_a5(x.device)
    if kernel_options:
        raise ValueError("Ascend l2norm does not accept kernel options")
    # Each row is independent. A packed inactive suffix cannot affect active rows.
    width = x.shape[-1]
    if x.device.type == "npu" and x.dtype == torch.bfloat16 and width == 128 and eps == 1e-6:
        import torch_npu

        # RMSNorm uses mean(x**2), while L2Norm uses sum(x**2). Keep the
        # scaling factor in FP32 to avoid an extra BF16 rounding of every row.
        gamma = torch.full((width,), width**-0.5, device=x.device, dtype=torch.float32)
        return torch_npu.npu_rms_norm(x, gamma, epsilon=eps / width)[0]
    x_float = x.float()
    return (x_float * torch.rsqrt(x_float.square().sum(-1, keepdim=True) + eps)).type_as(x)
