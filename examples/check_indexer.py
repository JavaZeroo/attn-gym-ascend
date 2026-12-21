"""Check the public sparse API on A5, including packed document-local IDs."""

import torch


def check(boundaries, topk, *, random=False, inactive=0):
    from attn_gym.sparse import lightning_indexer

    tokens = boundaries[-1] + inactive if boundaries else 128
    heads = 32
    q = torch.ones(1, tokens, heads, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, tokens, 128, dtype=q.dtype)
    weights = torch.ones(1, tokens, heads, dtype=q.dtype)
    k[0, :, 0] = torch.arange(tokens)
    if random:
        q.normal_()
        k.normal_()
        weights.normal_()
    offsets = torch.tensor(boundaries, dtype=torch.int32) if boundaries else None

    def run(device, impl):
        cu = offsets.to(device) if offsets is not None else None
        return lightning_indexer(
            q.to(device),
            k.to(device),
            weights.to(device),
            topk,
            causal=True,
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            impl=impl,
        )

    expected = run("cpu", "reference")
    result = run("npu", "fused")
    assert result.device.type == "npu" and result.is_contiguous()
    assert result.dtype == torch.int32 and result.shape == (1, tokens, topk)
    # Selection order is unspecified. Compare all IDs including -1 padding.
    torch.testing.assert_close(result.cpu().sort(-1).values, expected.sort(-1).values)
    print(f"offsets={boundaries} topk={topk} random={random} rows={tokens} passed")


if __name__ == "__main__":
    import torch_npu  # noqa: F401
    from attn_gym.backends import get_device_backend

    torch.npu.set_device(0)
    torch.manual_seed(2026)
    handler = get_device_backend("lightning_indexer", "npu")
    assert handler and handler.__module__.startswith("attn_gym_ascend.")
    check(None, 2048)
    check([0, 37, 37, 128], 2048)
    check([0, 37, 37, 128], 0)
    check([0, 37, 37, 128], 16)
    check([0, 0, 37, 37, 119], 16, inactive=9)
    check([0, 0, 0], 16, inactive=128)
    check([0, 37, 37, 128], 16, random=True)
    check([0, 124, 257], 64, random=True)
