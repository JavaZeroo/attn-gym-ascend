# SPDX-License-Identifier: BSD-3-Clause
"""Exercise training gather and block selection through eager and dynamic AOT on A5."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from attn_gym.sparse import gather_attn, lightning_indexer
from benchmark_operators import plugin_digest, runtime

from attn_gym_ascend.indexer import _select
from attn_gym_ascend.ops.gather import _backward, _forward


def schema(op, args):
    checks = torch.library.opcheck(op, args, raise_exception=False)
    for name, value in checks.items():
        if value == "SUCCESS":
            continue
        # 2.15's registration checker does not handle differentiable NPU
        # inputs. Keep that limitation visible and compare gradients below.
        if (
            name == "test_autograd_registration"
            and op is _forward
            and "NYI devices other than CPU/CUDA/XPU" in str(value)
            and "'npu'" in str(value)
        ):
            checks[name] = f"unsupported: {value}"
            continue
        raise AssertionError(f"{op} {name}: {value}")
    return checks


def compile_check(fn, args, inputs=()):
    run = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    y = fn(*args)
    actual = run(*args)
    torch.testing.assert_close(actual, y)
    if inputs:
        dy = torch.randn_like(y)
        eager = torch.autograd.grad(y, inputs, dy)
        compiled = torch.autograd.grad(actual, inputs, dy)
        torch.testing.assert_close(compiled, eager)
    return {"output": True, "gradient_count": len(inputs)}


def blocks(q, k, w, cu, cu_k):
    return lightning_indexer(
        q[None],
        k[None],
        w[None],
        4,
        causal=True,
        compress_ratio=4,
        cu_seqlens=cu,
        cu_seqlens_k=cu_k,
        impl="fused",
    )


def gather(q, k, v, ids):
    return gather_attn(q, None, k, ids, sparse_v=v, sliding_window_size=0, impl="fused")


def check(transposed):
    def layout(x):
        return x.transpose(0, 1).contiguous().transpose(0, 1) if transposed else x

    def sample(*dims, grad=False):
        return layout(torch.randn(dims).bfloat16().to("npu")).requires_grad_(grad)

    cu = torch.tensor([0, 13, 32], dtype=torch.int32, device="npu")
    ck = torch.tensor([0, 3, 7], dtype=torch.int32, device="npu")
    args = (sample(32, 4, 128), sample(7, 128), sample(32, 4), cu, ck, 4, 4)
    row = {
        "block_schema": schema(_select, args),
        "block_op": compile_check(lambda *xs: _select(*xs), args),
        "block_api": compile_check(blocks, args[:5]),
    }

    q = sample(4, 4, 64, grad=True)
    k, v = [sample(8, 2, 64, grad=True) for _ in range(2)]
    # Distinct pairs avoid relying on a particular order of atomic adds.
    ids = layout(torch.arange(8, dtype=torch.int32, device="npu").view(4, 2))
    first = torch.zeros(4, dtype=torch.int64, device="npu")
    args = (q, None, k, v, ids, first, first + 8, torch.arange(1, 5, device="npu"), None, 0.125)
    row["gather_forward"] = schema(_forward, args)
    detached = tuple(x.detach() if torch.is_tensor(x) else x for x in args)
    lse = _forward(*detached)[1]
    row["gather_backward"] = schema(_backward, (*detached, layout(lse), sample(4, 4, 64)))
    row["gather_op"] = compile_check(lambda *xs: _forward(*xs)[0], args, (q, k, v))
    public = tuple(x.transpose(0, 1)[None] for x in (q, k, v))
    row["gather_api"] = compile_check(gather, (*public, ids[None]), (q, k, v))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    torch.manual_seed(42)
    report = {
        "plugin": version("attn-gym-ascend"),
        "attn_gym": version("attn-gym"),
        "runtime": runtime(),
        "plugin_sha256": plugin_digest(),
        "layouts": {},
    }
    for name in ("contiguous", "transposed"):
        result = check(name == "transposed")
        report["layouts"][name] = result
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, result["gather_forward"], flush=True)


if __name__ == "__main__":
    main()
