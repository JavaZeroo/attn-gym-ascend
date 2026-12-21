"""Check small eager TorchTitan decoders on different packed C4 samples each step."""

import argparse
import json
import math
import random
import statistics
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_operators import input_digest, runtime
from check_decoder import build_model


def packed_batches(documents, count, length, rng):
    """Use disjoint documents. The final target of each span is from that same document."""
    batches = []
    for i in range(count):
        cut = rng.randint(1, length - 1)
        ids, labels = [], []
        for n in (cut, length - cut):
            tokens = next((doc for doc in documents if len(doc) > n), None)
            if tokens is None:
                raise ValueError(f"not enough distinct C4 documents for batch {i + 1}")
            start = rng.randrange(len(tokens) - n)
            ids.extend(tokens[start : start + n])
            labels.extend(tokens[start + 1 : start + 1 + n])
        batches.append((ids, labels, cut))
    ids, labels, cuts = zip(*batches, strict=True)
    return {"ids": torch.tensor(ids), "labels": torch.tensor(labels), "cut": torch.tensor(cuts)}


def load_data(assets, count, length, seed):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(assets / "tokenizer/tokenizer.json"))
    rows = (assets / "c4_test/data.json").read_text().splitlines()
    rng = random.Random(seed)
    rng.shuffle(rows)
    documents = (
        tokenizer.encode(json.loads(row)["text"], add_special_tokens=False).ids for row in rows
    )
    return packed_batches(documents, count, length, rng), tokenizer.get_vocab_size()


def train(args):
    import torch_npu  # noqa: F401
    from torchtitan.models.common.attention.attention import (
        FlexInnerAttention,
        VarlenAttentionMetadata,
        VarlenInnerAttention,
    )
    from torchtitan.models.common.attention.gdn import InnerGDN
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata

    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    data, vocab = load_data(args.assets, args.steps + args.holdout, args.seq_len, args.seed)
    qwen = args.model == "qwen"
    model = build_model(
        "qwen" if qwen else "kimi",
        "flex" if qwen else None,
        args.model == "split",
        args.seq_len,
        vocab_size=vocab,
    )
    report = {
        "plugin": version("attn-gym-ascend"),
        "runtime": runtime(),
        "config": {k: getattr(args, k) for k in ("model", "seed", "steps", "holdout", "seq_len")},
        "weights": input_digest(model.state_dict()),
        "batch": input_digest(data),
        "vocab": vocab,
        "cuts": data["cut"].tolist(),
        "steps": [],
    }
    model.to("npu")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    flex = FlexInnerAttention.Config() if qwen else None

    def forward(i):
        cut = report["cuts"][i]
        cu = torch.tensor([0, cut, cut, args.seq_len], device="npu", dtype=torch.int32)
        positions = torch.cat((torch.arange(cut), torch.arange(args.seq_len - cut))).to("npu")
        longest = max(cut, args.seq_len - cut)
        varlen = VarlenAttentionMetadata(cu_seq_q=cu, cu_seq_k=cu, max_q=longest, max_k=longest)
        metadata = {
            VarlenInnerAttention: varlen,
            InnerGDN if qwen else InnerKDA: LinearAttentionMetadata(
                varlen=varlen, num_conv_history_tokens=3
            ),
        }
        if flex is not None:
            metadata[FlexInnerAttention] = flex.build_attention_metadata(positions)
        out = model(data["ids"][i].to("npu"), positions=positions, attention_metadata=metadata)
        return torch.nn.functional.cross_entropy(out.float(), data["labels"][i].to("npu"))

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = [forward(args.steps + i).item() for i in range(args.holdout)]
        model.train()
        return losses

    report["before"] = evaluate()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss = forward(step)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        if any(g is None for g in grads):
            raise AssertionError("missing gradient")
        norm = torch.stack([g.float().norm() for g in grads]).norm().item()
        value = loss.item()
        if not math.isfinite(norm) or not math.isfinite(value):
            raise AssertionError(f"non-finite metric at step {step + 1}")
        opt.step()
        report["steps"].append({"step": step + 1, "loss": value, "grad_norm": norm})
        del loss, grads
    report["after"] = evaluate()
    print(
        args.model,
        args.seed,
        "holdout",
        statistics.mean(report["before"]),
        "->",
        statistics.mean(report["after"]),
        flush=True,
    )
    return report


def compare(a, b, *, exact=False):
    for key in ("runtime", "config", "weights", "batch", "cuts", "vocab"):
        if a[key] != b[key]:
            raise ValueError(f"mismatched {key}")
    n, h = (a["config"][key] for key in ("steps", "holdout"))
    for run in (a, b):
        if (
            len(run["cuts"]) != n + h
            or min(h, n) < 1
            or [s["step"] for s in run["steps"]] != list(range(1, n + 1))
            or any(len(run[k]) != h for k in ("before", "after"))
        ):
            raise ValueError("invalid training or holdout window")

    def series(run, name):
        if name in ("before", "after"):
            return run[name]
        return [s[name] for s in run["steps"]]

    result = {"exact": exact}
    for key in ("before", "after", "loss", "grad_norm"):
        x, y = series(a, key), series(b, key)
        if not all(math.isfinite(v) for v in x + y):
            raise ValueError(f"non-finite {key}")
        diffs = [q - p for p, q in zip(x, y, strict=True)]
        rel = math.hypot(*diffs) / max(math.hypot(*x), 1e-12)
        left, right = (statistics.mean(z[-10:] if key == "loss" else z) for z in (x, y))
        first = next(
            (
                i
                for i, (p, q) in enumerate(zip(x, y, strict=True), 1)
                if float(p).hex() != float(q).hex()
            ),
            None,
        )
        ok = rel <= 0.0625 if key == "grad_norm" else abs(right - left) <= 0.002 + 0.02 * abs(left)
        result[key] = {
            "baseline_mean": left,
            "candidate_mean": right,
            "relative_l2": rel,
            "first_difference": first,
            "max_abs": max(map(abs, diffs)),
            "mean_signed": statistics.mean(diffs),
            "passed": first is None if exact else ok,
        }
    result["improved"] = all(
        statistics.mean(r["after"]) < statistics.mean(r["before"]) for r in (a, b)
    )
    result["passed"] = result["improved"] and all(
        result[k]["passed"] for k in ("before", "after", "loss", "grad_norm")
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    run = cmds.add_parser("run")
    run.add_argument("--assets", type=Path, required=True, help="TorchTitan tests/assets")
    run.add_argument("--model", choices=["qwen", "kimi", "split"], required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--seq-len", type=int, default=512)
    run.add_argument("--steps", type=int, default=100)
    run.add_argument("--holdout", type=int, default=8)
    check = cmds.add_parser("compare")
    check.add_argument("--baseline", type=Path, required=True)
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--exact", action="store_true")
    for sub in (run, check):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.seq_len < 2 or min(args.steps, args.holdout) < 1:
            parser.error("expected positive steps and holdout, seq-len >= 2")
        result = train(args)
    else:
        result = compare(
            json.loads(args.baseline.read_text()),
            json.loads(args.candidate.read_text()),
            exact=args.exact,
        )
        print(json.dumps(result, indent=2))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
