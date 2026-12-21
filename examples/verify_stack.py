# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the public Attention Gym handlers on one Ascend 950 device."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNKS = {"chunk_gdn", "chunk_kda"}
TRAINING = CHUNKS | {
    "causal_conv1d",
    "gate_transform",
    "l2norm",
    "lightning_indexer",
    "gather_attn",
}
# These keys identify the API exercised by each family of stateful test cases.
STATEFUL = {
    "decode": {
        "conv": "causal_conv1d_decode",
        "gdn": "recurrent_gdn_decode",
        "kda": "recurrent_kda_decode",
    },
    "prefill": {"conv": "paged_causal_conv1d", "gdn": "paged_chunk_gdn", "kda": "paged_chunk_kda"},
    "read": {
        "index": "paged_lightning_indexer",
        "mla": "paged_mla_decode",
        "qsa": "paged_sparse_decode",
        "sparse": "paged_sparse_decode",
    },
}


def public_counts(reports, stock):
    expected = set(CHUNKS if stock else TRAINING)
    counts = Counter()
    for suite in ["matrix", *([] if stock else STATEFUL)]:
        if suite != "matrix":
            expected.update(STATEFUL[suite].values())
        for row in reports[suite]["cases"]:
            if row["passed"] is not True:
                raise ValueError(f"Failed case in {suite}: {row['name']}")
            if suite == "matrix":
                op = row["op"]
            else:
                op = STATEFUL[suite][row["name"].split("_")[0]]
                if suite == "decode" and len(row["steps"]) != 4:
                    raise ValueError(f"Incomplete state updates for {row['name']}")
            counts[op] += 1
    if counts.keys() != expected:
        raise ValueError(
            f"Missing or unexpected device checks: {sorted(counts.keys() ^ expected)}"
        )
    return dict(sorted(counts.items()))


def verify(output, stock):
    output.mkdir(parents=True, exist_ok=False)
    reports = {}

    def run(*args):
        print("+", *args, flush=True)
        subprocess.run([sys.executable, "-u", *args], cwd=output, check=True)

    def check(name, script, *args):
        path = output / f"{name}.json"
        run(HERE / script, *args, "--output", path)
        report = json.loads(path.read_text())
        if not report["cases"] or any(row.get("passed") is not True for row in report["cases"]):
            raise ValueError(f"Incomplete or failed results in {path}")
        reports[name] = report
        print(f"Passed {name}: {len(report['cases'])} cases", flush=True)

    run("-m", "attn_gym_ascend", "--expect", "2" if stock else "16", "--check-runtime")
    run(HERE / "check_chunks.py")
    if not stock:
        # Trigger the Triton-Ascend JIT early and check four consecutive state updates.
        check("decode", "check_decode.py")
        check("prefill", "check_prefill.py")
        check("read", "check_read_cache.py")
    check(
        "matrix",
        "check_operators.py",
        "--extended",
        "--update-offsets",
        "--inference",
        "--seeds",
        "42",
        "2026",
        "1234",
        *(["--ops", *sorted(CHUNKS)] if stock else []),
    )
    counts = public_counts(reports, stock)
    if not stock:
        check("gather", "check_gather.py")
        check("index", "check_block_indexer.py")
        check("long", "check_operators.py", "--long-context", "--seeds", "2026")
        run(HERE / "check_kda_domain.py", "--output", output / "kda-domain.json")
    summary = {
        "public_cases_by_operator": counts,
        "suite_sizes": {key: len(report["cases"]) for key, report in reports.items()},
        "runtime": reports["matrix"]["runtime"],
        "plugin_sha256": reports["matrix"]["plugin_sha256"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, count in counts.items():
        print(f"  {name}: {count} passed")
    print(f"Verified {len(counts)} public NPU handlers. Results in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new results directory")
    parser.add_argument("--stock", action="store_true", help="verify both unpatched chunk APIs")
    options = parser.parse_args()
    if options.output.exists():
        parser.error("--output must point to a new directory")
    verify(options.output.resolve(), options.stock)
