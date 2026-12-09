#!/usr/bin/env python3
"""Generate pinned CPU-oracle inputs and run one guarded, model-free Vulkan fixture."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

from bench_mtp import preflight, sha256
from test_qsa_reference import BUDGET, DIM, GROUP, HEADS, CompressorFixture, dot, project, score, selected_rows


TEST = "gpu_runner::qsa_index::tests::qsa_index_and_hot_slots_on_vulkan"


def oracle():
    # Sparse inputs but real 640x2048 GPU projection. Exercise separated Q8
    # blocks, both bytes of a packed word, and nonuniform signed scales/weights.
    columns = [0, 9, 223, 240, 996, 1012, 2016, 2047]
    quants = [[(r * 23 + c * 19 + r * c * 7) % 63 - 31 for c in columns] for r in range((HEADS + 1) * DIM)]
    scales = [[((r * 11 + (c // 32) * 3) % 13 + 1) / 256 for c in columns] for r in range(len(quants))]
    matrix = [[q * s for q, s in zip(row, scale, strict=True)] for row, scale in zip(quants, scales, strict=True)]
    q_norm = [(i % 13 - 6) / 64 for i in range(DIM)]
    k_norm = [(i % 7 - 3) / 32 for i in range(DIM)]
    cache = CompressorFixture(k_norm)
    cache.committed = cache.end = BUDGET - GROUP
    steps = []
    # Rejected closing rows leave stale compact bytes. In the next attempt
    # those bytes must be masked until the group closes, then overwritten.
    for batch, keep in [(4, 4), (2, 2), (4, 1), (4, 2), (4, 0), (4, 4)]:
        pos = cache.committed
        features = [[((i * 79 + j * 41 + len(steps) * 53 + i * j * 9) % 197 - 98) / 64
                     for j in range(len(columns))] for i in range(batch)]
        raw = [project(matrix, x, q_norm, pos + b) for b, x in enumerate(features)]
        query, keys = zip(*raw, strict=True)
        cache.stage(keys)
        rows = [selected_rows([score(q, cache.keys[g]) if g in cache.keys else 0.0 for g in range((pos + b + 1) // GROUP)],
                              pos + b + 1) for b, q in enumerate(query)]
        # Include the entire valid compact suffix, so accidental clobbering
        # of earlier committed keys is detected, not just the latest key.
        compact = [cache.keys[g] for g in range((BUDGET - GROUP) // GROUP, (pos + batch) // GROUP)]
        projected = [[dot(row, x) for row in matrix] for x in features]
        steps.append(dict(pos=pos, features=features, query=query, projected=projected, compact=compact, selected=rows))
        cache.commit(keep)
    return dict(columns=columns, quants=quants, scales=scales, q_norm=q_norm, k_norm=k_norm, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-exe", required=True, type=Path)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--logs", required=True, type=Path, help="New directory; never overwritten")
    args = parser.parse_args()
    if sha256(args.fixture_exe) != args.fixture_sha256.lower():
        raise ValueError("QSA fixture SHA256 mismatch")
    args.logs.mkdir(parents=True)
    reference = args.logs / "oracle.json"
    with reference.open("x", encoding="utf-8") as f:
        json.dump(oracle(), f, separators=(",", ":"), allow_nan=False)

    env = {key: value for key, value in os.environ.items() if not key.startswith("QWEN4_")}
    env.update(QWEN4_QSA_ORACLE=str(reference.resolve()), RUST_BACKTRACE="1")
    cmd = [str(args.fixture_exe.resolve()), TEST, "--ignored", "--exact", "--nocapture"]
    with (args.logs / "runs.txt").open("x", encoding="utf-8") as manifest:
        def record(line):
            print(line, file=manifest, flush=True)
            print(line, flush=True)

        record(f"fixture SHA256={args.fixture_sha256.lower()}; pinned CPU oracle SHA256={sha256(reference)}")
        record(json.dumps(cmd))
        preflight(record)
        start = perf_counter()
        stdout = args.logs / "vulkan.stdout.log"
        stderr = args.logs / "vulkan.stderr.log"
        with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
            result = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=90)
        record(stderr.read_text(encoding="utf-8", errors="replace").rstrip())
        result.check_returncode()
        if "1 passed" not in stdout.read_text(encoding="utf-8"):
            raise RuntimeError(f"Vulkan fixture did not run; see {stdout}")
        record(f"PASS: QSA Vulkan fixture wall {perf_counter() - start:.2f} s (no model requests)")


if __name__ == "__main__":
    main()
