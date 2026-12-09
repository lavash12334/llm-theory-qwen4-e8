#!/usr/bin/env python3
"""Run one guarded, three-request decode tuning comparison on a frozen short case."""

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from bench_mtp import REFERENCE_SHA, preflight, require_exact, sha256
from bench_paged_kv import replies
from chat_runner import FAST_CHAT_KERNELS


ROOT = Path(__file__).resolve().parent
CASES = ("ru_story", "python_merge")
WINDOW, LIMIT = 512, 64
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
EXPECTED_BANDS = [(0, 16384), (145 * 1024, 7 * 1024), (154 * 1024, 2 * 1024), (166 * 1024, 6 * 1024), (178 * 1024, 1024)]


def cyrillic_bands(path):
    tok = Tokenizer.from_file(str(path))
    count = tok.get_vocab_size(with_added_tokens=False)
    script = re.compile(r"[\u0400-\u052f]")
    base, width = 16384, 1024
    cyrillic = [i for i in range(count) if script.search(tok.decode([i], skip_special_tokens=False))]
    counts = Counter(i // width for i in cyrillic if base <= i and (i // width + 1) * width <= count)
    chosen = sorted(sorted(counts, key=lambda band: (-counts[band], band))[:16])
    ranges = [(0, base)]
    for band in chosen:
        start, size = ranges[-1]
        if start + size == band * width:
            ranges[-1] = (start, size + width)
        else:
            ranges.append((band * width, width))
    return ranges, cyrillic


def coverage(ids, bands):
    return sum(any(start <= i < start + width for start, width in bands) for i in ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True, help="New directory; never overwritten")
    args = parser.parse_args()
    tok_path = ROOT / "tokenizer.json"
    if (sha256(args.engine), sha256(args.reference), sha256(tok_path)) != (
        args.engine_sha256.lower(), REFERENCE_SHA, TOKENIZER_SHA,
    ):
        raise RuntimeError("Engine, frozen reference or tokenizer SHA256 mismatch")
    bands, cyrillic = cyrillic_bands(tok_path)
    assert bands == EXPECTED_BANDS
    base = [(0, 32768)]
    case = json.loads(args.reference.read_bytes())["cases"][args.case]
    expected = case["output"][:LIMIT]
    prompt = case["prompt"]
    assert len(expected) == LIMIT and len(prompt) + LIMIT <= WINDOW
    common = dict(action="decode", tokens=prompt, max_new_tokens=LIMIT, speculation="adaptive", stream=True)
    requests = [
        ("control", dict(common, recursive_head="shortlist", fuse_linear_restore=False)),
        ("restore", dict(common, recursive_head="shortlist", fuse_linear_restore=True)),
        ("cyrillic", dict(common, recursive_head="cyrillic", fuse_linear_restore=False)),
    ]
    env = {key: value for key, value in os.environ.items() if not key.startswith("QWEN4_")}
    env.update(FAST_CHAT_KERNELS, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RUST_BACKTRACE="1")
    model = ROOT / "out_qwen4_e8"
    cmd = [str(args.engine.resolve()), "--model-dir", str(model), "--bench-mtp"]
    payload = "".join(json.dumps(req) + "\n" for _, req in requests)
    args.logs.mkdir(parents=True)
    stdin, stdout, stderr = [args.logs / name for name in ("stdin.jsonl", "stdout.log", "stderr.log")]
    stdin.write_bytes(payload.encode("ascii"))
    with (args.logs / "runs.txt").open("x", encoding="utf-8") as log:
        def record(line):
            print(line, file=log, flush=True)
            print(line, flush=True)

        record(json.dumps(cmd))
        record(f"engine SHA256={args.engine_sha256.lower()}; frozen SHA256={REFERENCE_SHA}; tokenizer SHA256={TOKENIZER_SHA}")
        record(f"qwen4 index SHA256={sha256(model / 'qwen4_e8.index.json')}; stdin SHA256={sha256(stdin)}")
        record("flags " + " ".join(f"{key}={env[key]}" for key in FAST_CHAT_KERNELS))
        record(f"{args.case} {len(prompt)}+{LIMIT} IDs, window {WINDOW}; alternate bands {bands}")
        record(f"Cyrillic vocab covered {coverage(cyrillic, base)} -> {coverage(cyrillic, bands)} of {len(cyrillic)}; "
               f"frozen output excluding first ID covered {coverage(expected[1:], base)} -> {coverage(expected[1:], bands)} of {LIMIT - 1}")
        preflight(record)
        start = perf_counter()
        with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
            subprocess.run(cmd, cwd=ROOT, env=env, input=payload, stdout=out, stderr=err,
                           encoding="utf-8", timeout=120, check=True)
        record(f"wall {perf_counter() - start:.2f} s including startup, engine exited")
        reference_stats = None
        comparable = ("verify_batches", "mtp_accepted_by_depth", "mtp_proposed_by_depth", "partial_rollbacks", "draft_policy")
        for (tag, req), reply in zip(requests, replies(stdout, requests), strict=True):
            if "error" in reply:
                raise RuntimeError(f"{tag}: {reply['error']}")
            require_exact(expected, reply["generated_tokens"], f"{args.case}/{tag} vs frozen")
            assert reply["recursive_head"] == req["recursive_head"] and reply["fuse_linear_restore"] == req["fuse_linear_restore"]
            stats = reply["decode"]
            assert stats["mtp_depth"] == 2 and stats["mtp_proposed_by_depth"][1] > 0 and not stats["verify_batches"][3]
            ms = stats["ms"]
            record(f"{tag}: prefill/setup {reply['elapsed_ms'] - ms:.3f} ms; decode {ms:.3f} ms "
                   f"({1000 * (LIMIT - 1) / ms:.3f} real tok/s); MTP {stats['mtp_accepted_by_depth']}/"
                   f"{stats['mtp_proposed_by_depth']}; {stats['partial_rollbacks']} partial rollbacks; "
                   f"Cyrillic d2={stats.get('cyrillic_d2', 0)}; verifier batches={stats['verify_batches']}")
            if tag == "control":
                reference_stats = stats
            elif tag == "restore":
                assert stats["partial_rollbacks"] > 0, "Partial restore not exercised"
                assert all(stats[k] == reference_stats[k] for k in comparable), "Rollback fusion changed the schedule"
            else:
                d2 = stats["cyrillic_d2"]
                assert 0 <= d2 <= stats["mtp_proposed_by_depth"][1]
                if not d2:
                    assert all(stats[k] == reference_stats[k] for k in comparable), "Shortlist fallback changed the schedule"
        record(f"PASS: {3 * LIMIT}/{3 * LIMIT} IDs exact vs frozen and all 3 streams exact")


if __name__ == "__main__":
    main()
