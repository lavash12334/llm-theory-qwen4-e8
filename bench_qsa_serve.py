#!/usr/bin/env python3
"""Run one guarded local GPU smoke: QSA off/adaptive parity or the converted model."""

import argparse
import json
import os
import re
import subprocess
from hashlib import sha256 as hash_bytes
from pathlib import Path
from time import perf_counter

from bench_decode import ORDINARY_CASES, make_prompt
from bench_mtp import REFERENCE_SHA, preflight, require_exact, sha256
from bench_paged_kv import replies
from chat_runner import FAST_CHAT_KERNELS
from encoding_qwen4 import Qwen4ChatEncoder
from web_chat import ROOT, LocalTokenizer, STOP_IDS

WINDOW = 32768
PROMPT = 3076  # Past both the index budget and 3k; exactly 769 B=4 chunks.
PAGE = 64
ROW_BYTES = 1088
HOT_ROWS = 2051
SHARP_PROMPT = (
    "Write a blunt, two-sentence rebuttal to this executive's claim: "
    "'Our AI sounds confident, so we can skip independent testing.' "
    "Name a concrete failure the team could miss. No preamble."
)


def report(tag, req, reply, tok, record):
    if "error" in reply:
        raise RuntimeError(f"{tag}: {reply['error']}")
    ids, stats = reply["generated_tokens"], reply["decode"]
    assert 0 < len(ids) <= req["max_new_tokens"]
    assert not STOP_IDS.intersection(ids[:-1])
    assert len(ids) == req["max_new_tokens"] or ids[-1] in STOP_IDS
    ms = stats["ms"]
    speed = 1000 * (len(ids) - 1) / max(ms, 1e-6)
    record(f"{tag}: {len(req['tokens'])}+{len(ids)} IDs; prefill/setup {reply['elapsed_ms'] - ms:.3f} ms; "
           f"decode {ms:.3f} ms ({speed:.3f} real tok/s); MTP {stats['mtp_accepted_by_depth']}/"
           f"{stats['mtp_proposed_by_depth']}; {stats['partial_rollbacks']} partial rollbacks; "
           f"stop={ids[-1] if ids[-1] in STOP_IDS else None}")
    record("output: " + json.dumps(tok.decode(ids), ensure_ascii=True))


def check_qsa(req, reply):
    assert reply["max_seq"] == WINDOW and reply["kv_location"] == "gpu+host"
    assert "paged_kv" not in reply
    kv = reply["qsa"]
    assert (kv["page_tokens"], kv["max_seq"], kv["hot_rows"], kv["hot_bytes"]) == (
        PAGE, WINDOW, HOT_ROWS, HOT_ROWS * ROW_BYTES,
    )
    assert kv["compact_key_bytes"] == 11 * (WINDOW // 4) * 136
    assert 0 < kv["ram_bytes"] <= kv["ram_budget_bytes"] == 4096 * 1024 * 1024
    assert kv["target_full_pages"] >= len(req["tokens"]) // PAGE
    assert (kv["mtp_full_pages"] > 0) == (req["speculation"] == "adaptive")
    assert kv["scored_batches"] and kv["readback_indices_bytes"] and kv["gpu_local_rows"]
    assert kv["readback_kv_bytes"] >= len(req["tokens"]) * 10 * ROW_BYTES
    assert kv["selected_rows"] == kv["hit_rows"] + kv["upload_rows"] + kv["gpu_local_rows"]
    assert 0 < kv["upload_kv_bytes"] == kv["upload_rows"] * ROW_BYTES < kv["upload_total_bytes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qsa", "abliterated"))
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True, help="New directory; never overwritten")
    args = parser.parse_args()
    digest = sha256(args.engine)
    if digest != args.engine_sha256.lower() or sha256(args.reference) != REFERENCE_SHA:
        raise RuntimeError("Frozen engine or reference SHA256 mismatch")
    model = ROOT / ("out_qwen4_e8" if args.phase == "qsa" else "out_qwen4_e8_uncensored")
    sizes = {name: (model / name).stat().st_size for name in (
        "qwen4_e8.bin", "qwen4_e8.index.json", "mtp_e8.bin", "mtp_e8.index.json", "engram_table.bin",
    )}
    tok = LocalTokenizer(ROOT / "tokenizer.json")
    encoder = Qwen4ChatEncoder(tok)
    question = ORDINARY_CASES["python_merge"]
    frozen = json.loads(args.reference.read_bytes())["cases"]["python_merge@416"]["prompt"]
    require_exact(frozen, make_prompt(encoder, question, 416), "local tokenization vs frozen")
    if args.phase == "qsa":
        prompt = make_prompt(encoder, question, PROMPT)
        assert len(prompt) == PROMPT
        modes, limit = ("off", "adaptive"), 48
        flags = ["--qsa", "--max-seq", str(WINDOW), "--ram-budget-mb", "4096"]
    else:
        prompt = make_prompt(encoder, SHARP_PROMPT, 0)
        modes, limit, flags = ("adaptive",), 112, []
    env = {key: value for key, value in os.environ.items() if not key.startswith("QWEN4_")}
    env.update(FAST_CHAT_KERNELS, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RUST_BACKTRACE="1")
    cmd = [str(args.engine.resolve()), "--model-dir", str(model), "--serve", *flags]
    requests = [(mode, dict(tokens=prompt, max_new_tokens=limit, speculation=mode, stream=True)) for mode in modes]
    payload = "".join(json.dumps(req) + "\n" for _, req in requests)
    args.logs.mkdir(parents=True)
    (args.logs / "stdin.jsonl").write_bytes(payload.encode("ascii"))
    stdout, stderr = args.logs / "stdout.log", args.logs / "stderr.log"
    with (args.logs / "runs.txt").open("x", encoding="utf-8") as manifest:
        def record(line):
            print(line, file=manifest, flush=True)
            print(line, flush=True)

        record(json.dumps(cmd))
        record(f"engine SHA256={digest}; frozen SHA256={REFERENCE_SHA}; qwen4 index SHA256={sha256(model / 'qwen4_e8.index.json')}")
        record(f"weight sizes: {sizes}")
        record(f"stdin payload SHA256={hash_bytes(payload.encode('ascii')).hexdigest()}")
        record("flags " + " ".join(f"{key}={env[key]}" for key in FAST_CHAT_KERNELS))
        if args.phase == "abliterated":
            record("prompt: " + SHARP_PROMPT)
        converting = subprocess.check_output([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process -Filter \"Name Like 'python%'\" "
            "| Where-Object CommandLine -Match 'apply_lora_to_qwen4_e8\\.py' | ForEach-Object ProcessId",
        ], text=True, timeout=30).strip()
        if converting:
            raise RuntimeError(f"Model conversion still running ({converting}); no launch")
        preflight(record)
        start = perf_counter()
        with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
            subprocess.run(cmd, cwd=ROOT, env=env, input=payload, stdout=out, stderr=err,
                           encoding="utf-8", timeout=540 if flags else 120, check=True)
        record(f"wall {perf_counter() - start:.2f} s including startup, engine exited")
        results = list(replies(stdout, requests))
        for (tag, req), reply in zip(requests, results, strict=True):
            report(tag, req, reply, tok, record)
            if args.phase == "qsa":
                record(f"{tag} QSA: {reply['qsa']}")
                check_qsa(req, reply)
        if args.phase == "qsa":
            off, adaptive = results
            require_exact(off["generated_tokens"], adaptive["generated_tokens"], "same sparse backend off vs adaptive")
            assert off["decode"]["mtp_proposed"] == 0 and adaptive["decode"]["mtp_proposed"] > 0
            record(f"PASS: {len(off['generated_tokens'])} exact IDs and both streams exact")
        else:
            loaded = stderr.read_text(encoding="utf-8", errors="replace")
            assert "out of memory" not in loaded.lower() and "not enough memory" not in loaded.lower()
            slabs = set(re.findall(r"after target slab (\d+)", loaded))
            assert slabs == {str(i) for i in range(1, 11)}, slabs
            record(f"load: {len(slabs)}/10 target slabs uploaded; inspect stderr for exact VRAM log")
            record("PASS: process loaded and returned a valid stream; assess answer coherence from output above")


if __name__ == "__main__":
    main()
