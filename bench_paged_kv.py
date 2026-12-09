#!/usr/bin/env python3
"""Small, guarded Vulkan/JSONL smoke for the opt-in dense paged Q8_0 KV cache."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

from bench_decode import ORDINARY_CASES, make_prompt
from bench_mtp import REFERENCE_SHA, preflight, require_exact, sha256
from chat_runner import FAST_CHAT_KERNELS
from encoding_qwen4 import Qwen4ChatEncoder
from web_chat import LocalTokenizer, STOP_IDS


ROOT = Path(__file__).resolve().parent
VULKAN_TEST = "gpu_runner::paged_kv::tests::paged_q8_causal_attention_and_ram_seals_on_vulkan"
PAGE = 64
LAYER_PAGE_BYTES = PAGE * 1088
WINDOW = 1024


def replies(path, requests):
    with path.open(encoding="utf-8") as log:
        for tag, req in requests:
            streamed = []
            for line in log:
                reply = json.loads(line)
                if reply.get("event") != "tokens":
                    break
                chunk = reply["tokens"]
                assert req["stream"] and chunk and (streamed or len(chunk) == 1), tag
                streamed.extend(chunk)
            else:
                raise RuntimeError(f"{tag}: missing final reply; see {path}")
            if req["stream"] and "error" not in reply:
                require_exact(reply["generated_tokens"], streamed, f"{tag} stream vs final")
            yield reply
        assert not log.read().strip(), f"Extra output after last reply: {path}"


def check_pages(reply, target, mtp):
    assert reply["kv_location"] == "gpu+host"
    assert reply["paged_kv"] == {
        "max_seq": WINDOW, "page_tokens": PAGE,
        "gpu_bytes": (WINDOW // PAGE) * 11 * LAYER_PAGE_BYTES,
        "ram_bytes": (10 * target + mtp) * LAYER_PAGE_BYTES,
        "target_ram_pages": target, "mtp_ram_pages": mtp,
    }, reply["paged_kv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-exe", required=True, type=Path, help="From cargo test --release --no-run")
    parser.add_argument("--engine", required=True, type=Path, help="Isolated experimental release")
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "out_qwen4_e8")
    parser.add_argument("--logs", required=True, type=Path, help="New log directory; never overwritten")
    args = parser.parse_args()

    digest = sha256(args.engine)
    assert digest == args.engine_sha256.lower(), "Experimental engine hash mismatch"
    assert sha256(args.reference) == REFERENCE_SHA, "Frozen greedy reference hash mismatch"
    cases = json.loads(args.reference.read_bytes())["cases"]
    for name in ("qwen4_e8.bin", "qwen4_e8.index.json", "mtp_e8.bin", "mtp_e8.index.json", "engram_table.bin"):
        if not (args.model_dir / name).is_file():
            raise FileNotFoundError(args.model_dir / name)
    encoder = Qwen4ChatEncoder(LocalTokenizer(ROOT / "tokenizer.json"))
    question = ORDINARY_CASES["python_merge"]
    short = cases["python_merge"]
    require_exact(cases["python_merge@416"]["prompt"], make_prompt(encoder, question, 416), "local tokenization vs frozen")
    long_prompt = make_prompt(encoder, question, 504)
    stop_prompt = make_prompt(encoder, "Reply with exactly the word OK and nothing else.", 0)
    env = {key: value for key, value in os.environ.items() if not key.startswith("QWEN4_")}
    env.update(FAST_CHAT_KERNELS, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RUST_BACKTRACE="1")
    args.logs.mkdir(parents=True)

    with (args.logs / "runs.txt").open("x", encoding="utf-8") as manifest:
        def record(line):
            print(line, file=manifest, flush=True)
            print(line, flush=True)

        def run(stem, cmd, requests=()):
            record(json.dumps(cmd))
            queries = [json.dumps(req) + "\n" for _, req in requests]
            stdout = args.logs / f"{stem}.stdout.log"
            if requests:
                (args.logs / f"{stem}.stdin.jsonl").write_text("".join(queries), encoding="utf-8")
            preflight(record)
            start = perf_counter()
            with stdout.open("x", encoding="utf-8") as out, (args.logs / f"{stem}.stderr.log").open("x", encoding="utf-8") as err:
                subprocess.run(cmd, cwd=ROOT, env=env, input="".join(queries), stdout=out, stderr=err,
                               encoding="utf-8", timeout=120, check=True)
            record(f"{stem} wall {perf_counter() - start:.2f} s (including startup)")
            return stdout

        def report(tag, req, reply):
            stats = reply["decode"]
            count = len(reply["generated_tokens"])
            prefill = reply["elapsed_ms"] - stats["ms"]
            speed = 1000 * (count - 1) / max(stats["ms"], 1e-6)
            kv = reply.get("paged_kv")
            record(f"{tag}: {len(req['tokens'])}+{count} IDs, pre-decode {prefill:.2f} ms, "
                   f"decode {stats['ms']:.2f} ms ({speed:.2f} tok/s excluding first ID); "
                   f"MTP {stats['mtp_accepted_by_depth']}/{stats['mtp_proposed_by_depth']}, "
                   f"partial rollbacks {stats['partial_rollbacks']}; {kv=}")

        def query(tokens, count, mode="adaptive"):
            return dict(tokens=tokens, max_new_tokens=count, speculation=mode, stream=True)

        record(f"engine SHA256={digest}; fixture SHA256={sha256(args.fixture_exe)}; reference SHA256={REFERENCE_SHA}")
        record("flags " + " ".join(f"{key}={env[key]}" for key in FAST_CHAT_KERNELS))
        fixture = run("vulkan", [str(args.fixture_exe.resolve()), VULKAN_TEST, "--ignored", "--exact", "--nocapture"])
        if "1 passed" not in fixture.read_text(encoding="utf-8"):
            raise RuntimeError("Vulkan fixture did not run")

        base = [str(args.engine.resolve()), "--model-dir", str(args.model_dir.resolve()), "--serve"]
        short_req = query(short["prompt"], 32)
        default = [("fp32", short_req), ("default over limit", query(long_prompt + [9] * 9, 1))]
        fp32, too_long = replies(run("fp32", base, default), default)
        require_exact(short["output"][:32], fp32["generated_tokens"], "default FP32 vs frozen")
        assert "paged_kv" not in fp32 and "kv_location" not in fp32
        assert too_long.get("error") == "Expected 1..=512 input tokens", too_long
        report("FP32 vs frozen (32/32 IDs, stream exact)", short_req, fp32)

        paged = [("Q8 off", query(long_prompt, 48, "off")), ("Q8 adaptive", query(long_prompt, 48)),
                 ("Q8 stop/reset", query(stop_prompt, 16))]
        results = list(replies(run("q8", base + ["--max-seq", str(WINDOW)], paged), paged))
        for (tag, req), reply in zip(paged, results):
            if "error" in reply:
                raise RuntimeError(f"{tag}: {reply['error']}")
            report(tag, req, reply)
        off, adaptive, stop = results
        ids = off["generated_tokens"]
        assert len(ids) == 48 and not STOP_IDS.intersection(ids), ids
        require_exact(ids, adaptive["generated_tokens"], "Q8 adaptive vs Q8 off past 512")
        assert not off["decode"]["mtp_proposed"]
        stats = adaptive["decode"]
        assert stats["mtp_proposed_by_depth"][1] and stats["partial_rollbacks"] and stats["draft_policy"]["mtp_disabled"] == 0, stats
        check_pages(off, 8, 0)
        check_pages(adaptive, 8, 8)
        stopped = stop["generated_tokens"]
        assert 0 < len(stopped) < 16 and stopped[-1] in STOP_IDS and not STOP_IDS.intersection(stopped[:-1]), stopped
        check_pages(stop, 0, 0)
        record(f"PASS: 48/48 Q8 IDs adaptive vs off, all four streams exact, stop={stopped[-1]}, per-request RAM reset")


if __name__ == "__main__":
    main()
