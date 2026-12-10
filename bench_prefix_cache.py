#!/usr/bin/env python3
"""Guarded local RX 6800 smoke: compare persistent GPU JSONL against cold prefill."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import threading
from dataclasses import dataclass, field
from hashlib import sha256 as hash_bytes
from pathlib import Path

from bench_decode import ORDINARY_CASES, make_prompt
from bench_mtp import preflight, require_exact, sha256
from encoding_qwen4 import Qwen4ChatEncoder
from web_chat import LocalTokenizer


@dataclass
class Turn:
    name: str
    request: dict | str
    reused: int = 0
    error: str | None = None
    qsa: dict = field(default_factory=dict)


def cases(encoder):
    def prompt(length):
        return make_prompt(encoder, ORDINARY_CASES["python_merge"], length)

    tool_ids = encoder.tok.tokenize_segment(
        "\nTool result: the test suite passes. The report includes intervals, expected results, and logs."
    )

    def extend(ids, length):
        count = length - len(ids)
        return ids + (tool_ids * ((count + len(tool_ids) - 1) // len(tool_ids)))[:count]

    def query(tokens, *, n=8, mode="mtp", **options):
        return dict(tokens=tokens, stream=True, dump_hidden=True, max_new_tokens=n, speculation=mode, **options)

    qsa = ["--qsa", "--max-seq", "32768"]
    resident = dict(hot_rows=4096, hot_pools=11, kv_backing="ram", ram_format="q8_0")
    p = prompt(3076)
    edge = p[:17]
    edit = edge[:16] + [tool_ids[0] if tool_ids[0] != edge[16] else tool_ids[1]]
    assert edit[16] != edge[16]
    crossing = prompt(4093)
    q4 = prompt(246)
    # Three MiB fits four Q8 pages with MTP, or eight Q4 pages without MTP.
    q8_ram = dict(kv_backing="ram", ram_format="q8_0")
    q4_ram = dict(kv_backing="ram", ram_format="q4_0")
    d512, d2048 = prompt(77), prompt(1984)
    sampling = dict(temperature=0.9, top_p=0.95, repeat_penalty=1.2, seed=1942)
    return {
        "qsa-resident": (qsa, {}, [
            Turn("initial", query(p, n=16, mode="adaptive"), qsa=resident),
            Turn("tool-turn", query(extend(p, 3204), n=16, mode="adaptive"), 3072, qsa=resident),
        ]),
        "qsa-edge": (qsa, {}, [
            Turn("initial", query(edge)),
            Turn("same-block", query(extend(edge, 18)), 16),
            Turn("shorter-same-block", query(edge), 16),
            Turn("edited-mtp-lookahead", query(edit)),
            Turn("checkpoint-would-hide-final", query(edit[:16])),
            Turn("restore-mtp", query(edit)),
            Turn("toggle-mtp-off", query(edit, mode="off")),
            Turn("edit-without-mtp", query(edge, mode="off"), 16),
            Turn("invalid-token", query([0xFFFF_FFFF]), error="outside vocabulary"),
            Turn("after-invalid-token", query(edge, mode="off")),
            Turn("bad-json", '{"tokens":', error="Bad JSON"),
            Turn("after-bad-json", query(edge, mode="off")),
            Turn("changed-prefix", query([tool_ids[0]] + edge[1:], mode="off")),
        ]),
        "qsa-sparse": (qsa, {}, [
            Turn("last-direct", query(crossing, n=0), qsa=resident),
            # The old 4080 rows are still direct on entry. This turn saves
            # at 4096, then its head-bearing tail destroys that direct layout.
            Turn("cross-in-tail", query(extend(crossing, 4097)), 4080, qsa=resident),
            Turn("first-sparse-checkpoint", query(extend(crossing, 4113)), qsa=resident),
            Turn("reuse-sparse", query(extend(crossing, 4129)), 4112, qsa=resident),
        ]),
        "qsa-q4": (qsa + ["--ram-budget-mb", "3"], {"QWEN4_QSA_KV_STORE": "ram"}, [
            Turn("q8-in-budget", query(q4), qsa=q8_ram),
            Turn("q8-to-q4", query(q4, n=16), qsa=q4_ram),
            Turn("q4-repeat", query(q4, n=16), 240, qsa=q4_ram),
            Turn("q4-to-q8", query(q4), qsa=q8_ram),
            Turn("mtp-in-budget", query(extend(q4, 437)), qsa=q4_ram),
            Turn("admission-mtp-fallback", query(extend(q4, 461), mode="adaptive"), qsa=dict(q4_ram, mtp_full_pages=0)),
            Turn("target-only-after-fallback", query(extend(q4, 461), mode="off"), 448, qsa=dict(q4_ram, mtp_full_pages=0)),
            Turn("explicit-mtp-refused", query(extend(q4, 461)), error="QSA KV needs at least"),
            Turn("after-admission-error", query(extend(q4, 461), mode="off"), qsa=q4_ram),
        ]),
        "qsa-file": (qsa, {"QWEN4_QSA_KV_STORE": "file"}, [
            Turn("initial", query(prompt(77)), qsa={"kv_backing": "file", "ram_format": "q8_0"}),
            Turn("next", query(extend(prompt(77), 105)), qsa={"kv_backing": "file", "ram_format": "q8_0"}),
        ]),
        "dense512": (["--max-seq", "512"], {}, [
            Turn("initial", query(d512)),
            Turn("extension", query(extend(d512, 205)), 76),
            Turn("sampled-after-mtp", query(extend(d512, 205), **sampling)),
            Turn("sampled-extension", query(extend(d512, 221), **sampling), 204),
            Turn("seeded-repeat", query(extend(d512, 221), **sampling), 220),
            Turn("zero-temperature", query(extend(d512, 221), mode="off", temperature=0), 220),
        ]),
        "dense2048": (["--max-seq", "2048"], {}, [
            Turn("initial", query(d2048)),
            Turn("near-limit", query(extend(d2048, 2044)), 1980),
        ]),
        "dense-host-profile": (["--max-seq", "512", "--kv-host", "--profile-decode"], {}, [
            Turn("initial", query(d512, mode="auto")),
            Turn("host-kv", query(d512, mode="auto"), 76),
            Turn("profile-is-cold", query(d512, mode="auto", profile_decode=True)),
            Turn("after-profile", query(d512, mode="auto")),
        ]),
    }


def guard(path):
    free = shutil.disk_usage(path).free / 2**30
    print(f"free space: {free:.3f} GiB", flush=True)
    if free < 12:
        raise RuntimeError("Less than 12 GiB free; not starting GPU smoke")
    preflight(lambda line: print(line, flush=True))
    conflicts = subprocess.check_output([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-CimInstance Win32_Process -Filter \"Name Like 'python%'\" | "
        "Where-Object CommandLine -Match '(apply_lora_to_qwen4_e8|convert_qwen4_e8|compact_qwen4_e8|night_watchdog|web_chat)[.]py' | "
        "ForEach-Object ProcessId",
    ], text=True, timeout=15).strip()
    if conflicts:
        raise RuntimeError(f"Active conversion/chat/watchdog PIDs: {conflicts}; no process stopped")


def run(args, case, flags, overrides, turns, cold, *, legacy=False):
    kind = "cold" if cold else "warm"
    label = f"{case}/{kind}"
    cap = int(flags[flags.index("--max-seq") + 1])
    dest = args.logs / case / kind
    temp = dest / "kv-tmp"
    temp.mkdir(parents=True)
    cmd = [str(args.engine), "--serve", "--model-dir", str(args.model_dir), *flags]
    overrides = {**overrides, "QWEN4_PREFIX_CACHE": "0"} if cold else overrides
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QWEN4_", "WGPU_"))}
    env.update(overrides, TEMP=str(temp), TMP=str(temp), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    (dest / "launch.json").write_text(json.dumps(dict(command=cmd, overrides=overrides)), encoding="utf-8")
    guard(dest)
    print(f"{label}: {' '.join(flags)} {overrides}", flush=True)
    results = []
    with (dest / "stdin.jsonl").open("wb") as payload, (dest / "stdout.jsonl").open("wb") as stdout, \
         (dest / "stderr.log").open("wb") as stderr, subprocess.Popen(
             cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env
         ) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            for turn in turns:
                tag = f"{label}/{turn.name}"
                data = turn.request if isinstance(turn.request, str) else json.dumps(turn.request, separators=(",", ":"))
                wire = (data + "\n").encode("ascii")
                payload.write(wire)
                payload.flush()
                proc.stdin.write(wire)
                proc.stdin.flush()
                chunks = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"{tag}: no final reply, see {dest / 'stderr.log'}")
                    stdout.write(line)
                    stdout.flush()
                    reply = json.loads(line)
                    if reply.get("event") != "tokens":
                        break
                    assert "prefix_reused" not in reply and "hidden_last" not in reply, tag
                    chunks.append(reply)
                # Check while the process is still waiting for input, not after process teardown.
                assert not list(temp.glob("qwen4-qsa-*.kv")), f"{tag}: temporary KV still exists"
                if turn.error is not None:
                    assert not chunks and set(reply) == {"error"} and turn.error in reply["error"], (tag, reply)
                    results.append((reply, chunks, None))
                    print(f"{tag}: expected error", flush=True)
                    continue
                assert "error" not in reply, (tag, reply)
                ids = reply["generated_tokens"]
                require_exact(ids, [t for chunk in chunks for t in chunk["tokens"]], tag)
                budget = min(turn.request["max_new_tokens"], cap - len(turn.request["tokens"]))
                assert len(ids) == budget or (0 < len(ids) < budget and ids[-1] in (248044, 248046)), tag
                assert len(reply.get("hidden_last", [])) == 2048, f"{tag}: missing 2048 FP32 hidden values"
                hidden = struct.pack("<2048f", *reply["hidden_last"])
                expected = 0 if cold else turn.reused
                if legacy:
                    assert "prefix_reused" not in reply and expected == 0, tag
                else:
                    assert "prefix_reused" in reply, f"{tag}: valid GPU reply is missing prefix_reused"
                    assert type(reply["prefix_reused"]) is int and reply["prefix_reused"] == expected, (
                        f"{tag}: reuse {reply['prefix_reused']}, expected {expected}"
                    )
                for key, want in turn.qsa.items():
                    assert reply["qsa"][key] == want, (tag, key, reply["qsa"][key], want)
                if overrides.get("QWEN4_QSA_KV_STORE") == "file":
                    assert reply["qsa"]["file_bytes"] > 0 and reply["qsa"]["ram_bytes"] == 0, tag
                if case == "qsa-sparse" and turn.name in ("first-sparse-checkpoint", "reuse-sparse"):
                    assert reply["qsa"]["readback_indices_bytes"] > 0, f"{tag}: sparse path not exercised"
                if case == "qsa-resident":
                    assert reply["qsa"]["resident_scored_batches"] > 0 and reply["qsa"]["readback_indices_bytes"] == 0, tag
                decode = reply["decode"]
                if turn.name == "admission-mtp-fallback":
                    assert decode.get("mtp_fallback") == "qsa_ram", tag
                if turn.request.get("temperature", 0) > 0:
                    assert decode["mtp_proposed"] == decode["ngram_proposed"] == 0, tag
                if turn.request.get("profile_decode"):
                    assert decode.get("profile"), tag
                if "--kv-host" in flags:
                    assert reply["kv_location"] == "host", tag
                if cap == 2048:
                    assert reply["paged_kv"]["target_ram_pages"] >= 31, tag
                n = len(turn.request["tokens"])
                print(f"{tag}: {n}+{len(ids)}, reused={expected}, setup={reply['elapsed_ms'] - decode['ms']:.3f} ms, "
                      f"hidden={hash_bytes(hidden).hexdigest()}", flush=True)
                results.append((reply, chunks, hidden))
            proc.stdin.close()
            assert not proc.stdout.read(), f"{label}: extra output after the final reply"
            assert proc.wait(timeout=10) == 0, f"{label}: nonzero engine exit"
        finally:
            if proc.poll() is None:
                proc.kill()  # Only the child started by this smoke.
            watchdog.cancel()
    if case == "dense512":
        assert results[3][0]["generated_tokens"] == results[4][0]["generated_tokens"], "seeded sampling did not repeat"
    return results


def compare(case, turns, warm, cold):
    for turn, (hit, hit_chunks, hit_hidden), (miss, miss_chunks, miss_hidden) in zip(turns, warm, cold, strict=True):
        tag = f"{case}/{turn.name}"
        if turn.error is not None:
            # Both arms already validated the error. Admission errors include
            # live RAM/commit readings, which are not deterministic payloads.
            continue
        require_exact(miss["generated_tokens"], hit["generated_tokens"], tag)
        assert hit_chunks == miss_chunks, f"{tag}: stream differed"
        assert hit_hidden == miss_hidden, f"{tag}: hidden FP32 bits differed"
        det = lambda r: {k: v for k, v in r["decode"].items() if k not in ("ms", "profile")}
        assert det(hit) == det(miss), f"{tag}: decode counters differed"
    print(f"{case}: exact IDs, stream chunks, decode counters and 2048 FP32 hidden values", flush=True)


def snapshot(model):
    return {str(f.relative_to(model)): (f.stat().st_size, f.stat().st_mtime_ns)
            for f in model.rglob("*") if f.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--engine-sha", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-sha", required=True, help="SHA256 of the model index")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Case to run; default: all cases")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per engine process")
    args = parser.parse_args()
    args.engine, args.model_dir, args.logs = (item.resolve() for item in (args.engine, args.model_dir, args.logs))
    index = args.model_dir / "qwen4_e8.index.json"
    assert sha256(args.engine) == args.engine_sha.lower(), "Engine SHA mismatch"
    assert sha256(index) == args.model_sha.lower(), "Model index SHA mismatch"
    matrix = cases(Qwen4ChatEncoder(LocalTokenizer(args.tokenizer)))
    for name in args.case or matrix:
        if name not in matrix:
            parser.error(f"unknown case {name!r}; choose from {', '.join(matrix)}")
    before = snapshot(args.model_dir)
    args.logs.mkdir(parents=True)
    (args.logs / "identity.json").write_text(json.dumps(dict(
        engine=args.engine_sha, model=args.model_sha, model_snapshot=before
    )), encoding="utf-8")
    try:
        for name in args.case or matrix:
            flags, overrides, turns = matrix[name]
            warm = run(args, name, flags, overrides, turns, cold=False)
            cold = run(args, name, flags, overrides, turns, cold=True)
            compare(name, turns, warm, cold)
    finally:
        assert snapshot(args.model_dir) == before and sha256(index) == args.model_sha.lower(), "Model changed during smoke"
        assert sha256(args.engine) == args.engine_sha.lower(), "Engine changed during smoke"
    (args.logs / "passed.json").write_text(json.dumps(dict(
        engine=args.engine_sha.lower(), model=args.model_sha.lower(), cases=list(args.case or matrix)
    )), encoding="utf-8")


if __name__ == "__main__":
    main()
