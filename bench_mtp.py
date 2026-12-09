#!/usr/bin/env python3
"""Guarded RX 6800 experiment. Uses only frozen binaries, IDs and local weights."""

import argparse
import hashlib
import json
import os
import subprocess
import traceback
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter


REFERENCE_SHA = "fb0ea40f82e336f2e7b4b363878329310b3954650e9b11a2df03317702aab1e6"
FIXTURE = "gpu_runner::swiglu_fwht_tests::swiglu_down_fwht_matches_split_on_vulkan"
CASES = ("ru_story", "explain_tides", "python_merge")
HEADS = ("shortlist", "full")
FLAGS = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "QWEN4_Q8_DN_PACK": "1", "QWEN4_Q8_PACK": "all", "QWEN4_Q8_TILED": "all",
    "QWEN4_E8_FAST": "all", "QWEN4_E8_GATE_UP_TILE": "1", "QWEN4_E8_DOWN_TILE": "1",
    "QWEN4_E8_SHUFFLE": "0", "QWEN4_E8_PAIR": "0", "QWEN4_DN_SSM_RETAIN": "0",
    "QWEN4_Q8_VERIFY_ROWS": "4", "QWEN4_E8_VERIFY_GROUP": "0",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(record):
    server = subprocess.run([
        "curl.exe", "--noproxy", "*", "--silent", "--connect-timeout", "1", "--max-time", "3",
        "--output", "NUL", "--write-out", "%{http_code}", "http://127.0.0.1:8765/api/status",
    ], capture_output=True, text=True)
    engines = subprocess.check_output([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-Process -Name 'qwen4_e8_engine*' -ErrorAction SilentlyContinue | ForEach-Object Id; exit 0",
    ], text=True).split()
    http = server.stdout.strip()
    record(f"preflight HTTP={http} curl={server.returncode} engine PIDs=[{','.join(engines)}]")
    if server.returncode != 7 or http != "000" or engines:
        raise RuntimeError("GPU isolation not confirmed; no process was stopped")


def exchange(proc, query, tag, raw):
    proc.stdin.write(json.dumps(query) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"{tag}: engine exited before replying; see stderr log")
    reply = json.loads(line)
    print(json.dumps({"tag": tag, "query": query, "reply": reply}), file=raw, flush=True)
    if "error" in reply:
        raise RuntimeError(f"{tag}: {reply['error']}")
    return reply


def require_exact(expected, actual, tag):
    if expected != actual:
        pos = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))
        raise RuntimeError(f"{tag}: ID mismatch at {pos}, expected {expected[pos:pos + 1]}, got {actual[pos:pos + 1]}")


def decode_totals(results):
    stats = [r["decode"] for r in results]
    ids = sum(len(r["generated_tokens"]) - 1 for r in results)
    ms = sum(r["ms"] for r in stats)
    cycles = sum(r["verify_cycles"] for r in stats)
    rollbacks = sum(r["partial_rollbacks"] for r in stats)
    accept = [sum(v) for v in zip(*(r["mtp_accepted_by_depth"] for r in stats))]
    propose = [sum(v) for v in zip(*(r["mtp_proposed_by_depth"] for r in stats))]
    batches = [sum(v) for v in zip(*(r["verify_batches"] for r in stats))]
    return (f"{ids * 1000 / ms:.3f} tok/s; {ms / cycles:.3f} ms/cycle; {ids / cycles:.3f} tok/cycle; "
            f"MTP {', '.join(f'{a}/{p}' for a, p in zip(accept, propose))}; "
            f"{rollbacks} partial rollbacks; B1-4 {batches}; {cycles} cycles")


def real_decode(send, cases, stream):
    count, warmup = 64, 16
    variants = [("off", 1, "shortlist"), ("mtp", 1, "shortlist")]
    variants += [("mtp", depth, head) for depth in (2, 3) for head in HEADS]
    ref_checks = off_checks = warm_checks = control_checks = 0
    print(f"Real decode: {count} frozen IDs per request; {warmup} warmup IDs per variant. "
          "MTP-only fixed depths (no n-gram/auto gates); no timestamp instrumentation.", file=stream)
    for i, (name, case) in enumerate(cases.items()):
        output = case["output"]

        def run(variant, limit, arm):
            mode, depth, head = variant
            tag = f"{name} {mode}/d{depth}/{head} {arm}"
            reply = send({"action": "decode", "tokens": case["prompt"], "speculation": mode,
                          "mtp_depth": depth, "recursive_head": head, "max_new_tokens": limit}, tag)
            require_exact(output[:limit], reply["generated_tokens"], tag)
            stats = reply["decode"]
            if reply["recursive_head"] != head or stats["mtp_depth"] != depth or "profile" in stats:
                raise RuntimeError(f"{tag}: engine did not honor the unprofiled head/depth selection")
            batches = stats["verify_batches"]
            if len(batches) != 4 or sum(batches) != stats["verify_cycles"] or any(batches[depth + 1:]):
                raise RuntimeError(f"{tag}: invalid verifier batch counts: {batches}")
            if (mode == "off" and any(batches[1:])) or (mode == "mtp" and not batches[depth]):
                raise RuntimeError(f"{tag}: requested draft depth not exercised: {batches}")
            return reply

        for variant in variants:
            run(variant, warmup, "warmup")
            warm_checks += 1
        base = variants[0]
        d1 = variants[1]
        schedule = [(base, "begin"), (d1, "begin")]
        for depth in ((2, 3) if i % 2 == 0 else (3, 2)):
            schedule += [(("mtp", depth, head), f"arm{arm}") for arm, head in enumerate((*HEADS, *reversed(HEADS)), 1)]
        schedule += [(d1, "end"), (base, "end")]
        results = {v: [] for v in variants}
        for variant, arm in schedule:
            reply = run(variant, count, arm)
            ref_checks += 1
            if variant != base:
                require_exact(results[base][0]["generated_tokens"], reply["generated_tokens"], f"{name} {variant} {arm} vs off")
                off_checks += 1
                if variant[2] == "full":
                    require_exact(results["mtp", variant[1], "shortlist"][0]["generated_tokens"],
                                  reply["generated_tokens"], f"{name} d{variant[1]} {arm} vs shortlist")
                    control_checks += 1
            results[variant].append(reply)
            print(f"[real {name} {'/'.join(map(str, variant))} {arm}] {decode_totals([reply])}", file=stream, flush=True)
        for variant, replies in results.items():
            print(f"[summary {name} {'/'.join(map(str, variant))}] {decode_totals(replies)}", file=stream, flush=True)
    print(f"Exact IDs: {ref_checks}/{ref_checks} measured and {warm_checks}/{warm_checks} warmup vs frozen; "
          f"{off_checks}/{off_checks} MTP vs off; {control_checks}/{control_checks} full vs shortlist.", file=stream)


def aligned_summary(name, reply, output, stream):
    rows = reply["rows"]
    stop = reply["stop_tokens"]
    cutoff = reply["shortlist_rows"]
    if reply["target_tokens_checked"] != len(output) or len(rows) != len(output) - 3:
        raise RuntimeError(f"{name}: incomplete aligned replay")
    for j, row in enumerate(rows):
        if row["output_offset"] != j or row["labels"] != output[j + 1:j + 4]:
            raise RuntimeError(f"{name}: wrong anchor or labels at {j}")
    print(f"[aligned {name}] {len(rows)} anchors, d1 {sum(r['d1'] == r['labels'][0] for r in rows)}/{len(rows)}; "
          f"all {len(output)} target IDs verified", file=stream)
    for i in range(2):
        def outside(r):
            gold = r["labels"][i + 1]
            return gold >= cutoff and gold not in stop

        def hit(r, hidden, head, depth=i):
            return r[hidden][depth][head] == r["labels"][depth + 1]

        def prefix(r, hidden, head):
            return r["d1"] == r["labels"][0] and (i == 0 or hit(r, hidden, head, 0))

        rec_short_prefix = [r for r in rows if prefix(r, "recursive", "shortlist")]
        print(f"  d{i + 2}: outside {sum(map(outside, rows))}/{len(rows)} raw, "
              f"{sum(map(outside, rec_short_prefix))}/{len(rec_short_prefix)} on recursive/shortlist prefix", file=stream)
        for hidden in ("recursive", "target"):
            for head in HEADS:
                eligible = [r for r in rows if prefix(r, hidden, head)]
                raw = sum(hit(r, hidden, head) for r in rows)
                conditioned = sum(hit(r, hidden, head) for r in eligible)
                print(f"    {hidden}/{head}: {raw}/{len(rows)} raw, {conditioned}/{len(eligible)} prefix", file=stream)
            rescued = [r for r in rows if hit(r, hidden, "full") and not hit(r, hidden, "shortlist")]
            lost = [r for r in rows if hit(r, hidden, "shortlist") and not hit(r, hidden, "full")]
            print(f"    full at {hidden}: +{len(rescued)} ({sum(map(outside, rescued))} outside) / -{len(lost)} raw", file=stream)
        for head in HEADS:
            rescued = sum(hit(r, "target", head) and not hit(r, "recursive", head) for r in rows)
            lost = sum(hit(r, "recursive", head) and not hit(r, "target", head) for r in rows)
            print(f"    target hidden at {head}: +{rescued} / -{lost} raw", file=stream)
    stream.flush()
    # The chain is a matched replay, not an acceptance test. Prefer an anchor
    # near 20 on the same known continuation where d1 hits and d2 isn't a stop.
    eligible = [r for r in rows if r["d1"] == r["labels"][0]
                and r["d1"] not in stop and all(v not in stop for v in r["recursive"][0].values())]
    if not eligible:
        raise RuntimeError(f"{name}: no non-stop chain anchor")
    return min(eligible, key=lambda r: abs(r["output_offset"] - 20))["output_offset"]


def mtp_probes(send, cases, stream):
    anchors = {}
    print("Teacher-forced diagnostics, not decode. At d3 both hidden alternatives use the recursive d2 KV row.", file=stream)
    for name, case in cases.items():
        reply = send({"action": "aligned", "tokens": case["prompt"], "known_output": case["output"]}, f"{name} aligned")
        anchors[name] = aligned_summary(name, reply, case["output"], stream)
    print("Matched d2+d3 cache-hit replay, not decode; 2 serial submits vs 1 chain submit. No hit-rate estimate.", file=stream)
    for name, case in cases.items():
        reply = send({"action": "chain", "tokens": case["prompt"], "known_output": case["output"], "anchor": anchors[name]}, f"{name} chain")
        print(f"[chain {name}] anchor {reply['output_offset']} d2-position {reply['d2_position']}; "
              f"{len(reply['cache_ids'])} exact rows ({reply['cache_bytes']} B), fill {reply['cache_fill_ms']:.3f} ms excluded", file=stream)
        for arm in reply["arms"]:
            d2, d3 = map(mean, zip(*arm["serial_ms"]))
            chain = mean(arm["chain_ms"])
            print(f"  {arm['head']}: serial {d2:.3f} + {d3:.3f} = {d2 + d3:.3f} ms, chain {chain:.3f} ms "
                  f"(save {d2+d3-chain:+.3f} ms); {len(arm['serial_ms'])}/{len(arm['chain_ms'])} exact pairs; "
                  f"miss check {arm['miss_checked']}; stops {arm['stop_ids_checked']}", file=stream)
            for depth, stage in enumerate(arm["stages"], 2):
                gpu_parts = (f"block {stage['block_ms']:.3f}, lm_head {stage['lm_head_ms']:.3f}, argmax {stage['argmax_ms']:.3f} ms"
                             if stage["valid_timestamps"] else "stage times unavailable")
                print(f"    d{depth} marked: {stage['wall_ms']:.3f} ms wall, {stage['timestamps']}; {gpu_parts}", file=stream)
        stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bitwise", "decode", "probe"))
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    folder = args.artifacts.resolve(strict=True)
    reference = args.reference.read_bytes()
    if hashlib.sha256(reference).hexdigest() != REFERENCE_SHA:
        raise RuntimeError("Frozen reference SHA256 changed")
    cases = json.loads(reference)["cases"]
    cases = {name + suffix: cases[name + suffix] for suffix in ("", "@416") for name in CASES}
    if args.phase == "bitwise":
        exe, checksum = folder / "qwen4_e8_engine-mtp-bitwise.exe", "fixture.sha256"
        command = [str(exe), "--ignored", "--exact", "--nocapture", FIXTURE]
    else:
        exe, checksum = folder / "qwen4_e8_engine-mtp-probe.exe", "engine.sha256"
        command = [str(exe), "--model-dir", str(args.model_dir.resolve(strict=True)), "--bench-mtp"]
    digest = sha256(exe)
    if digest != (folder / checksum).read_text(encoding="ascii").strip().lower():
        raise RuntimeError(f"Frozen checksum changed: {exe}")

    phase = args.phase
    start = perf_counter()

    def record(message):
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {phase} {message}"
        with (folder / "runs.txt").open("a", encoding="utf-8") as f:
            print(line, file=f)
        print(line, flush=True)

    with ((folder / f"{phase}.stdout.log").open("x", encoding="utf-8") as out,
          (folder / f"{phase}.stderr.log").open("x", encoding="utf-8") as err):
        record(f"command={json.dumps(command)} exe SHA256={digest} client SHA256={sha256(Path(__file__))} reference SHA256={REFERENCE_SHA}")
        record("flags " + " ".join(f"{key}={value}" for key, value in FLAGS.items()))
        env = {**os.environ, **FLAGS}
        try:
            if phase == "bitwise":
                preflight(record)
                subprocess.run(command, env=env, stdout=out, stderr=err, check=True)
            else:
                with (folder / f"{phase}.jsonl").open("x", encoding="utf-8") as raw:
                    preflight(record)
                    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                          text=True, encoding="utf-8") as proc:
                        def send(query, tag):
                            return exchange(proc, query, tag, raw)

                        (real_decode if phase == "decode" else mtp_probes)(send, cases, out)
                        proc.stdin.close()
                        if proc.wait() != 0:
                            raise RuntimeError(f"Engine exit code {proc.returncode}")
        except Exception:
            traceback.print_exc(file=err)
            record(f"FAILED after {perf_counter() - start:.1f}s; logs {folder}")
            raise
    record(f"exit=0 after {perf_counter() - start:.1f}s; logs {folder}")


if __name__ == "__main__":
    main()
