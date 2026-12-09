#!/usr/bin/env python3
"""Compare speculative modes on the same GPU, weights, and greedy tokens."""

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from time import perf_counter

from chat_runner import load_tokenizer, resolve_engine
from encoding_qwen4 import Qwen4ChatEncoder


CASES = {
    "story": "Write a long short story about a robot repairing a radio in the rain.",
    "code": "Write a Python function for topological sorting with cycle detection. Include tests.",
    "repeat": "Repeat this exact sentence 24 times, each on a separate line: Fast GPUs make AI inference fly.",
}
ORDINARY_CASES = {
    "explain_tides": "Explain ocean tides to a curious twelve-year-old. Include a concrete example of why high tide occurs twice a day in many places.",
    "write_email": "Draft a friendly email to neighbors proposing a weekend tool-sharing library. Explain how borrowing and returns could work.",
    "plan_trip": "Plan a rainy afternoon in a small town for a family with two children. Include both indoor activities and a backup plan.",
    "compare_bikes": "Compare buying a used commuter bicycle with renting one for four months. Walk through an example budget and the practical tradeoffs.",
    "ru_story": "Напиши сцену, в которой ночной диспетчер узнаёт голос давнего друга по радио. Передай обстановку и эмоции через детали и диалог.",
    "python_merge": "Write a Python function that merges overlapping half-open time intervals. Explain what happens when two intervals touch, and include tests.",
    "rust_parser": "Write a Rust function that parses comma-separated key=value pairs into a BTreeMap. Return a descriptive error for malformed fields or duplicate keys.",
    "js_debounce": "Implement a debounce helper in TypeScript that preserves argument types and exposes a cancel method. Show an example of its use.",
    "sql_events": "Given a table events(user_id, event_time, event_type), write a PostgreSQL query for the first purchase after each user's first signup. Explain how ties are handled.",
    "go_worker": "Show a small Go worker pool that processes numbered jobs and stops promptly when the context is canceled. Explain who closes each channel.",
}
SUITES = {"regression": CASES, "ordinary": ORDINARY_CASES}
DEFAULT_MODES = ("off", "ngram", "mtp", "auto")
MODES = (*DEFAULT_MODES, "adaptive")
FIXED_MTP_MODES = ("mtp", "auto")
MTP_MODES = (*FIXED_MTP_MODES, "adaptive")
STABILITY_TPS = 70.0
MAX_CONTEXT = 512
PADDING = (
    " The archive has maps, seed catalogs, weather records, and logs from a small observatory."
    " One page records the shipping routes in spring; another describes an old bridge."
    " Workshop notes list spare parts in numbered drawers next to the main entrance."
)


def make_prompt(encoder, question, context):
    segments = encoder.encode(
        [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": question}],
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    tokens = encoder.to_tokens(segments)
    if not context or context == len(tokens):
        return tokens
    if context < len(tokens):
        raise ValueError(f"--prompt-tokens {context} is shorter than the {len(tokens)}-token prompt")
    offset = next(i for i, seg in enumerate(segments) if seg.tag == "user/content")
    start = len(encoder.to_tokens(segments[:offset]))
    count = context - len(tokens)
    pads = encoder.tok.tokenize_segment(PADDING)
    separator = encoder.tok.tokenize_segment("\n\n")
    body_len = max(0, count - len(separator))
    body = (pads * ((body_len + len(pads) - 1) // len(pads)))[:body_len]
    tokens[start:start] = body + separator[:count]
    return tokens


def first_difference(expected, actual):
    return next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))


def describe_draft_reasons(reasons):
    counts = " ".join(f"{why}={count}" for why, count in sorted(reasons.items()) if count)
    return f"; draft policy: {counts or 'no decisions'}"


@dataclass
class DecodeTotals:
    tokens: int = 0
    ms: float = 0.0
    cycles: int = 0
    rollbacks: int = 0
    accepted: list[int] = field(default_factory=lambda: [0, 0, 0])
    proposed: list[int] = field(default_factory=lambda: [0, 0, 0])
    speeds: list[float] = field(default_factory=list)
    draft_reasons: Counter = field(default_factory=Counter)

    def add(self, decoded, stats):
        self.tokens += decoded
        self.ms += stats["ms"]
        self.cycles += stats.get("verify_cycles", 0)
        self.rollbacks += stats.get("partial_rollbacks", 0)
        for totals, key in ((self.accepted, "mtp_accepted_by_depth"), (self.proposed, "mtp_proposed_by_depth")):
            for depth, count in enumerate(stats.get(key, ())):
                totals[depth] += count
        self.draft_reasons.update(stats.get("draft_policy", {}))
        speed = decoded * 1000.0 / max(stats["ms"], 0.001)
        self.speeds.append(speed)
        return speed

    def cycle_summary(self):
        if not self.cycles:
            return ""
        detail = f"; {self.tokens / self.cycles:.2f} tok/cycle, {self.ms / self.cycles:.1f} ms/cycle"
        if self.proposed[0]:
            detail += "; MTP by depth " + " ".join(f"{a}/{p}" for a, p in zip(self.accepted, self.proposed) if p)
        if self.rollbacks:
            detail += f"; {self.rollbacks} partial rollbacks"
        return detail


@dataclass
class ProfileTotals:
    cycles: int = 0
    wall_ms: float = 0.0
    totals: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)

    def add(self, stats):
        self.cycles += stats["verify_cycles"]
        self.wall_ms += stats["ms"]
        profile = stats.get("profile")
        if profile is None:
            raise RuntimeError("Engine did not return an opt-in decode cycle profile")
        self.totals.update({k: v for k, v in profile.items() if k != "rejected" and v is not None})
        self.rejected.update(profile["rejected"])

    def summary(self):
        if not self.cycles:
            return "no decode cycles"
        per_cycle = lambda key: f"{self.totals[key] / self.cycles:.2f}"
        copy = per_cycle("gpu_readback_ms") if "gpu_readback_ms" in self.totals else "unavailable"
        valid, samples = self.totals["valid_samples"], self.totals["samples"]
        gpu = (f"verify {per_cycle('verify_ms')}, MTP draft {per_cycle('mtp_draft_ms')}, "
               f"MTP cache {per_cycle('mtp_cache_ms')}, GPU readback {copy}") if valid else "GPU times unavailable"
        remainder = "remainder (includes unmeasured GPU work)" if valid != samples or copy == "unavailable" else "remainder"
        reasons = "; " + ", ".join(f"{count} {why}" for why, count in sorted(self.rejected.items())) if self.rejected else ""
        return (f"{self.wall_ms / self.cycles:.2f} ms/cycle wall over {self.cycles} cycles; {gpu}, "
                f"{remainder} {per_cycle('remainder_ms')}; CPU map/wait {per_cycle('cpu_map_wait_ms')} (overlaps GPU); "
                f"{valid}/{samples} valid timestamp samples{reasons}")


def exchange(proc, query):
    streaming = query.get("stream", False)
    start = perf_counter() if streaming else None
    first_ms = None
    committed = []
    proc.stdin.write(json.dumps(query) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited before replying")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if reply.get("event") == "tokens":
            chunk = reply.get("tokens")
            if not streaming or not isinstance(chunk, list) or not chunk:
                raise RuntimeError("Unexpected streamed token chunk")
            if first_ms is None:
                if len(chunk) != 1:
                    raise RuntimeError("Prefill token was not sent separately")
                first_ms = (perf_counter() - start) * 1000.0
            committed.extend(chunk)
            continue
        if streaming:
            if first_ms is None or committed != reply.get("generated_tokens"):
                raise RuntimeError("Streamed token IDs differ from the final response")
            reply["ttft_ms"] = first_ms
        return reply


def request_decode(proc, tokens, mode, count, depth, *, stream=False, profile=False, kv_host=False, kernel=None):
    query = {"tokens": tokens, "max_new_tokens": count, "speculation": mode}
    if depth > 1 or mode == "adaptive":
        query["mtp_depth"] = depth
    if stream:
        query["stream"] = True
    if profile:
        query["profile_decode"] = True
    if kernel is not None:
        query["verify_kernel"] = kernel
    reply = exchange(proc, query)
    stats = reply["decode"]
    if mode in MTP_MODES and stats.get("mtp_depth") != depth:
        option = "--adaptive-cap" if mode == "adaptive" else "--mtp-depth"
        raise RuntimeError(f"Engine did not honor {option}")
    if mode == "adaptive":
        trace = stats.get("draft_policy")
        if not isinstance(trace, dict) or not trace or any(type(n) is not int or n < 0 for n in trace.values()):
            raise RuntimeError("Engine did not return valid adaptive draft policy reason counts")
    if kv_host and reply.get("kv_location") != "host":
        raise RuntimeError("Engine did not confirm host KV mode")
    if kernel is not None:
        if reply.get("verify_kernel") != kernel:
            raise RuntimeError(f"Engine did not confirm verifier kernel {kernel}")
        batches = stats.get("verify_batches")
        if (not isinstance(batches, list) or len(batches) != 4 or any(type(n) is not int or n < 0 for n in batches)
                or sum(batches) != stats["verify_cycles"] or (mode == "off" and any(batches[1:]))):
            raise RuntimeError("Engine did not return valid verifier batch counts")
    return reply


KERNEL_CANDIDATES = {"ssm-retain": "ssm_retain", "q8-rows2": "q8_rows2", "e8-group": "e8_group"}


def bench_kernel_abba(command, cases, reference, variants, candidate, count, warmup, repeat):
    """Change only the verifier kernel in consecutive real decode requests."""
    arms = ("legacy", candidate, candidate, "legacy")
    totals = defaultdict(DecodeTotals)
    batch_counts = defaultdict(Counter)
    matched_reference = matched_control = matched_off = warm_requests = 0
    print(f"Real decode ABBA: legacy / {candidate} / {candidate} / legacy per case and mode; "
          f"off, if selected, is a separate B=1 control. Warm each kernel up to {warmup} IDs before its first measurement.", flush=True)

    def check(expected, output, name, source):
        if expected != output:
            i = first_difference(expected, output)
            raise RuntimeError(f"{name}: mismatch vs {source} at output ID {i} ({expected[i:i+1]} vs {output[i:i+1]})")

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        try:
            # Warm both pipelines at each context length. Keep the measured
            # ABBA sequence free of extra generations or process restarts.
            warmed = set()
            for (context, name), tokens in cases.items():
                expected = reference[name]["output"][:warmup]
                for mode, depth, label in variants:
                    if (context, label) in warmed:
                        continue
                    for kernel in (("legacy",) if mode == "off" else ("legacy", candidate)):
                        reply = request_decode(proc, tokens, mode, warmup, depth, kernel=kernel)
                        check(expected, reply["generated_tokens"], f"{name}/{label}/{kernel} warmup", "reference")
                        warm_requests += 1
                    warmed.add((context, label))
            for (context, name), tokens in cases.items():
                expected = reference[name]["output"][:count]
                for trial in range(1, repeat + 1):
                    off = None
                    for mode, depth, label in variants:
                        control = schedule = None
                        for arm, kernel in enumerate(("legacy",) if mode == "off" else arms, 1):
                            tag = f"{name} {label} trial={trial} arm={arm}"
                            reply = request_decode(proc, tokens, mode, count, depth, kernel=kernel)
                            output, stats = reply["generated_tokens"], reply["decode"]
                            check(expected, output, tag, "reference")
                            matched_reference += 1
                            if mode == "off":
                                off = output
                            elif off is not None:
                                check(off, output, tag, "off")
                                matched_off += 1
                            counters = {key: value for key, value in stats.items() if key != "ms"}
                            if arm == 1:
                                control, schedule = output, counters
                            else:
                                check(control, output, tag, "arm 1")
                                if schedule != counters:
                                    raise RuntimeError(f"{tag}: proposal, acceptance, batch or rollback counts changed vs arm 1")
                                matched_control += kernel == candidate
                            cycles = stats["verify_cycles"]
                            if cycles <= 0 or stats["ms"] <= 0:
                                raise RuntimeError(f"{tag}: no measured decode cycles")
                            key = context, label, kernel
                            decoded = len(output) - 1
                            rate = totals[key].add(decoded, stats)
                            batches = stats["verify_batches"]
                            batch_counts[key].update(dict(enumerate(batches, start=1)))
                            b = "/".join(map(str, batches))
                            print(f"[Kernel ABBA {tag}] {kernel}: {rate:.3f} tok/s, {stats['ms'] / cycles:.3f} ms/cycle; "
                                  f"{decoded} decoded, {cycles} cycles, {stats['ms']:.3f} ms, B1/2/3/4={b}, "
                                  f"{stats['partial_rollbacks']} partial rollbacks", flush=True)
        finally:
            proc.stdin.close()
    if proc.returncode != 0:
        raise RuntimeError(f"Engine exited with code {proc.returncode}")
    if not any(sum(batches[i] for i in (2, 3, 4)) for key, batches in batch_counts.items() if key[2] == candidate):
        raise RuntimeError("No candidate requests exercised a verifier batch B>=2")
    for (context, label, kernel), total in totals.items():
        b = "/".join(str(batch_counts[context, label, kernel][i]) for i in range(1, 5))
        print(f"[Kernel ABBA aggregate ctx={context or 'short'} {label}] {kernel}: {total.tokens * 1000 / total.ms:.3f} tok/s, "
              f"{total.ms / total.cycles:.3f} ms/cycle; {total.tokens / total.cycles:.3f} tok/cycle, "
              f"{len(total.speeds)} requests, B1/2/3/4={b}, {total.rollbacks} partial rollbacks")
    print(f"Greedy token parity vs reference: OK ({matched_reference}/{matched_reference} measured, {warm_requests}/{warm_requests} warmup)")
    print(f"Greedy token and decode schedule parity of candidate vs matched controls: OK ({matched_control}/{matched_control})")
    if matched_off:
        print(f"Greedy token parity vs off: OK ({matched_off}/{matched_off})")


def describe_routes(stats):
    saved = 1 - stats["distinct_bytes"] / stats["selected_bytes"]
    return (f"{saved:.1%} repeated expert payload within batches "
            f"({stats['distinct']}/{stats['selections']} distinct selections)")


def bench_oracle(command, cases, reference, batch_sizes, repeat, compare_snapshots, trace_routing=False):
    totals = defaultdict(DecodeTotals)
    route_totals = defaultdict(Counter)
    routed_requests = 0
    print("Verifier oracle: known greedy continuation, no draft or rollback. Not decode tok/s.", flush=True)
    if trace_routing:
        print("Router analysis: theoretical compressed weight reuse, not DRAM traffic or timings.", flush=True)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        def request(tokens, output, batch, skip):
            reply = exchange(proc, {
                "tokens": tokens, "known_output": output, "batch_size": batch, "skip_snapshots": skip,
            })
            verified = len(output) - 1
            if reply["verified"] != verified or reply["verify_cycles"] != (verified + batch - 1) // batch:
                raise RuntimeError("Unexpected oracle verifier counts")
            if trace_routing:
                routing = reply.get("routing", {})
                if (routing.get("selections") != (40 * 8 * verified)
                        or not 0 < routing.get("distinct", 0) <= routing["selections"]
                        or not 0 < routing.get("distinct_bytes", 0) <= routing.get("selected_bytes", 0)):
                    raise RuntimeError("Unexpected oracle routing counts")
            return reply

        try:
            (_, name), tokens = next(iter(cases.items()))
            request(tokens, reference[name]["output"][:8], 1, False)
            for (context, name), tokens in cases.items():
                output = reference[name]["output"]
                for _ in range(repeat):
                    for batch in batch_sizes:
                        for skip in ((False, True) if compare_snapshots and batch > 1 else (False,)):
                            label = f"B={batch} snapshots={'off' if skip else 'on'}"
                            try:
                                stats = request(tokens, output, batch, skip)
                            except RuntimeError as exc:
                                raise RuntimeError(f"{name} {label}: {exc}") from exc
                            if trace_routing:
                                routing = stats["routing"]
                                route_totals[context, batch].update(routing)
                                routed_requests += 1
                                print(f"{name:>10} B={batch}: {describe_routes(routing)}", flush=True)
                            else:
                                rate = totals[context, batch, skip].add(stats["verified"], stats)
                                print(f"{name:>10} {label}: {rate:5.1f} verified positions/s, "
                                      f"{stats['ms'] / stats['verify_cycles']:.1f} ms/cycle", flush=True)
        finally:
            proc.stdin.close()

    count = routed_requests
    for (context, batch), routing in route_totals.items():
        label = str(context) if context else "short"
        print(f"{label:>5} B={batch} aggregate: {describe_routes(routing)}")
    for (context, batch, skip), total in totals.items():
        label = str(context) if context else "short"
        samples = total.speeds
        count += len(samples)
        passed = sum(rate >= STABILITY_TPS for rate in samples)
        print(f"{label:>5} B={batch} snapshots={'off' if skip else 'on'} aggregate: "
              f"{total.tokens * 1000.0 / total.ms:.1f} verified positions/s "
              f"(median {median(samples):.1f}, min {min(samples):.1f}, >=70: {passed}/{len(samples)}); "
              f"{total.ms / total.cycles:.1f} ms/cycle")
    print(f"Oracle greedy parity vs reference: OK ({count} requests)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine")
    parser.add_argument("--model-dir", default="./out_qwen4_e8")
    parser.add_argument("--tokenizer", default=".")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=0,
                        help="Warm every requested prompt size and mode/depth with this many output tokens before measurement")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES)
    parser.add_argument("--mtp-depth", nargs="+", type=int, choices=(1, 2, 3), default=[1],
                        help="Fixed MTP depth for mtp/auto (one depth or several for A/B)")
    parser.add_argument("--adaptive-cap", type=int, choices=(1, 2),
                        help="Maximum adaptive proposals per cycle (default: 2)")
    parser.add_argument("--suite", choices=SUITES, default="regression", help="Use ordinary for mixed text/code without forced repetitions")
    parser.add_argument("--cases", nargs="+", help="Select cases from the chosen suite (default: all)")
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[0], help="Exact padded prompt sizes; 0 uses the original prompts")
    parser.add_argument("--save-reference", type=Path, help="Save off-mode tokens for comparison with another build")
    parser.add_argument("--reference", type=Path, help="Require exact output token parity with a saved reference")
    parser.add_argument("--oracle-batch", nargs="+", type=int, choices=(1, 2, 3, 4),
                        help="Diagnostic only: replay the saved greedy continuation with these verifier batch sizes")
    parser.add_argument("--oracle-compare-snapshots", action="store_true", help="Also measure the oracle without checkpoint writes")
    parser.add_argument("--oracle-no-mtp", action="store_true", help="Leave MTP weights unloaded during the oracle (VRAM A/B)")
    parser.add_argument("--oracle-routing", action="store_true", help="Count reusable expert weight payload within each oracle batch; no timings")
    parser.add_argument("--stream", action="store_true", help="Check streamed IDs and measure first-token latency to the local JSONL client")
    parser.add_argument("--profile-decode", action="store_true", help="Diagnostic auto d1 cycle breakdown, not a throughput benchmark")
    parser.add_argument("--kernel-abba", choices=KERNEL_CANDIDATES,
                        help="Compare one opted-in verifier kernel against legacy in real decode in one process")
    parser.add_argument("--kv-host", action="store_true", help="Use host-visible attention KV (experimental Vulkan mode)")
    parser.add_argument("--require-stable", action="store_true", help="For each prompt size, require at least 70 decode tok/s on 90%% of requests in --gate-mode")
    parser.add_argument("--gate-mode", choices=MODES, default="auto")
    args = parser.parse_args()
    if args.repeat < 1 or args.max_new_tokens < 1:
        parser.error("--repeat and --max-new-tokens must be positive")
    if args.warmup_tokens < 0 or (args.warmup_tokens and args.oracle_batch):
        parser.error("--warmup-tokens must be nonnegative and is for the decode benchmark")
    if any(not 0 <= n < MAX_CONTEXT for n in args.prompt_tokens):
        parser.error(f"--prompt-tokens must be in 0..{MAX_CONTEXT - 1}")
    if args.save_reference and "off" not in args.modes:
        parser.error("--save-reference requires off in --modes")
    if args.oracle_batch and (not args.reference or args.save_reference or args.require_stable):
        parser.error("--oracle-batch requires --reference and is not a decode stability test")
    if args.oracle_batch and (args.stream or args.kv_host):
        parser.error("--stream and --kv-host are options for the decode benchmark, not the oracle")
    if (args.oracle_compare_snapshots or args.oracle_no_mtp or args.oracle_routing) and not args.oracle_batch:
        parser.error("--oracle-compare-snapshots, --oracle-no-mtp and --oracle-routing require --oracle-batch")
    if args.oracle_routing and args.oracle_compare_snapshots:
        parser.error("--oracle-routing counts experts and cannot compare snapshot timings")
    if args.profile_decode and (args.modes != ["auto"] or args.mtp_depth != [1] or args.oracle_batch
                                or args.require_stable or args.stream or args.max_new_tokens < 2):
        parser.error("--profile-decode requires non-streaming decode with --modes auto --mtp-depth 1 and no throughput gate")
    if args.kernel_abba and (not args.reference or not 2 <= args.warmup_tokens <= args.max_new_tokens
                             or args.oracle_batch or args.profile_decode or args.stream or args.kv_host
                             or args.save_reference or args.require_stable or set(args.modes) == {"off"}):
        parser.error("--kernel-abba needs --reference, at least two warmup IDs, a speculative mode, and ordinary unprofiled GPU decode")
    if args.mtp_depth != [1] and not any(mode in FIXED_MTP_MODES for mode in args.modes):
        parser.error("--mtp-depth requires mtp or auto in --modes")
    if args.adaptive_cap is not None and "adaptive" not in args.modes:
        parser.error("--adaptive-cap requires adaptive in --modes")
    if args.require_stable:
        if args.suite != "ordinary" or args.cases:
            parser.error("--require-stable requires the full ordinary suite")
        if args.gate_mode not in args.modes or "off" not in args.modes or not args.reference:
            parser.error("--require-stable requires --reference and both off and --gate-mode in --modes")
        if len(args.mtp_depth) != 1:
            parser.error("--require-stable requires a single MTP depth")

    # Run off first, independent of CLI ordering. Keep all variants in the same
    # GPU process and check each of them against the same token IDs.
    depths_by_mode = dict.fromkeys(FIXED_MTP_MODES, args.mtp_depth)
    depths_by_mode["adaptive"] = [args.adaptive_cap or 2]
    variants = [
        (mode, depth, f"{mode}/d{depth}" if mode in FIXED_MTP_MODES and args.mtp_depth != [1] else mode)
        for mode in sorted(args.modes, key=lambda mode: mode != "off")
        for depth in depths_by_mode.get(mode, [1])
    ]
    gate_labels = {label for mode, _, label in variants if mode == args.gate_mode}

    questions = SUITES[args.suite]
    names = args.cases or list(questions)
    if any(name not in questions for name in names):
        parser.error(f"{args.suite} cases: {', '.join(questions)}")

    encoder = Qwen4ChatEncoder(load_tokenizer(args.tokenizer))
    try:
        cases = {
            (context, name if context == 0 else f"{name}@{context}"): make_prompt(encoder, questions[name], context)
            for context in args.prompt_tokens
            for name in names
        }
    except ValueError as exc:
        parser.error(str(exc))
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        ref_count = reference["max_new_tokens"]
        if ref_count != args.max_new_tokens and not (args.kernel_abba and args.max_new_tokens <= ref_count):
            parser.error("--max-new-tokens does not match the reference")
        reference = reference["cases"]
        for (_, name), tokens in cases.items():
            if name not in reference or reference[name]["prompt"] != tokens:
                parser.error(f"{name}: prompt does not match the reference")

    command = [resolve_engine(args.engine), "--model-dir", args.model_dir]
    if args.oracle_batch:
        for (_, name) in cases:
            if len(reference[name]["output"]) < 2:
                parser.error(f"{name}: oracle requires at least two generated reference tokens")
        command.append("--bench-oracle")
        if args.oracle_no_mtp:
            command.append("--no-mtp")
        if args.oracle_routing:
            command.append("--bench-oracle-routing")
        bench_oracle(command, cases, reference, args.oracle_batch, args.repeat, args.oracle_compare_snapshots, args.oracle_routing)
        return

    command.append("--serve")
    if args.profile_decode:
        command.append("--profile-decode")
        print("Decode cycle profile: diagnostic timestamps, excluded from decode throughput comparisons.", flush=True)
    if args.kv_host:
        command.append("--kv-host")
    if not any(mode in MTP_MODES for mode in args.modes):
        command.append("--no-mtp")
    if args.kernel_abba:
        command.append("--bench-decode-kernels")
        bench_kernel_abba(command, cases, reference, variants, KERNEL_CANDIDATES[args.kernel_abba],
                          args.max_new_tokens, args.warmup_tokens, args.repeat)
        return

    totals = defaultdict(DecodeTotals)
    profiles = defaultdict(ProfileTotals)
    ttfts = defaultdict(list)
    saved = {}
    mode_errors, reference_errors = [], []
    mode_checks = reference_checks = 0

    def check_parity(errors, name, mode, expected, output):
        if output != expected:
            idx = first_difference(expected, output)
            errors.append(f"{name}/{mode}: mismatch at generated token {idx} ({expected[idx:idx+1]} vs {output[idx:idx+1]})")

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        def request(tokens, mode, count, depth=1, profile=False):
            return request_decode(proc, tokens, mode, count, depth, stream=args.stream, profile=profile, kv_host=args.kv_host)

        try:
            if args.warmup_tokens:
                warmed = set()
                for (context, _), tokens in cases.items():
                    if context not in warmed:
                        for mode, depth, _ in variants:
                            request(tokens, mode, args.warmup_tokens, depth)
                        warmed.add(context)
                print(f"Warmup: {len(warmed)} prompt sizes x {len(variants)} modes/depths, "
                      f"up to {args.warmup_tokens} output IDs each; not counted", flush=True)
            else:
                request(next(iter(cases.values())), "off", 8)
            for (context, name), tokens in cases.items():
                expected = None
                for trial in range(args.repeat):
                    for mode, depth, label in variants:
                        reply = request(tokens, mode, args.max_new_tokens, depth, profile=args.profile_decode)
                        output = reply["generated_tokens"]
                        stats = reply["decode"]
                        count = len(output)
                        # The prefill supplies the first token, outside the decode timer.
                        decoded = max(0, count - 1)
                        if mode == "off":
                            saved.setdefault(name, {"prompt": tokens, "output": output})
                            if expected is None:
                                expected = output
                        if expected is not None and (mode != "off" or trial > 0):
                            mode_checks += 1
                            check_parity(mode_errors, name, label, expected, output)
                        if reference is not None:
                            reference_checks += 1
                            check_parity(reference_errors, name, label, reference[name]["output"], output)
                        if args.profile_decode:
                            profiles[context].add(stats)
                            print(f"{name:>10} {label:>7}: profiled {stats['verify_cycles']} cycles, {count} generated", flush=True)
                            continue
                        speed = totals[context, label].add(decoded, stats)
                        detail = ""
                        if cycles := stats.get("verify_cycles"):
                            detail += f", {decoded / cycles:.2f} tok/cycle, {stats['ms'] / cycles:.1f} ms/cycle"
                        if rollbacks := stats.get("partial_rollbacks"):
                            detail += f", {rollbacks} partial rollbacks"
                        if stats.get("mtp_proposed_by_depth", [0])[0]:
                            by_depth = zip(stats["mtp_accepted_by_depth"], stats["mtp_proposed_by_depth"])
                            detail += " (MTP " + " ".join(f"{a}/{p}" for a, p in by_depth if p) + " by depth)"
                        if args.stream:
                            ttfts[context, label].append(reply["ttft_ms"])
                            detail += f", TTFT {reply['ttft_ms']:.0f} ms"
                        if mode == "adaptive":
                            detail += describe_draft_reasons(stats["draft_policy"])
                        print(
                            f"{name:>10} {label:>7}: {speed:5.1f} tok/s, {count:3} generated; "
                            f"MTP {stats['mtp_accepted']}/{stats['mtp_proposed']}, "
                            f"n-gram {stats['ngram_accepted']}/{stats['ngram_proposed']}{detail}",
                            flush=True,
                        )
        finally:
            proc.stdin.close()

    stability_errors = []
    for (context, mode), total in totals.items():
        label = str(context) if context else "short"
        samples = total.speeds
        passed = sum(speed >= STABILITY_TPS for speed in samples)
        first_tokens = ttfts.get((context, mode))
        ttft_summary = f"; warm TTFT median {median(first_tokens):.0f} ms" if first_tokens else ""
        draft_summary = describe_draft_reasons(total.draft_reasons) if total.draft_reasons else ""
        print(f"{label:>5} {mode:>7} aggregate: {total.tokens * 1000.0 / max(total.ms, 0.001):.1f} tok/s "
              f"(median {median(samples):.1f}, min {min(samples):.1f}, >=70: {passed}/{len(samples)})"
              f"{total.cycle_summary()}{ttft_summary}{draft_summary}")
        if args.require_stable and mode in gate_labels and passed * 10 < len(samples) * 9:
            stability_errors.append(f"{label}/{mode}: {passed}/{len(samples)} at >=70 tok/s (need >=90%)")
    for context, profile in profiles.items():
        label = str(context) if context else "short"
        print(f"{label:>5} auto d1 cycle profile: {profile.summary()}")
    for label, errors, checked in (
        ("within build", mode_errors, mode_checks),
        ("vs reference", reference_errors, reference_checks),
    ):
        if checked:
            print(f"Greedy token parity {label}: {'FAILED' if errors else 'OK'} ({checked - len(errors)}/{checked})", flush=True)
            for error in errors:
                print(f"  {error}", flush=True)
    if args.require_stable:
        print(f"Decode stability {args.gate_mode}: {'FAILED' if stability_errors else 'OK'}")
        for error in stability_errors:
            print(f"  {error}")
    if mode_errors or reference_errors or stability_errors:
        raise SystemExit(1)
    if args.save_reference:
        args.save_reference.write_text(json.dumps({"max_new_tokens": args.max_new_tokens, "cases": saved}), encoding="utf-8")


if __name__ == "__main__":
    main()
