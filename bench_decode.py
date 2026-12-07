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
MODES = ("off", "ngram", "mtp", "auto")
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


@dataclass
class DecodeTotals:
    tokens: int = 0
    ms: float = 0.0
    cycles: int = 0
    rollbacks: int = 0
    accepted: list[int] = field(default_factory=lambda: [0, 0, 0])
    proposed: list[int] = field(default_factory=lambda: [0, 0, 0])
    speeds: list[float] = field(default_factory=list)

    def add(self, decoded, stats):
        self.tokens += decoded
        self.ms += stats["ms"]
        self.cycles += stats.get("verify_cycles", 0)
        self.rollbacks += stats.get("partial_rollbacks", 0)
        for totals, key in ((self.accepted, "mtp_accepted_by_depth"), (self.proposed, "mtp_proposed_by_depth")):
            for depth, count in enumerate(stats.get(key, ())):
                totals[depth] += count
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
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--mtp-depth", nargs="+", type=int, choices=(1, 2, 3), default=[1],
                        help="MTP proposals per cycle (one depth or several for A/B)")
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
    parser.add_argument("--kv-host", action="store_true", help="Use host-visible attention KV (experimental Vulkan mode)")
    parser.add_argument("--require-stable", action="store_true", help="For each prompt size, require at least 70 decode tok/s on 90%% of requests in --gate-mode")
    parser.add_argument("--gate-mode", choices=MODES, default="auto")
    args = parser.parse_args()
    if args.repeat < 1 or args.max_new_tokens < 1:
        parser.error("--repeat and --max-new-tokens must be positive")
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
    mtp_modes = ("mtp", "auto")
    if args.mtp_depth != [1] and not any(mode in mtp_modes for mode in args.modes):
        parser.error("--mtp-depth requires mtp or auto in --modes")
    if args.require_stable:
        if args.suite != "ordinary" or args.cases:
            parser.error("--require-stable requires the full ordinary suite")
        if args.gate_mode not in args.modes or "off" not in args.modes or not args.reference:
            parser.error("--require-stable requires --reference and both off and --gate-mode in --modes")
        if len(args.mtp_depth) != 1:
            parser.error("--require-stable requires a single MTP depth")

    # Run off first, independent of CLI ordering. Keep all variants in the same
    # GPU process and check each of them against the same token IDs.
    variants = [
        (mode, depth, f"{mode}/d{depth}" if mode in mtp_modes and args.mtp_depth != [1] else mode)
        for mode in sorted(args.modes, key=lambda mode: mode != "off")
        for depth in (args.mtp_depth if mode in mtp_modes else [1])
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
        if reference["max_new_tokens"] != args.max_new_tokens:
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
    if args.kv_host:
        command.append("--kv-host")
    if not any(mode in mtp_modes for mode in args.modes):
        command.append("--no-mtp")

    totals = defaultdict(DecodeTotals)
    ttfts = defaultdict(list)
    saved = {}
    mode_errors, reference_errors = [], []

    def check_parity(errors, name, mode, expected, output):
        if output != expected:
            idx = first_difference(expected, output)
            errors.append(f"{name}/{mode}: mismatch at generated token {idx} ({expected[idx:idx+1]} vs {output[idx:idx+1]})")

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        def request(tokens, mode, count, depth=1):
            query = {"tokens": tokens, "max_new_tokens": count, "speculation": mode}
            if depth > 1:
                query["mtp_depth"] = depth
            if args.stream:
                query["stream"] = True
            reply = exchange(proc, query)
            if "mtp_depth" in query and reply["decode"].get("mtp_depth") != depth:
                raise RuntimeError("Engine did not honor --mtp-depth")
            if args.kv_host and reply.get("kv_location") != "host":
                raise RuntimeError("Engine did not confirm host KV mode")
            return reply

        try:
            request(next(iter(cases.values())), "off", 8)
            for (context, name), tokens in cases.items():
                expected = None
                for _ in range(args.repeat):
                    for mode, depth, label in variants:
                        reply = request(tokens, mode, args.max_new_tokens, depth)
                        output = reply["generated_tokens"]
                        stats = reply["decode"]
                        count = len(output)
                        # The prefill supplies the first token, outside the decode timer.
                        decoded = max(0, count - 1)
                        speed = totals[context, label].add(decoded, stats)
                        if mode == "off":
                            saved.setdefault(name, {"prompt": tokens, "output": output})
                            if expected is None:
                                expected = output
                        if expected is not None:
                            check_parity(mode_errors, name, label, expected, output)
                        if reference is not None:
                            check_parity(reference_errors, name, label, reference[name]["output"], output)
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
        print(f"{label:>5} {mode:>7} aggregate: {total.tokens * 1000.0 / max(total.ms, 0.001):.1f} tok/s "
              f"(median {median(samples):.1f}, min {min(samples):.1f}, >=70: {passed}/{len(samples)})"
              f"{total.cycle_summary()}{ttft_summary}")
        if args.require_stable and mode in gate_labels and passed * 10 < len(samples) * 9:
            stability_errors.append(f"{label}/{mode}: {passed}/{len(samples)} at >=70 tok/s (need >=90%)")
    for label, errors, checked in (
        ("within build", mode_errors, "off" in args.modes),
        ("vs reference", reference_errors, reference is not None),
    ):
        if checked:
            print(f"Greedy token parity {label}: {'FAILED' if errors else 'OK'}", flush=True)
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
