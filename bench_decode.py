#!/usr/bin/env python3
"""Compare speculative modes on the same GPU, weights, and greedy tokens."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from chat_runner import load_tokenizer, resolve_engine
from encoding_qwen4 import Qwen4ChatEncoder


CASES = {
    "story": "Write a long short story about a robot repairing a radio in the rain.",
    "code": "Write a Python function for topological sorting with cycle detection. Include tests.",
    "repeat": "Repeat this exact sentence 24 times, each on a separate line: Fast GPUs make AI inference fly.",
}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine")
    parser.add_argument("--model-dir", default="./out_qwen4_e8")
    parser.add_argument("--tokenizer", default=".")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=["off", "ngram", "mtp", "auto"], default=["off", "ngram", "mtp", "auto"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[0], help="Exact padded prompt sizes; 0 uses the original prompts")
    parser.add_argument("--save-reference", type=Path, help="Save off-mode tokens for comparison with another build")
    parser.add_argument("--reference", type=Path, help="Require exact output token parity with a saved reference")
    args = parser.parse_args()
    if args.repeat < 1 or args.max_new_tokens < 1:
        parser.error("--repeat and --max-new-tokens must be positive")
    if any(not 0 <= n < MAX_CONTEXT for n in args.prompt_tokens):
        parser.error(f"--prompt-tokens must be in 0..{MAX_CONTEXT - 1}")
    if args.save_reference and "off" not in args.modes:
        parser.error("--save-reference requires off in --modes")

    encoder = Qwen4ChatEncoder(load_tokenizer(args.tokenizer))
    try:
        cases = {
            (context, name if context == 0 else f"{name}@{context}"): make_prompt(encoder, CASES[name], context)
            for context in args.prompt_tokens
            for name in args.cases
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

    command = [resolve_engine(args.engine), "--model-dir", args.model_dir, "--serve"]
    if not any(mode in ("mtp", "auto") for mode in args.modes):
        command.append("--no-mtp")

    totals = defaultdict(lambda: [0, 0.0])
    saved = {}
    mode_errors, reference_errors = [], []

    def check_parity(errors, name, mode, expected, output):
        if output != expected:
            idx = first_difference(expected, output)
            errors.append(f"{name}/{mode}: mismatch at generated token {idx} ({expected[idx:idx+1]} vs {output[idx:idx+1]})")

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        def request(tokens, mode, count):
            proc.stdin.write(json.dumps({"tokens": tokens, "max_new_tokens": count, "speculation": mode}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine exited before replying")
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply

        try:
            request(next(iter(cases.values())), "off", 8)
            for (context, name), tokens in cases.items():
                expected = None
                # Use off as the reference, even if it appears later in the CLI list.
                modes = sorted(args.modes, key=lambda mode: mode != "off")
                for _ in range(args.repeat):
                    for mode in modes:
                        reply = request(tokens, mode, args.max_new_tokens)
                        output = reply["generated_tokens"]
                        stats = reply["decode"]
                        count = len(output)
                        # The prefill supplies the first token, outside the decode timer.
                        decoded = max(0, count - 1)
                        speed = decoded * 1000.0 / max(stats["ms"], 0.001)
                        totals[context, mode][0] += decoded
                        totals[context, mode][1] += stats["ms"]
                        if mode == "off":
                            saved.setdefault(name, {"prompt": tokens, "output": output})
                            if expected is None:
                                expected = output
                        if expected is not None:
                            check_parity(mode_errors, name, mode, expected, output)
                        if reference is not None:
                            check_parity(reference_errors, name, mode, reference[name]["output"], output)
                        print(
                            f"{name:>10} {mode:>5}: {speed:5.1f} tok/s, {count:3} generated; "
                            f"MTP {stats['mtp_accepted']}/{stats['mtp_proposed']}, "
                            f"n-gram {stats['ngram_accepted']}/{stats['ngram_proposed']}",
                            flush=True,
                        )
        finally:
            proc.stdin.close()

    for (context, mode), (count, ms) in totals.items():
        label = str(context) if context else "short"
        print(f"{label:>5} {mode:>5} aggregate: {count * 1000.0 / max(ms, 0.001):.1f} tok/s")
    for label, errors, checked in (
        ("within build", mode_errors, "off" in args.modes),
        ("vs reference", reference_errors, reference is not None),
    ):
        if checked:
            print(f"Greedy token parity {label}: {'FAILED' if errors else 'OK'}", flush=True)
            for error in errors:
                print(f"  {error}", flush=True)
    if mode_errors or reference_errors:
        raise SystemExit(1)
    if args.save_reference:
        args.save_reference.write_text(json.dumps({"max_new_tokens": args.max_new_tokens, "cases": saved}), encoding="utf-8")


if __name__ == "__main__":
    main()
