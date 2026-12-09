#!/usr/bin/env python3
"""
Чат-раннер для Qwen4-35B-A3B (E8 + Engram) на базе encoding_qwen4.py и qwen4_e8_engine.exe.
Поддерживает:
  - Официальный чат-протокол Qwen4ChatEncoder (encoding_qwen4.py)
  - Интерактивный чат или одиночный --prompt
  - Сбор реальной калибровки AWQ через --dump-awq-calib <awq_calib.json>
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from encoding_qwen4 import Qwen4ChatEncoder, parse_assistant_response_ids


DEFAULT_CHAT_SPECULATION = "adaptive"
CHAT_SPECULATION_MODES = ("adaptive", "auto", "off", "ngram", "mtp")
FAST_CHAT_KERNELS = {
    "QWEN4_Q8_TILED": "all",
    "QWEN4_E8_FAST": "all",
    "QWEN4_Q8_DN_PACK": "1",
    "QWEN4_E8_DOWN_TILE": "1",
    "QWEN4_Q8_PACK": "all",
    "QWEN4_E8_GATE_UP_TILE": "1",
    "QWEN4_E8_FUSE_DOWN_FWHT": "1",
}


def chat_engine_env():
    """Default GPU chat preset; explicit environment settings take precedence."""
    return {**FAST_CHAT_KERNELS, **os.environ}


class HFTokenizerAdapter:
    """Адаптер HuggingFace AutoTokenizer / tokenizers под TokenizerProtocol из encoding_qwen4.py."""

    def __init__(self, tok):
        self.tok = tok

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        res = self.tok.encode(text, add_special_tokens=allow_special)
        return list(res.ids) if hasattr(res, "ids") else list(res)

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.tok.decode(token_ids, **kwargs)


def load_tokenizer(tokenizer_path: str):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        return HFTokenizerAdapter(tok)
    except Exception:
        tok_json = Path(tokenizer_path) / "tokenizer.json"
        if tok_json.exists():
            from tokenizers import Tokenizer
            return HFTokenizerAdapter(Tokenizer.from_file(str(tok_json)))
        raise


def resolve_engine(user_path: Optional[str]) -> str:
    if user_path:
        return user_path
    root = Path(__file__).resolve().parent
    candidates = [
        root / "qwen4_e8_engine" / "target" / "release" / "qwen4_e8_engine.exe",
        root / "qwen4_e8_engine.exe",
        root / "qwen4_e8_engine" / "target" / "release" / "qwen4_e8_engine",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(candidates[0])


def main():
    parser = argparse.ArgumentParser(description="Qwen4 E8 Chat Runner & AWQ Calibrator")
    parser.add_argument("--model-dir", default="./out_qwen4_e8", help="Directory with qwen4_e8.bin")
    parser.add_argument("--tokenizer", default=".", help="Tokenizer dir or HF repo_id")
    parser.add_argument("--engine", default=None, help="Path to qwen4_e8_engine binary")
    parser.add_argument("--system", default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--prompt", default=None, help="Single prompt (if omitted, runs interactive chat)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-seq", type=int, help="Engine window, including the answer (default: 512)")
    parser.add_argument("--reasoning", choices=["xhigh", "high", "low", "off"], default="off")
    parser.add_argument("--speculation", choices=CHAT_SPECULATION_MODES, default=DEFAULT_CHAT_SPECULATION,
                        help="Draft policy (default: %(default)s)")
    parser.add_argument("--dump-awq-calib", default=None, help="Path to save real AWQ act_rms JSON")
    parser.add_argument("--render-only", action="store_true", help="Only render chat template string/tokens")
    args = parser.parse_args()
    if args.max_seq is not None and (args.dump_awq_calib or args.render_only):
        parser.error("--max-seq is only for chat generation")

    if args.render_only:
        # Тест рендера чат-шаблона без загрузки токенайзера/движка
        class DummyTok:
            def tokenize_segment(self, text: str, *, allow_special: bool = False):
                return [ord(c) for c in text]
            def decode(self, ids, **kwargs):
                return "".join(chr(i) for i in ids)

        enc = Qwen4ChatEncoder(DummyTok())
        msgs = [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt or "Привет! Расскажи о себе."},
        ]
        rendered = enc.render_string(msgs, add_generation_prompt=True, reasoning_effort=args.reasoning)
        print(rendered)
        return

    tok = load_tokenizer(args.tokenizer)
    enc = Qwen4ChatEncoder(tok)

    engine_bin = resolve_engine(args.engine)
    cmd = [engine_bin, "--model-dir", args.model_dir, "--serve"]
    if args.max_seq is not None:
        cmd[1:1] = ["--max-seq", str(args.max_seq)]
    if args.speculation in ("off", "ngram"):
        cmd.append("--no-mtp")
    if args.dump_awq_calib:
        cmd.extend(["--dump-awq-calib", args.dump_awq_calib])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=None if args.dump_awq_calib else chat_engine_env(),
    )

    history = [{"role": "system", "content": args.system}]

    def ask(user_text: str):
        history.append({"role": "user", "content": user_text})
        prompt_ids = enc.render_tokens(
            history,
            add_generation_prompt=True,
            reasoning_effort=args.reasoning,
        )
        req = json.dumps({"tokens": prompt_ids, "max_new_tokens": args.max_new_tokens, "speculation": args.speculation})
        proc.stdin.write(req + "\n")
        proc.stdin.flush()

        resp_line = proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("Engine exited unexpectedly")
        resp = json.loads(resp_line)
        if "error" in resp:
            history.pop()
            print(f"Engine: {resp['error']}", file=sys.stderr)
            return
        gen_ids = resp["generated_tokens"]
        parsed = parse_assistant_response_ids(gen_ids, tok)
        reply = parsed.get("content", "")
        history.append({"role": "assistant", "content": reply})

        decode = resp.get("decode")
        tokens, ms, label = (max(0, len(gen_ids) - 1), decode["ms"], "decode") if decode else (len(gen_ids), resp["elapsed_ms"], "total")
        tok_s = tokens / max(ms / 1000.0, 1e-6)
        print(f"\nAssistant ({len(gen_ids)} tok, {tok_s:.1f} tok/s {label}):\n{reply}\n")

    try:
        if args.prompt:
            ask(args.prompt)
        else:
            print("Qwen4-E8 Interactive Chat (type 'exit' to quit)")
            while True:
                user_text = input("You: ").strip()
                if user_text.lower() in ("exit", "quit"):
                    break
                if user_text:
                    ask(user_text)
    finally:
        proc.stdin.close()
        proc.wait()


if __name__ == "__main__":
    main()
