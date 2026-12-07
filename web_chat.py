#!/usr/bin/env python3
"""Loopback-only chat for the local Qwen4 E8 JSONL engine."""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chat_runner import resolve_engine
from encoding_qwen4 import Qwen4ChatEncoder, THINK_O, THINK_C, TOOL_CALL_O

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web_chat"
CONTEXT = 512  # MAX_SEQ in qwen4_e8_engine
STOP_IDS = frozenset((248044, 248046))
RESERVES = (96, 192, 288)
DEFAULT_RESERVE = 192
MEMORY_TOKENS = 64
HISTORY_LIMIT = 32
ANSWER_LIMIT = 16_384
TEXT_LIMIT = 24_000
MAX_BODY = 512 * 1024


class ChatError(Exception):
    def __init__(self, message: str, status: int = 422, **info):
        super().__init__(message)
        self.status = status
        self.info = info


class LocalTokenizer:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(path))
        self._lock = threading.Lock()
        self.vocab_size = self._tok.get_vocab_size()

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        with self._lock:
            # The HF flag means *split* special strings when it is True.
            self._tok.encode_special_tokens = not allow_special
            return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], **kwargs) -> str:
        with self._lock:
            return self._tok.decode(ids, **kwargs)


@dataclass
class PromptPlan:
    tokens: list[int]
    max_new_tokens: int
    dropped_turns: int
    reserve: int
    rolled_tokens: int = 0
    shortened_question: bool = False
    thinking: bool = False

    def public(self) -> dict:
        return {
            "prompt_tokens": len(self.tokens), "max_new_tokens": self.max_new_tokens,
            "dropped_turns": self.dropped_turns, "reserve": self.reserve,
            "rolled_tokens": self.rolled_tokens, "shortened_question": self.shortened_question,
        }


def read_text(value, field, limit=TEXT_LIMIT):
    if not isinstance(value, str) or len(value) > limit:
        raise ChatError(f"Поле «{field}» должно содержать не больше {limit} символов.")
    # JSON can contain escaped, unpaired UTF-16 surrogates which aren't valid text.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ChatError(f"Поле «{field}» содержит некорректный символ.") from None
    return value


class Chat:
    def __init__(self, tokenizer, engine):
        self.tok = tokenizer
        self.encoder = Qwen4ChatEncoder(tokenizer)
        self.engine = engine
        self.think_open, self.think_close, self.tool_open = (
            self.tok.tokenize_segment(tag, allow_special=True)[0] for tag in (THINK_O, THINK_C, TOOL_CALL_O)
        )

    def plan(self, data: dict) -> tuple[PromptPlan, list[int]]:
        question = read_text(data.get("message"), "сообщение")
        if not question.strip():
            raise ChatError("Напиши сообщение перед отправкой.")
        memory = read_text(data.get("memory", ""), "закреплённые факты", 2000).strip()
        used_memory = len(self.tok.tokenize_segment(memory)) if memory else 0
        if used_memory > MEMORY_TOKENS:
            raise ChatError(f"В закреплённых фактах {used_memory} токенов. Оставь не больше {MEMORY_TOKENS}.")
        reserve = data.get("reserve", DEFAULT_RESERVE)
        if type(reserve) is not int or reserve not in RESERVES:
            raise ChatError("Неизвестный резерв для ответа.")
        thinking = data.get("thinking", False)
        if type(thinking) is not bool:
            raise ChatError("Некорректный режим рассуждений.")

        history = data.get("history", [])
        if not isinstance(history, list) or len(history) > HISTORY_LIMIT:
            raise ChatError(f"За один запрос можно прислать не больше {HISTORY_LIMIT} прошлых ходов.")
        pairs = []
        for pair in history:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ChatError("История должна содержать пары вопрос–ответ.")
            pairs.append([
                {"role": "user", "content": read_text(pair[0], "прошлый вопрос")},
                {"role": "assistant", "content": read_text(pair[1], "прошлый ответ")},
            ])

        prior = data.get("continue_ids", [])
        if not isinstance(prior, list) or len(prior) >= ANSWER_LIMIT or any(
            type(i) is not int or not 0 <= i < self.tok.vocab_size or i in STOP_IDS for i in prior
        ):
            raise ChatError("Некорректные токены продолжения.")

        system = "You are a helpful assistant."
        if memory:
            system += "\n\nФакты, которые нужно помнить:\n" + memory
        first = {"role": "system", "content": system}
        last = {"role": "user", "content": question}
        opts = {"add_generation_prompt": True, "reasoning_effort": "low" if thinking else "off"}
        base = self.encoder.render_tokens([first, last], **opts)
        if not prior and len(base) >= CONTEXT:
            raise ChatError(
                f"Даже без истории запрос занимает {len(base)} из {CONTEXT} токенов. Сократи его, чтобы осталось место для ответа.",
                prompt_tokens=len(base),
            )

        # Prefer the original assistant IDs. When giving them back would leave
        # room for only a tiny fragment, keep their tail and reset positions.
        suffix = prior
        rolled_tokens = 0
        shortened_question = False
        if prior and CONTEXT - len(base) - len(prior) < 32:
            tail_budget = CONTEXT - reserve - len(base)
            min_tail = min(48, len(prior))
            if tail_budget < min_tail:
                segments = self.encoder.encode([first, last], **opts)
                parts = [(s.tag, self.tok.tokenize_segment(s.text, allow_special=s.allow_special)) for s in segments]
                limit = CONTEXT - reserve - min_tail - sum(len(ids) for tag, ids in parts if tag != "user/content")
                marker = self.tok.tokenize_segment("\n[…]\n")
                if limit <= len(marker):
                    raise ChatError("Не хватает места для продолжения. Уменьши резерв или закреплённые факты.")
                base = []
                for tag, ids in parts:
                    if tag == "user/content":
                        left = (limit - len(marker) + 1) // 2
                        right = limit - len(marker) - left
                        ids = ids[:left] + marker + (ids[-right:] if right else [])
                    base.extend(ids)
                shortened_question = True
                tail_budget = CONTEXT - reserve - len(base)
            suffix = prior[-tail_budget:]
            rolled_tokens = len(prior) - len(suffix)
            if thinking and self.think_close in prior[:rolled_tokens] and self.think_close not in suffix:
                # Still continue in the answer region, even if the original
                # close marker doesn't fit in the retained tail.
                suffix = [self.think_close, *suffix[1:]]
                rolled_tokens += 1

        prompt = base + suffix
        cutoff = len(pairs)
        effective_reserve = min(reserve, CONTEXT - len(prompt))
        if not shortened_question:
            # Add the newest complete pairs first. Never drop only half a turn
            # or skip over a newer turn to squeeze an earlier one in.
            messages = [last]
            for pair in reversed(pairs):
                messages[0:0] = pair
                candidate = self.encoder.render_tokens([first, *messages], **opts) + suffix
                if len(candidate) + effective_reserve > CONTEXT:
                    break
                prompt = candidate
                cutoff -= 1
        budget = min(CONTEXT - len(prompt), ANSWER_LIMIT - len(prior))
        return PromptPlan(prompt, budget, cutoff, reserve, rolled_tokens, shortened_question, thinking), prior

    def _reply_parts(self, ids: list[int], thinking: bool) -> tuple[str, str, bool]:
        # Thinking mode already prefills <think>. Only actual control IDs,
        # never the spelling of a tag in the decoded text, delimit the blocks.
        explicit_open = bool(ids and ids[0] == self.think_open)
        reasoning = ""
        start = 0
        if thinking or explicit_open:
            begin = int(explicit_open)
            try:
                close = ids.index(self.think_close, begin)
            except ValueError:
                return "", self.tok.decode(ids[begin:]), True
            reasoning = self.tok.decode(ids[begin:close])
            start = close + 1
        # There are no tools in this chat. Keep the visible prefix even when a
        # reply ends inside a structured control block, and never run that block.
        end = next((i for i in range(start, len(ids)) if ids[i] == self.tool_open), len(ids))
        return self.tok.decode(ids[start:end]), reasoning, False

    def generate(self, data: dict, on_update=None) -> dict:
        plan, prior = self.plan(data)
        kv_host = data.get("kv_host", False)
        if type(kv_host) is not bool:
            raise ChatError("Некорректное размещение KV-кэша.")
        streamed = []
        previous = {"answer": "", "reasoning": ""}

        def valid_ids(ids, limit):
            return isinstance(ids, list) and 0 < len(ids) <= limit and all(
                type(i) is int and 0 <= i < self.tok.vocab_size for i in ids
            )

        def on_tokens(ids):
            if not valid_ids(ids, plan.max_new_tokens - len(streamed)) or (
                streamed and streamed[-1] in STOP_IDS
            ) or any(i in STOP_IDS for i in ids[:-1]):
                raise ValueError("Invalid committed token chunk")
            streamed.extend(ids)
            visible = streamed[:-1] if streamed[-1] in STOP_IDS else streamed
            answer, reasoning, open_think = self._reply_parts(prior + visible, plan.thinking)
            event = {"event": "update", "generated_tokens": len(streamed), "thinking_open": open_think}
            for key, text in (("answer", answer), ("reasoning", reasoning)):
                # A byte-level token can end mid-UTF-8. Wait for a whole
                # character before painting it; the final decode is lossless.
                text = text.rstrip("\ufffd") if key == "answer" or open_think else text
                old = previous[key]
                if text != old:
                    if text.startswith(old):
                        event[key + "_delta"] = text[len(old):]
                    else:
                        event[key] = text
                    previous[key] = text
            on_update(event)

        reply = self.engine.generate(plan.tokens, plan.max_new_tokens, kv_host=kv_host,
                                     on_tokens=on_tokens if on_update is not None else None)
        generated = reply.get("generated_tokens")
        if not valid_ids(generated, plan.max_new_tokens) or (streamed and streamed != generated):
            raise ChatError("Движок вернул некорректный ответ.", 502)
        stop = next((pos for pos, i in enumerate(generated) if i in STOP_IDS), len(generated))
        answer_ids = prior + generated[:stop]
        answer, reasoning, open_think = self._reply_parts(answer_ids, plan.thinking)
        if stop < len(generated):
            finish = "stop"
        elif len(answer_ids) >= ANSWER_LIMIT:
            finish = "answer_limit"
        elif len(plan.tokens) + len(generated) == CONTEXT:
            finish = "context"
        else:
            finish = "length"
        decode = reply.get("decode") or {}
        ms = decode.get("ms", 0)
        return {
            "answer": answer, "answer_ids": answer_ids if finish in ("context", "length") else [],
            "reasoning": reasoning, "thinking": plan.thinking, "thinking_open": open_think,
            "finish": finish, "generated_tokens": len(generated), "elapsed_ms": reply.get("elapsed_ms"),
            # Same definition as bench_decode.py: omit prefill and its first token.
            "decode_tps": (len(generated) - 1) * 1000 / ms if ms > 0 and len(generated) > 1 else None,
            "plan": plan.public(),
        }


def another_engine(executable: Path) -> bool:
    def matches(name):
        name = name.lower()
        return name == executable.name.lower() or name.startswith("qwen4_e8_engine")

    try:
        if os.name == "nt":
            output = subprocess.check_output(
                [str(Path(os.environ["SystemRoot"]) / "System32" / "tasklist.exe"), "/FO", "CSV", "/NH"],
                text=True, errors="replace", timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            return any(row and matches(row[0]) for row in csv.reader(output.splitlines()))
        output = subprocess.check_output(["ps", "-A", "-o", "comm="], text=True, timeout=5)
        return any(matches(Path(line.strip()).name) for line in output.splitlines())
    except (OSError, KeyError, subprocess.SubprocessError) as exc:
        raise ChatError("Не удалось проверить, свободна ли видеокарта. Движок не запущен.", 503) from exc


class Engine:
    def __init__(self, executable: Path, model_dir: Path):
        self.executable = executable
        self.command = [str(executable), "--model-dir", str(model_dir), "--serve"]
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.replies: queue.Queue | None = None
        self.reader: threading.Thread | None = None
        self.phase = None
        self.kv_host: bool | None = None

    def status(self) -> str:
        if self.phase:
            return self.phase
        proc = self.proc
        if proc is not None and proc.poll() is None:
            return "ready"
        return "external" if another_engine(self.executable) else "idle"

    @staticmethod
    def _read_replies(stdout, replies):
        try:
            for line in stdout:
                replies.put(line)
        finally:
            replies.put(None)

    def _stop(self):
        proc, reader = self.proc, self.reader
        if proc is None:
            return
        self.proc = self.replies = self.reader = None
        self.kv_host = None
        try:
            proc.stdin.close()  # EOF lets the engine release VRAM normally.
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()  # Only the child started by this web server.
            proc.wait()
        if reader:
            reader.join()
        proc.stdout.close()

    def generate(self, tokens: list[int], max_new_tokens: int, *, kv_host=False, on_tokens=None) -> dict:
        if not self.lock.acquire(blocking=False):
            raise ChatError("Qwen уже выполняет запрос. Дождись ответа и попробуй ещё раз.", 409)
        try:
            self.phase = "running" if self.proc is not None and self.proc.poll() is None else "loading"
            if self.phase == "loading":
                self._stop()
                if another_engine(self.executable):
                    raise ChatError("Видеокарта уже занята движком Qwen. Если открыт терминальный чат, введи в нём exit, затем отправь сообщение снова.", 409)
                command = self.command + (["--kv-host"] if kv_host else [])
                self.proc = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT,
                    text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                self.kv_host = kv_host
                self.replies = queue.Queue()
                self.reader = threading.Thread(target=self._read_replies, args=(self.proc.stdout, self.replies), daemon=True)
                self.reader.start()
            elif self.kv_host != kv_host:
                raise ChatError("Сначала выгрузи модель, чтобы сменить размещение KV-кэша.", 409)
            request = {"tokens": tokens, "max_new_tokens": max_new_tokens, "speculation": "auto", "mtp_depth": 1}
            if on_tokens is not None:
                request["stream"] = True
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.replies.get(timeout=180)
                reply = json.loads(line) if line else None
                if not isinstance(reply, dict) or "error" in reply:
                    if isinstance(reply, dict):
                        print(f"[web chat] Engine error: {reply['error']}", file=sys.stderr)
                    raise ValueError("Invalid engine reply")
                if reply.get("event") == "tokens" and on_tokens is not None:
                    self.phase = "running"
                    on_tokens(reply.get("tokens"))
                    continue
                if kv_host and reply.get("kv_location") != "host":
                    self._stop()
                    raise ChatError("Эта сборка движка не подтвердила режим KV в ОЗУ. Отключи его или обнови движок.", 502)
                return reply
        except (OSError, ValueError, queue.Empty) as exc:
            self._stop()
            if kv_host:
                raise ChatError("Движок в режиме KV в ОЗУ не ответил. Отключи этот режим; подробности — в окне запуска веб-чата.", 502) from exc
            raise ChatError("Движок не ответил. Попробуй снова; подробности — в окне запуска веб-чата.", 502) from exc
        finally:
            self.phase = None
            self.lock.release()

    def unload(self, *, wait=False):
        if not self.lock.acquire(blocking=wait):
            raise ChatError("Дождись завершения ответа, чтобы выгрузить модель.", 409)
        try:
            self.phase = "unloading"
            self._stop()
        finally:
            self.phase = None
            self.lock.release()


class ChatHandler(BaseHTTPRequestHandler):
    static = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        "/markdown.js": ("markdown.js", "text/javascript; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/icon.svg": ("icon.svg", "image/svg+xml"),
    }

    def log_message(self, *args):
        pass

    def _headers(self, status: int, content_type: str, length: int | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        else:
            self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()

    def _send(self, status: int, body: bytes, content_type: str):
        try:
            self._headers(status, content_type, len(body))
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # The browser may have navigated away during generation.

    def _json(self, status: int, value: dict):
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _stream_chat(self, chat: Chat, data: dict):
        started = False
        connected = True

        def send(event):
            nonlocal started, connected
            if not connected:
                return
            try:
                if not started:
                    started = True
                    self.close_connection = True
                    self._headers(HTTPStatus.OK, "application/x-ndjson; charset=utf-8")
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Drain to the terminal record so the next engine request is
                # still synchronized even if the browser closes this tab.
                connected = False

        try:
            reply = chat.generate(data, on_update=send)
        except ChatError as exc:
            if not started:
                raise
            send({"event": "error", "error": str(exc), **exc.info})
        else:
            send({"event": "done", "reply": reply})

    def _check_local(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise ChatError("Недопустимый адрес сервера.", 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            raise ChatError("Запросы с другого сайта запрещены.", 403)

    def do_GET(self):
        try:
            self._check_local()
            if self.path == "/api/status":
                engine = self.server.chat.engine
                self._json(200, {"state": engine.status(), "context": CONTEXT, "kv_host": engine.kv_host})
            elif self.path in self.static:
                name, mime = self.static[self.path]
                self._send(200, (ASSETS / name).read_bytes(), mime)
            else:
                raise ChatError("Страница не найдена.", 404)
        except ChatError as exc:
            self._json(exc.status, {"error": str(exc), **exc.info})

    def do_POST(self):
        try:
            self._check_local()
            if self.path not in ("/api/plan", "/api/chat", "/api/chat/stream", "/api/unload"):
                raise ChatError("Страница не найдена.", 404)
            if self.headers.get_content_type() != "application/json":
                raise ChatError("Ожидается запрос JSON.", 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ChatError("Некорректный размер запроса.", 400) from None
            if not 0 < length <= MAX_BODY:
                raise ChatError("Запрос слишком большой. Сократи сообщение или начни новый чат.", 413)
            try:
                data = json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                raise ChatError("Некорректный запрос JSON.", 400) from None
            if not isinstance(data, dict):
                raise ChatError("Ожидается объект JSON.", 400)
            chat = self.server.chat
            if self.path == "/api/unload":
                chat.engine.unload()
                value = {"state": chat.engine.status()}
            elif self.path == "/api/plan":
                plan, _ = chat.plan(data)
                value = plan.public()
            elif self.path == "/api/chat/stream":
                self._stream_chat(chat, data)
                return
            else:
                value = chat.generate(data)
            self._json(HTTPStatus.OK, value)
        except ChatError as exc:
            self._json(exc.status, {"error": str(exc), **exc.info})


def serve(chat: Chat, port: int):
    with ThreadingHTTPServer(("127.0.0.1", port), ChatHandler) as server:
        server.chat = chat
        print(f"Qwen4 local chat: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            chat.engine.unload(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--engine", help="Path to the qwen4_e8_engine binary")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "out_qwen4_e8")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer.json", help="Local tokenizer.json or its directory")
    args = parser.parse_args()
    binary = Path(resolve_engine(args.engine)).resolve()
    weights = args.model_dir.resolve()
    tokenizer = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    for path in (binary, weights / "qwen4_e8.index.json", tokenizer):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    serve(Chat(LocalTokenizer(tokenizer), Engine(binary, weights)), args.port)


if __name__ == "__main__":
    main()
