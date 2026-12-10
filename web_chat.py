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
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chat_runner import CHAT_SPECULATION_MODES, DEFAULT_CHAT_SPECULATION, chat_engine_env, resolve_engine
from chat_tools import RISKY_TOOLS, TOOLS_SCHEMA, execute_tool
from encoding_qwen4 import Qwen4ChatEncoder, THINK_O, THINK_C, TOOL_CALL_O, parse_assistant_response_ids

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web_chat"
CONTEXT = 512  # Default and legacy JSONL fallback.
DENSE_MAX_CONTEXT = 2048
QSA_DEFAULT_CONTEXT = 32768
QSA_MAX_CONTEXT = 1048576
STOP_IDS = frozenset((248044, 248046))
RESERVES = (96, 192, 288)
DEFAULT_RESERVE = 192
REASONING_EFFORTS = ("off", "low", "high", "xhigh")
MEMORY_TOKENS = 1024
HISTORY_LIMIT = 32
ANSWER_LIMIT = 65_536
MAX_TOOL_ROUNDS = 8
TEXT_LIMIT = 24_000
MAX_BODY = 512 * 1024

_APPROVAL_LOCK = threading.Lock()
_PENDING_APPROVALS: dict[str, list] = {}  # id -> [threading.Event, bool]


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
    context: int
    dropped_turns: int
    reserve: int
    rolled_tokens: int = 0
    shortened_question: bool = False
    thinking: bool = False
    reasoning_effort: str = "off"

    def public(self) -> dict:
        return {
            "prompt_tokens": len(self.tokens), "max_new_tokens": self.max_new_tokens, "context": self.context,
            "dropped_turns": self.dropped_turns, "reserve": self.reserve,
            "rolled_tokens": self.rolled_tokens, "shortened_question": self.shortened_question,
            "reasoning_effort": self.reasoning_effort,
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

    @property
    def text_limit(self):
        return max(TEXT_LIMIT, self.engine.context * 8)

    @property
    def body_limit(self):
        return max(MAX_BODY, self.engine.context * 16)

    def plan(self, data: dict) -> tuple[PromptPlan, list[int]]:
        context = self.engine.context
        question = read_text(data.get("message"), "сообщение", self.text_limit)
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
        raw_effort = data.get("reasoning_effort")
        if raw_effort is not None:
            if not isinstance(raw_effort, str) or raw_effort not in REASONING_EFFORTS:
                raise ChatError("Некорректная степень рассуждений.")
            effort = raw_effort
            thinking = effort != "off"
        else:
            effort = "low" if thinking else "off"

        history = data.get("history", [])
        if not isinstance(history, list) or len(history) > HISTORY_LIMIT:
            raise ChatError(f"За один запрос можно прислать не больше {HISTORY_LIMIT} прошлых ходов.")
        pairs = []
        for pair in history:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ChatError("История должна содержать пары вопрос–ответ.")
            pairs.append([
                {"role": "user", "content": read_text(pair[0], "прошлый вопрос", self.text_limit)},
                {"role": "assistant", "content": read_text(pair[1], "прошлый ответ", self.text_limit)},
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
        use_tools = bool(data.get("tools", False))
        if use_tools and context <= DENSE_MAX_CONTEXT:
            raise ChatError("Инструменты требуют окно контекста 32k или больше. Переключи окно в боковой панели.")
        extra_msgs = data.get("_extra_messages") or []
        opts = {"add_generation_prompt": True, "reasoning_effort": effort}
        if use_tools:
            opts["tools"] = TOOLS_SCHEMA
        base = self.encoder.render_tokens([first, last, *extra_msgs], **opts)
        if not prior and len(base) >= context:
            raise ChatError(
                f"Даже без истории запрос занимает {len(base)} из {context} токенов. Сократи его, чтобы осталось место для ответа.",
                prompt_tokens=len(base),
            )

        # Prefer the original assistant IDs. When giving them back would leave
        # room for only a tiny fragment, keep their tail and reset positions.
        suffix = prior
        rolled_tokens = 0
        shortened_question = False
        if prior and context - len(base) - len(prior) < 32:
            tail_budget = context - reserve - len(base)
            min_tail = min(48, len(prior))
            if tail_budget < min_tail:
                segments = self.encoder.encode([first, last], **opts)
                parts = [(s.tag, self.tok.tokenize_segment(s.text, allow_special=s.allow_special)) for s in segments]
                limit = context - reserve - min_tail - sum(len(ids) for tag, ids in parts if tag != "user/content")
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
                tail_budget = context - reserve - len(base)
            suffix = prior[-tail_budget:]
            rolled_tokens = len(prior) - len(suffix)
            if thinking and self.think_close in prior[:rolled_tokens] and self.think_close not in suffix:
                # Still continue in the answer region, even if the original
                # close marker doesn't fit in the retained tail.
                suffix = [self.think_close, *suffix[1:]]
                rolled_tokens += 1

        prompt = base + suffix
        cutoff = len(pairs)
        effective_reserve = min(reserve, context - len(prompt))
        if not shortened_question:
            # Add the newest complete pairs first. Never drop only half a turn
            # or skip over a newer turn to squeeze an earlier one in.
            messages = [last, *extra_msgs]
            for pair in reversed(pairs):
                messages[0:0] = pair
                candidate = self.encoder.render_tokens([first, *messages], **opts) + suffix
                if len(candidate) + effective_reserve > context:
                    break
                prompt = candidate
                cutoff -= 1
        budget = min(context - len(prompt), ANSWER_LIMIT - len(prior))
        return PromptPlan(prompt, budget, context, cutoff, reserve, rolled_tokens, shortened_question, thinking, effort), prior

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

    def generate(self, data: dict, on_update=None, approval_fn=None) -> dict:
        use_tools = bool(data.get("tools", False))
        auto_approve = bool(data.get("auto_approve", False))
        if not use_tools:
            return self._generate_once(data, on_update=on_update)

        extra_messages: list[dict] = []
        tool_events: list[dict] = []
        total_generated = 0
        total_elapsed = 0.0
        last_reply = None

        for round_idx in range(MAX_TOOL_ROUNDS):
            round_data = {**data, "_extra_messages": extra_messages}
            last_reply = self._generate_once(round_data, on_update=on_update, parse_tools=True)
            total_generated += last_reply.get("generated_tokens", 0)
            total_elapsed += float(last_reply.get("elapsed_ms") or 0.0)
            calls = last_reply.pop("_tool_calls", [])
            if not calls:
                break

            assistant_msg = {"role": "assistant", "content": last_reply.get("answer") or "", "tool_calls": calls}
            if last_reply.get("reasoning"):
                assistant_msg["reasoning_content"] = last_reply["reasoning"]
            extra_messages.append(assistant_msg)

            for tc in calls:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except ValueError:
                        args = {}
                else:
                    args = raw_args if isinstance(raw_args, dict) else {}

                is_risky = name in RISKY_TOOLS
                if on_update is not None:
                    on_update({"event": "tool_call", "round": round_idx, "name": name, "arguments": args, "risky": is_risky})

                approved = True
                if is_risky and not auto_approve:
                    approved = approval_fn(name, args) if approval_fn is not None else False

                result = execute_tool(name, args, workspace=ROOT) if approved else "User declined tool execution."
                tool_events.append({"name": name, "arguments": args, "approved": approved, "result": result[:2000]})
                if on_update is not None:
                    on_update({"event": "tool_result", "round": round_idx, "name": name, "approved": approved, "result": result[:1500]})
                extra_messages.append({"role": "tool", "name": name, "content": result})

            if on_update is not None:
                on_update({"event": "round_reset"})

        assert last_reply is not None
        last_reply["tool_events"] = tool_events
        last_reply["generated_tokens"] = total_generated
        if total_elapsed > 0:
            last_reply["elapsed_ms"] = total_elapsed
        return last_reply

    def _generate_once(self, data: dict, on_update=None, *, parse_tools: bool = False) -> dict:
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
        tool_calls = []
        if parse_tools and not open_think:
            try:
                parsed = parse_assistant_response_ids(answer_ids, self.tok)
                tool_calls = parsed.get("tool_calls") or []
                if parsed.get("content") is not None:
                    answer = parsed["content"]
            except ValueError:
                pass
        if stop < len(generated):
            finish = "stop"
        elif len(answer_ids) >= ANSWER_LIMIT:
            finish = "answer_limit"
        elif len(plan.tokens) + len(generated) == plan.context:
            finish = "context"
        else:
            finish = "length"
        decode = reply.get("decode") or {}
        ms = decode.get("ms", 0)
        res = {
            "answer": answer, "answer_ids": answer_ids if finish in ("context", "length") and not tool_calls else [],
            "reasoning": reasoning, "thinking": plan.thinking, "reasoning_effort": plan.reasoning_effort, "thinking_open": open_think,
            "finish": finish, "generated_tokens": len(generated), "elapsed_ms": reply.get("elapsed_ms"),
            # Same definition as bench_decode.py: omit prefill and its first token.
            "decode_tps": (len(generated) - 1) * 1000 / ms if ms > 0 and len(generated) > 1 else None,
            "plan": plan.public(),
        }
        if parse_tools:
            res["_tool_calls"] = tool_calls
        return res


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


def discover_models(current: Path | None) -> list[dict]:
    found = []
    seen = set()
    candidates = ([current] if current is not None else []) + sorted(ROOT.glob("out_qwen4_e8*"))
    for p in candidates:
        if p is None:
            continue
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not (rp / "qwen4_e8.index.json").is_file():
            continue
        seen.add(rp)
        label = "Uncensored (E8)" if "uncensored" in rp.name.lower() else ("AWQ (E8)" if "awq" in rp.name.lower() else "Base (E8)")
        found.append({"id": rp.name, "label": f"{label} · {rp.name}", "path": rp})
    return found


class Engine:
    def __init__(self, executable: Path, model_dir: Path, *, speculation=DEFAULT_CHAT_SPECULATION,
                 max_seq=None, qsa=False, ram_budget_mb=None):
        self.executable = executable
        self.speculation = speculation
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.replies: queue.Queue | None = None
        self.reader: threading.Thread | None = None
        self.phase = None
        self.kv_host: bool | None = None
        self._apply_config(model_dir, max_seq=max_seq, qsa=qsa, ram_budget_mb=ram_budget_mb)

    def _apply_config(self, model_dir: Path, *, max_seq=None, qsa=False, ram_budget_mb=None):
        low, high = (DENSE_MAX_CONTEXT + 1, QSA_MAX_CONTEXT) if qsa else (1, DENSE_MAX_CONTEXT)
        context = (QSA_DEFAULT_CONTEXT if qsa else CONTEXT) if max_seq is None else max_seq
        if not low <= context <= high:
            raise ValueError(f"--max-seq must be in {low}..={high}" + ("; use --qsa above 2048" if not qsa else ""))
        if ram_budget_mb is not None and (not qsa or ram_budget_mb <= 0):
            raise ValueError("--ram-budget-mb needs --qsa and a positive MiB count")
        self.model_dir = model_dir
        self.model_name = model_dir.name
        self.context = context
        self.qsa = qsa
        self.ram_budget_mb = ram_budget_mb
        self.kv_host_available = self.context <= CONTEXT
        self.command = [str(self.executable), "--model-dir", str(model_dir), "--serve"]
        if self.context != CONTEXT:
            self.command += ["--max-seq", str(self.context)]
        if qsa:
            self.command += ["--qsa"]
        if ram_budget_mb is not None:
            self.command += ["--ram-budget-mb", str(ram_budget_mb)]

    def configure(self, *, model_dir: Path | None = None, context: int | None = None):
        if not self.lock.acquire(blocking=False):
            raise ChatError("Дождись завершения ответа, чтобы изменить настройки движка.", 409)
        try:
            self.phase = "unloading"
            self._stop()
            new_model = model_dir if model_dir is not None else self.model_dir
            new_ctx = context if context is not None else self.context
            new_qsa = new_ctx > DENSE_MAX_CONTEXT
            new_budget = (self.ram_budget_mb or 4096) if new_qsa else None
            self._apply_config(new_model, max_seq=new_ctx, qsa=new_qsa, ram_budget_mb=new_budget)
        except ValueError as exc:
            raise ChatError(str(exc), 422) from exc
        finally:
            self.phase = None
            self.lock.release()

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

    def _confirm_context(self, reply):
        actual = reply.get("max_seq", CONTEXT)
        if type(actual) is not int or actual != self.context:
            self._stop()
            raise ChatError(f"Движок не подтвердил окно в {self.context} токенов. Проверь выбранный бинарник и параметры запуска.", 502)

    def generate(self, tokens: list[int], max_new_tokens: int, *, kv_host=False, on_tokens=None) -> dict:
        if kv_host and not self.kv_host_available:
            raise ChatError("Режим FP32 KV в ОЗУ недоступен для расширенного окна.")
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
                    env=chat_engine_env(),
                )
                self.kv_host = kv_host
                self.replies = queue.Queue()
                self.reader = threading.Thread(target=self._read_replies, args=(self.proc.stdout, self.replies), daemon=True)
                self.reader.start()
            elif self.kv_host != kv_host:
                raise ChatError("Сначала выгрузи модель, чтобы сменить размещение KV-кэша.", 409)
            request = {"tokens": tokens, "max_new_tokens": max_new_tokens, "speculation": self.speculation}
            if on_tokens is not None:
                request["stream"] = True
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            first = True
            # QSA prefill can take minutes before the first token is emitted.
            first_timeout = max(180, 60 + len(tokens) / 16) if self.qsa else 180
            while True:
                line = self.replies.get(timeout=first_timeout if first else 180)
                reply = json.loads(line) if line else None
                if not isinstance(reply, dict) or "error" in reply:
                    if isinstance(reply, dict):
                        print(f"[web chat] Engine error: {reply['error']}", file=sys.stderr)
                        if self.qsa and isinstance(reply["error"], str) and reply["error"].startswith("QSA "):
                            raise ChatError(reply["error"])
                    raise ValueError("Invalid engine reply")
                if first or reply.get("event") != "tokens" or "max_seq" in reply:
                    # An expanded stream must confirm the window before any
                    # tokens reach the browser, and again in the final reply.
                    self._confirm_context(reply)
                first = False
                if reply.get("event") == "tokens" and on_tokens is not None:
                    self.phase = "running"
                    on_tokens(reply.get("tokens"))
                    continue
                if kv_host and reply.get("kv_location") != "host":
                    self._stop()
                    raise ChatError("Эта сборка движка не подтвердила режим KV в ОЗУ. Отключи его или обнови движок.", 502)
                backend = "qsa" if self.qsa else "paged_kv" if self.context > CONTEXT else None
                details = reply.get(backend) if backend else None
                if backend and (reply.get("kv_location") != "gpu+host" or not isinstance(details, dict)
                                or details.get("max_seq") != self.context):
                    self._stop()
                    raise ChatError("Движок не подтвердил выбранный режим расширенного KV-кэша.", 502)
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

        def approval_fn(name, args):
            aid = uuid.uuid4().hex[:12]
            ev = threading.Event()
            entry = [ev, False]
            with _APPROVAL_LOCK:
                _PENDING_APPROVALS[aid] = entry
            send({"event": "tool_approval", "approval_id": aid, "name": name, "arguments": args})
            ev.wait(timeout=300)
            with _APPROVAL_LOCK:
                _PENDING_APPROVALS.pop(aid, None)
            return bool(entry[1])

        try:
            reply = chat.generate(data, on_update=send, approval_fn=approval_fn)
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
                chat = self.server.chat
                engine = chat.engine
                models = [{"id": m["id"], "label": m["label"]} for m in discover_models(getattr(engine, "model_dir", None))]
                self._json(200, {"state": engine.status(), "context": engine.context, "kv_host": engine.kv_host,
                                 "kv_host_available": engine.kv_host_available, "qsa": engine.qsa,
                                 "model": getattr(engine, "model_name", ""), "models": models,
                                 "text_limit": chat.text_limit, "body_limit": chat.body_limit})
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
            if self.path not in ("/api/plan", "/api/chat", "/api/chat/stream", "/api/unload", "/api/configure", "/api/tool_approve"):
                raise ChatError("Страница не найдена.", 404)
            if self.headers.get_content_type() != "application/json":
                raise ChatError("Ожидается запрос JSON.", 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ChatError("Некорректный размер запроса.", 400) from None
            chat = self.server.chat
            if not 0 < length <= chat.body_limit:
                raise ChatError("Запрос слишком большой. Сократи сообщение или начни новый чат.", 413)
            try:
                data = json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                raise ChatError("Некорректный запрос JSON.", 400) from None
            if not isinstance(data, dict):
                raise ChatError("Ожидается объект JSON.", 400)
            if self.path == "/api/unload":
                chat.engine.unload()
                value = {"state": chat.engine.status()}
            elif self.path == "/api/configure":
                new_model = None
                if "model" in data:
                    models = {m["id"]: m["path"] for m in discover_models(chat.engine.model_dir)}
                    if data["model"] not in models:
                        raise ChatError("Указанная модель не найдена.", 422)
                    new_model = models[data["model"]]
                new_ctx = None
                if "context" in data:
                    c = data["context"]
                    if type(c) is not int or c not in (512, 2048, 32768, 131072, 524288, 1048576):
                        raise ChatError("Неподдерживаемый размер контекста.", 422)
                    new_ctx = c
                chat.engine.configure(model_dir=new_model, context=new_ctx)
                value = {"state": chat.engine.status(), "context": chat.engine.context, "qsa": chat.engine.qsa, "model": chat.engine.model_name}
            elif self.path == "/api/tool_approve":
                aid = data.get("approval_id")
                approved = bool(data.get("approved", False))
                with _APPROVAL_LOCK:
                    entry = _PENDING_APPROVALS.get(aid)
                    if entry is None:
                        raise ChatError("Запрос подтверждения не найден или уже истёк.", 404)
                    entry[1] = approved
                    entry[0].set()
                value = {"ok": True, "approved": approved}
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
    parser.add_argument("--speculation", choices=CHAT_SPECULATION_MODES, default=DEFAULT_CHAT_SPECULATION,
                        help="Draft policy (default: %(default)s)")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "out_qwen4_e8")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer.json", help="Local tokenizer.json or its directory")
    parser.add_argument("--max-seq", type=int, help="Prompt + reply window (default: 512, or 32768 with --qsa)")
    parser.add_argument("--qsa", action="store_true", help="Opt into experimental sparse attention and RAM-backed Q8_0 KV")
    parser.add_argument("--ram-budget-mb", type=int, help="QSA RAM page budget in MiB (engine default: 4096)")
    args = parser.parse_args()
    binary = Path(resolve_engine(args.engine)).resolve()
    weights = args.model_dir.resolve()
    tokenizer = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    for path in (binary, weights / "qwen4_e8.index.json", tokenizer):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    try:
        engine = Engine(binary, weights, speculation=args.speculation, max_seq=args.max_seq,
                        qsa=args.qsa, ram_budget_mb=args.ram_budget_mb)
    except ValueError as exc:
        parser.error(str(exc))
    serve(Chat(LocalTokenizer(tokenizer), engine), args.port)


if __name__ == "__main__":
    main()
