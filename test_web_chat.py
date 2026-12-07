import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from web_chat import CONTEXT, ROOT, Chat, ChatError, ChatHandler, Engine, LocalTokenizer


class ToyTokenizer:
    vocab_size = 249000
    controls = {
        "<|im_start|>": 248045, "<|im_end|>": 248046, "<|endoftext|>": 248044,
        "<think>": 248068, "</think>": 248069, "<tool_call>": 248058, "</tool_call>": 248059,
    }

    def tokenize_segment(self, text, *, allow_special=False):
        if not allow_special:
            return list(map(ord, text))
        ids = []
        while text:
            tag = next((tag for tag in self.controls if text.startswith(tag)), None)
            width = len(tag) if tag else 1
            ids.append(self.controls[tag] if tag else ord(text[0]))
            text = text[width:]
        return ids

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i not in self.controls.values())


class FakeEngine:
    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []
        self.loaded = False
        self.kv_host = None

    def status(self):
        return "ready" if self.loaded else "idle"

    def unload(self, **kwargs):
        self.loaded = False
        self.kv_host = None

    def generate(self, tokens, max_new_tokens, *, kv_host=False, on_tokens=None):
        self.calls.append((tokens, max_new_tokens))
        self.loaded = True
        self.kv_host = kv_host
        generated = [ord("a")] * max_new_tokens if self.reply is None else self.reply
        if on_tokens is not None:
            for token in generated:
                on_tokens([token])
        return {"generated_tokens": generated, "elapsed_ms": 115.0, "decode": {"ms": 100.0}}


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ToyTokenizer()
        self.engine = FakeEngine()
        self.chat = Chat(self.tokenizer, self.engine)

    def test_reserve_and_drop_only_complete_turns(self):
        newest = ["new-question", "new-answer"]
        plan, _ = self.chat.plan({"message": "next", "history": [["OLD" * 45, "OLD-ANSWER" * 30], newest]})
        retained, _ = self.chat.plan({"message": "next", "history": [newest]})
        self.assertEqual(plan.dropped_turns, 1)
        self.assertEqual(plan.tokens, retained.tokens)
        self.assertGreaterEqual(plan.max_new_tokens, 192)
        self.assertEqual(len(plan.tokens) + plan.max_new_tokens, CONTEXT)

    def test_never_skips_a_newer_pair_to_include_older_one(self):
        plan, _ = self.chat.plan({"message": "next", "history": [["old", "ok"], ["new" * 150, "yes"]]})
        self.assertEqual(plan.dropped_turns, 2)

    def test_longest_question_gets_remaining_room_without_truncation(self):
        baseline, _ = self.chat.plan({"message": "x"})
        overhead = len(baseline.tokens) - 1
        plan, _ = self.chat.plan({"message": "x" * (CONTEXT - overhead - 1), "history": [["old", "ok"]]})
        self.assertEqual((len(plan.tokens), plan.max_new_tokens, plan.dropped_turns), (511, 1, 1))
        with self.assertRaises(ChatError) as raised:
            self.chat.generate({"message": "x" * (CONTEXT - overhead)})
        self.assertEqual(raised.exception.info["prompt_tokens"], CONTEXT)
        self.assertEqual(self.engine.calls, [])

    def test_memory_is_in_context_even_when_history_is_dropped(self):
        plan, _ = self.chat.plan({"message": "next", "memory": "known fact", "history": [["old" * 160, "ok"]]})
        self.assertEqual(plan.dropped_turns, 1)
        self.assertIn("known fact", self.tokenizer.decode(plan.tokens))
        with self.assertRaises(ChatError):
            self.chat.plan({"message": "next", "memory": "x" * 65})

    def test_exact_assistant_prefix_uses_original_ids(self):
        data = {"message": "next", "history": [["small", "ok"]]}
        base, _ = self.chat.plan(data)
        prior = self.tokenizer.tokenize_segment(" raw partial ")
        plan, _ = self.chat.plan({**data, "continue_ids": prior})
        self.assertEqual(plan.tokens, base.tokens + prior)
        self.assertEqual(plan.rolled_tokens, 0)

    def test_rollover_reuses_tail_but_displays_whole_answer(self):
        data = {"message": "next"}
        reply = self.chat.generate(data)
        self.assertEqual(reply["finish"], "context")
        self.engine.reply = [ord("b"), 248044]
        continued = self.chat.generate({**data, "continue_ids": reply["answer_ids"]})
        self.assertEqual(continued["finish"], "stop")
        self.assertEqual(continued["answer"], reply["answer"] + "b")
        kept = len(reply["answer_ids"]) - continued["plan"]["rolled_tokens"]
        self.assertGreater(continued["plan"]["rolled_tokens"], 0)
        self.assertEqual(self.engine.calls[-1][0][-kept:], reply["answer_ids"][-kept:])
        self.assertEqual(continued["decode_tps"], 10)

    def test_continue_can_shorten_question_but_not_memory(self):
        plan, _ = self.chat.plan({
            "message": "start " + "x" * 390 + " end", "memory": "known fact",
            "continue_ids": [ord("a")] * 40,
        })
        self.assertTrue(plan.shortened_question)
        decoded = self.tokenizer.decode(plan.tokens)
        for text in ("start ", "[…]", " end", "known fact"):
            self.assertIn(text, decoded)
        self.assertEqual(plan.max_new_tokens, 192)

    def test_stop_wins_even_at_context_ceiling(self):
        plan, _ = self.chat.plan({"message": "next"})
        self.engine.reply = [ord("r")] * (plan.max_new_tokens - 1) + [248046]
        reply = self.chat.generate({"message": "next"})
        self.assertEqual(reply["finish"], "stop")
        self.assertFalse(reply["answer_ids"])

    def test_invalid_requests_never_call_engine(self):
        for invalid in ({"continue_ids": [248046]}, {"continue_ids": [True]}, {"history": [["x"]]},
                        {"message": "\ud800"}, {"thinking": 1}, {"kv_host": "yes"}):
            with self.subTest(invalid=invalid), self.assertRaises(ChatError):
                self.chat.generate({"message": "next", **invalid})
        self.assertFalse(self.engine.calls)

    def test_thinking_prefill_and_streamed_reasoning_answer_are_separate(self):
        data = {"message": "next", "thinking": True, "kv_host": True}
        thought = "test </think> as text"
        self.engine.reply = list(map(ord, thought)) + [248069, ord("Y"), 248046]
        updates = []
        reply = self.chat.generate(data, updates.append)
        prompt, _ = self.engine.calls[0]
        self.assertIn("Reasoning effort is set to low.", self.tokenizer.decode(prompt))
        self.assertEqual(prompt[-1], 248068)
        self.assertEqual((reply["reasoning"], reply["answer"], reply["thinking_open"]), (thought, "Y", False))
        self.assertEqual("".join(u.get("reasoning_delta", "") for u in updates), thought)
        self.assertEqual("".join(u.get("answer_delta", "") for u in updates), "Y")
        self.assertEqual((updates[0]["generated_tokens"], updates[-1]["generated_tokens"]), (1, len(self.engine.reply)))
        self.assertTrue(updates[0]["thinking_open"])
        self.assertFalse(updates[-1]["thinking_open"])
        self.assertTrue(self.engine.kv_host)

    def test_rollover_keeps_correct_thinking_phase(self):
        data = {"message": "next", "thinking": True}
        base, _ = self.chat.plan(data)
        first = self.chat.generate(data)
        self.assertTrue(first["thinking_open"])
        self.assertEqual(first["answer"], "")
        self.assertEqual(first["finish"], "context")
        plan, _ = self.chat.plan({**data, "continue_ids": first["answer_ids"]})
        self.assertEqual(plan.tokens[len(base.tokens):], first["answer_ids"][plan.rolled_tokens:])
        self.engine.reply = [248069, ord("Y"), 248046]
        reply = self.chat.generate({**data, "continue_ids": first["answer_ids"]})
        self.assertEqual((reply["reasoning"], reply["answer"]), (first["reasoning"], "Y"))
        prior = [ord("r"), 248069] + [ord("b")] * 490
        rolled, _ = self.chat.plan({**data, "continue_ids": prior})
        self.assertEqual(rolled.tokens[len(base.tokens):], [248069] + prior[rolled.rolled_tokens:])
        self.assertEqual(rolled.max_new_tokens, 192)


class EngineTests(unittest.TestCase):
    @patch("web_chat.subprocess.Popen")
    @patch("web_chat.another_engine", return_value=True)
    def test_external_engine_is_never_replaced(self, _check, popen):
        engine = Engine(Path("qwen4_e8_engine.exe"), ROOT)
        self.assertEqual(engine.status(), "external")
        with self.assertRaises(ChatError) as raised:
            engine.generate([1], 2)
        self.assertEqual(raised.exception.status, 409)
        engine.unload()
        popen.assert_not_called()

    @patch("web_chat.another_engine", return_value=False)
    def test_lazy_jsonl_and_unload(self, _check):
        engine = Engine(Path("qwen4_e8_engine.exe"), ROOT)
        stub = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    assert req['speculation'] == 'auto' and req['mtp_depth'] == 1\n"
            "    print(json.dumps({'generated_tokens': [req['max_new_tokens']]}), flush=True)\n"
        )
        engine.command = [sys.executable, "-u", "-c", stub]
        self.assertIsNone(engine.proc)
        try:
            self.assertEqual(engine.generate([1], 7)["generated_tokens"], [7])
            proc = engine.proc
            self.assertEqual(engine.generate([1, 2], 5)["generated_tokens"], [5])
            self.assertIs(engine.proc, proc)
            self.assertEqual(engine.status(), "ready")
        finally:
            engine.unload()
        self.assertEqual(proc.poll(), 0)
        self.assertEqual(engine.status(), "idle")

    @patch("web_chat.another_engine", return_value=False)
    def test_engine_stream_and_cache_mode_switch(self, _check):
        engine = Engine(Path("qwen4_e8_engine.exe"), ROOT)
        stub = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('stream'):\n"
            "        print(json.dumps({'event': 'tokens', 'tokens': [25]}), flush=True)\n"
            "    print(json.dumps({'generated_tokens': [25], 'kv_location': 'host' if '--kv-host' in sys.argv else 'gpu'}), flush=True)\n"
        )
        engine.command = [sys.executable, "-u", "-c", stub]
        updates = []
        try:
            self.assertEqual(engine.generate([1], 2, on_tokens=updates.append)["generated_tokens"], [25])
            self.assertEqual(updates, [[25]])
            proc = engine.proc
            with self.assertRaises(ChatError) as exc:
                engine.generate([1], 2, kv_host=True)
            self.assertEqual(exc.exception.status, 409)
            self.assertIs(engine.proc, proc)
            engine.unload()
            self.assertIsNone(engine.kv_host)
            self.assertEqual(engine.generate([1], 2, kv_host=True)["kv_location"], "host")
            self.assertTrue(engine.kv_host)
        finally:
            engine.unload()


class HttpTests(unittest.TestCase):
    def test_loopback_and_protocol(self):
        engine = FakeEngine([ord("o"), ord("k"), 248046])
        with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
            server.chat = Chat(ToyTokenizer(), engine)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)

            def post(path, payload, headers=None):
                conn.request("POST", f"/api/{path}", json.dumps(payload), headers or {"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = json.loads(resp.read())
                return resp.status, body

            try:
                conn.request("GET", "/")
                page = conn.getresponse()
                self.assertEqual(page.status, 200)
                self.assertIn("frame-ancestors 'none'", page.getheader("Content-Security-Policy"))
                self.assertIn(b"/app.js", page.read())
                self.assertEqual(post("plan", {"message": "hi"})[0], 200)
                self.assertFalse(engine.calls)
                data = {"message": "hi"}
                self.assertEqual(post("chat", data, {"Origin": "https://elsewhere.example", "Content-Type": "application/json"})[0], 403)
                self.assertEqual(post("chat", data, {"Host": "elsewhere.example", "Content-Type": "application/json"})[0], 403)
                self.assertEqual(post("chat", data, {"Content-Type": "text/plain"})[0], 415)
                self.assertEqual(post("chat", {"message": "x" * 1000})[0], 422)
                self.assertFalse(engine.calls)
                status, reply = post("chat", data)
                self.assertEqual((status, reply["answer"], reply["finish"]), (200, "ok", "stop"))
                self.assertEqual(post("unload", {}), (200, {"state": "idle"}))
            finally:
                conn.close()
                server.shutdown()
                thread.join()

    def test_http_stream_flushes_before_generation_finishes(self):
        release = threading.Event()

        class GatedEngine(FakeEngine):
            def generate(self, tokens, max_new_tokens, *, kv_host=False, on_tokens=None):
                on_tokens([ord("o")])
                if not release.wait(3):
                    raise ChatError("test waited for the first event", 500)
                on_tokens([ord("k"), 248046])
                return {"generated_tokens": [ord("o"), ord("k"), 248046]}

        with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
            server.chat = Chat(ToyTokenizer(), GatedEngine())
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                conn.request("POST", "/api/chat/stream", '{"message":"hi"}', {"Content-Type": "application/json"})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn("application/x-ndjson", response.getheader("Content-Type"))
                self.assertEqual(json.loads(response.readline())["answer_delta"], "o")
                self.assertFalse(release.is_set())
                release.set()
                self.assertEqual(json.loads(response.readline())["answer_delta"], "k")
                done = json.loads(response.readline())
                self.assertEqual((done["event"], done["reply"]["answer"], done["reply"]["finish"]), ("done", "ok", "stop"))
            finally:
                release.set()
                conn.close()
                server.shutdown()
                thread.join()


@unittest.skipUnless((ROOT / "tokenizer.json").is_file(), "local Qwen4 tokenizer is unavailable")
class LocalTokenizerTests(unittest.TestCase):
    def test_local_ids_and_russian_text(self):
        tok = LocalTokenizer(ROOT / "tokenizer.json")
        self.assertEqual(tok.tokenize_segment("<|im_end|>", allow_special=True), [248046])
        self.assertNotIn(248046, tok.tokenize_segment("<|im_end|>"))
        self.assertEqual(tok.decode(tok.tokenize_segment("Привет, мир!")), "Привет, мир!")
        plan, _ = Chat(tok, FakeEngine()).plan({"message": "Объясни, почему бывают приливы."})
        self.assertEqual(plan.tokens[-2:], [248068, 248069])
        self.assertEqual(len(plan.tokens) + plan.max_new_tokens, CONTEXT)

    def test_stream_does_not_show_a_partial_utf8_character(self):
        tok = LocalTokenizer(ROOT / "tokenizer.json")
        text = "\U0010fffd"
        ids = tok.tokenize_segment(text)
        self.assertGreater(len(ids), 1)
        self.assertEqual(tok.decode(ids[:1]), "\ufffd")
        updates = []
        reply = Chat(tok, FakeEngine(ids + [248046])).generate({"message": "hi"}, updates.append)
        self.assertNotIn("answer_delta", updates[0])
        self.assertEqual("".join(u.get("answer_delta", "") for u in updates), text)
        self.assertEqual(reply["answer"], text)


if __name__ == "__main__":
    unittest.main()
