import http.client
import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from chat_runner import chat_engine_env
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
    def __init__(self, reply=None, *, context=CONTEXT):
        self.reply = reply
        self.context = context
        self.qsa = context > 2048
        self.kv_host_available = context <= CONTEXT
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

    def test_expanded_plan_retains_long_messages_and_complete_turns(self):
        engine = FakeEngine([ord("a"), 248046], context=32768)
        chat = Chat(self.tokenizer, engine)
        data = {"message": "x" * 25000, "history": [["old" * 4000, "omitted"], ["kept" * 1500, "ok"]]}
        plan, _ = chat.plan(data)
        self.assertEqual((plan.context, plan.dropped_turns), (32768, 1))
        self.assertEqual(len(plan.tokens) + plan.max_new_tokens, 32768)
        self.assertIn("kept", self.tokenizer.decode(plan.tokens))
        reply = chat.generate(data)
        self.assertEqual((reply["plan"]["context"], reply["finish"]), (32768, "stop"))
        with self.assertRaises(ChatError) as exc:
            chat.plan({"message": "x" * 32768})
        self.assertGreater(exc.exception.info["prompt_tokens"], 32768)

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
            self.chat.plan({"message": "next", "memory": "x" * 1025})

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
    def test_fast_chat_gpu_preset_respects_explicit_overrides(self):
        with patch.dict(os.environ, {"QWEN4_E8_FUSE_DOWN_FWHT": "0"}, clear=True):
            env = chat_engine_env()
        self.assertEqual(env, {
            "QWEN4_Q8_TILED": "all", "QWEN4_E8_FAST": "all", "QWEN4_Q8_DN_PACK": "1",
            "QWEN4_E8_DOWN_TILE": "1", "QWEN4_Q8_PACK": "all", "QWEN4_E8_GATE_UP_TILE": "1",
            "QWEN4_E8_FUSE_DOWN_FWHT": "0",
        })
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(chat_engine_env()["QWEN4_E8_FUSE_DOWN_FWHT"], "1")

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
        self.assertEqual(engine.context, CONTEXT)
        self.assertNotIn("--max-seq", engine.command)
        stub = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    assert req['speculation'] == 'adaptive' and 'mtp_depth' not in req\n"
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
    def test_qsa_flags_and_window_confirmation_on_first_and_final_reply(self, _check):
        engine = Engine(Path("qwen4_e8_engine.exe"), ROOT, max_seq=131072, qsa=True, ram_budget_mb=1600)
        stub = (
            "import json, sys\n"
            "assert sys.argv[1:] == ['--max-seq', '131072', '--qsa', '--ram-budget-mb', '1600']\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    limit = 131072 if len(req['tokens']) == 1 else 32768\n"
            "    print(json.dumps({'event': 'tokens', 'tokens': [25], 'max_seq': 131072}), flush=True)\n"
            "    print(json.dumps({'generated_tokens': [25], 'max_seq': limit, 'kv_location': 'gpu+host',"
            " 'qsa': {'max_seq': limit}}), flush=True)\n"
        )
        engine.command = [sys.executable, "-u", "-c", stub, *engine.command[4:]]
        updates = []
        try:
            with self.assertRaises(ChatError):
                engine.generate([1], 2, kv_host=True)
            self.assertIsNone(engine.proc)
            self.assertEqual(engine.generate([1], 2, on_tokens=updates.append)["max_seq"], 131072)
            self.assertEqual(updates, [[25]])
            with self.assertRaises(ChatError) as exc:
                engine.generate([1, 2], 2, on_tokens=updates.append)
            self.assertEqual(exc.exception.status, 502)
            self.assertIsNone(engine.proc)
        finally:
            engine.unload()

    @patch("web_chat.another_engine", return_value=False)
    def test_legacy_stream_cannot_silently_accept_expanded_window(self, _check):
        engine = Engine(Path("qwen4_e8_engine.exe"), ROOT, max_seq=1024)
        self.assertEqual(engine.command[-2:], ["--max-seq", "1024"])
        engine.command = [sys.executable, "-u", "-c",
                          "import sys; sys.stdin.readline(); print('{\"event\":\"tokens\",\"tokens\":[25]}')"]
        updates = []
        try:
            with self.assertRaises(ChatError) as exc:
                engine.generate([1], 2, on_tokens=updates.append)
            self.assertEqual(exc.exception.status, 502)
            self.assertFalse(updates)
            self.assertIsNone(engine.proc)
        finally:
            engine.unload()

    def test_context_options_reject_unsupported_combinations(self):
        exe = Path("qwen4_e8_engine.exe")
        self.assertEqual(Engine(exe, ROOT, qsa=True).context, 32768)
        for opts in ({"max_seq": 2049}, {"max_seq": 2048, "qsa": True}, {"max_seq": 1048577, "qsa": True},
                     {"ram_budget_mb": 2048}, {"qsa": True, "ram_budget_mb": 0}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Engine(exe, ROOT, **opts)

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
    def test_status_and_plan_report_expanded_window_without_starting_engine(self):
        engine = FakeEngine(context=32768)
        with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
            server.chat = Chat(ToyTokenizer(), engine)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                conn.request("GET", "/api/status")
                status = json.loads(conn.getresponse().read())
                self.assertEqual((status["state"], status["context"], status["qsa"], status["kv_host_available"]),
                                 ("idle", 32768, True, False))
                conn.request("POST", "/api/plan", json.dumps({"message": "x" * 3076}), {"Content-Type": "application/json"})
                resp = conn.getresponse()
                plan = json.loads(resp.read())
                self.assertEqual((resp.status, plan["context"]), (200, 32768))
                self.assertGreater(plan["prompt_tokens"], 3072)
                self.assertFalse(engine.calls)
            finally:
                conn.close()
                server.shutdown()
                thread.join()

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

    def test_configure_endpoint_and_reasoning_efforts(self):
        class ConfigurableEngine(FakeEngine):
            def __init__(self):
                super().__init__()
                self.model_dir = ROOT / "out_qwen4_e8"
                self.model_name = "out_qwen4_e8"
                self.configured = []

            def configure(self, *, model_dir=None, context=None):
                self.configured.append((model_dir, context))
                if context is not None:
                    self.context = int(context)
                    self.qsa = self.context > 2048
                if model_dir is not None:
                    self.model_name = Path(model_dir).name
                return {"context": self.context, "qsa": self.qsa, "model": self.model_name}

        engine = ConfigurableEngine()
        chat = Chat(ToyTokenizer(), engine)
        for effort in ("off", "low", "high", "xhigh"):
            plan, _ = chat.plan({"message": "hi", "reasoning_effort": effort})
            self.assertEqual(plan.reasoning_effort, effort)

        with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
            server.chat = chat
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                conn.request("POST", "/api/configure", '{"context":32768}', {"Content-Type": "application/json"})
                resp = json.loads(conn.getresponse().read())
                self.assertEqual((resp["context"], resp["qsa"]), (32768, True))
            finally:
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


class ToolCallingTests(unittest.TestCase):
    def test_tool_loop_executes_safe_tool_and_resumes_generation(self):
        from tempfile import TemporaryDirectory
        import chat_tools

        tok = ToyTokenizer()
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "note.txt").write_text("secret_value=42\n", encoding="utf-8")
            self.assertIn("secret_value=42", chat_tools.execute_tool("read_file", {"path": "note.txt"}, workspace=tmp_path))

        tool_seq = tok.tokenize_segment(
            "<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>",
            allow_special=True,
        ) + [248046]
        final_seq = tok.tokenize_segment("done", allow_special=True) + [248046]

        class TwoRoundEngine(FakeEngine):
            def __init__(self):
                super().__init__(context=32768)

            def generate(self, tokens, max_new_tokens, *, kv_host=False, on_tokens=None):
                self.reply = tool_seq if len(self.calls) == 0 else final_seq
                return super().generate(tokens, max_new_tokens, kv_host=kv_host, on_tokens=on_tokens)

        chat = Chat(tok, TwoRoundEngine())
        events = []
        reply = chat.generate({"message": "check dir", "tools": True}, on_update=events.append)
        self.assertEqual(reply["answer"], "done")
        self.assertEqual(len(reply["tool_events"]), 1)
        self.assertEqual(reply["tool_events"][0]["name"], "list_dir")
        self.assertTrue(any(e.get("event") == "tool_call" for e in events))
        self.assertTrue(any(e.get("event") == "tool_result" for e in events))


if __name__ == "__main__":
    unittest.main()
