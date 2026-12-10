# Qwen4 Desktop Implementation Plan

**Goal:** Run Qwen4 locally in a native Windows chat without a web server, browser, or Python.

**Architecture:** An egui UI owns the visible and persisted chats. A single background worker owns the tokenizer and a reusable engine child; typed messages carry streaming deltas, status, and individual tool decisions between the two.

**Tech stack:** Rust, eframe/egui, tokenizers, serde JSON, ureq.

**Spec:** `sol_desktop_brief.txt` (supplied with the task); protocol references `../encoding_qwen4.py`, `../web_chat.py`, `../chat_tools.py`.

## Global constraints

- Everything lives in `qwen4_desktop/`. Use the V5 `--serve` JSONL protocol without changing the engine or web client.
- Context presets: 512 / 32k / 64k / 128k / 256k / 512k / 1M. Output limit: 65,536 tokens. At most eight tool rounds.
- Use V5 role `tool` by default; support legacy `<tool_response>` framing explicitly. Do not treat text resembling tags as protocol IDs.
- Keep command approval per call. Auto-approval is opt-in for file changes in the explicitly selected workspace only.

## Tasks and review focus

- [x] Codec and budgets: literal tags, split UTF-8, incomplete tool calls, whole-turn history trimming, and tool-result framing tested. The checkout tokenizer matches a Python-generated V5 token fixture.
- [x] Child lifecycle: first/final JSONL metadata, sampling request, stop and EOF shutdown tested. Real V5 smoke tests confirmed streaming, prefix reuse and exit at 512 and 32k.
- [x] Tools: tested through `PreparedTool` or at the transport boundary, including traversal and junction rejection, explicit shell approval, public HTTP, and unambiguous edits. Live public HTTPS and DuckDuckGo smoke test passed.
- [x] Worker and durable history: typed approvals and results, bounded rounds, cancellation without forgetting visible text. Saved chats, a declined/stale call, and the round limit are covered by tests.
- [x] egui front end: Cyrillic glyphs and code-block copying covered by tests. The Windows release window opened and closed normally.

## Post-review verification

- Workspace: an open directory capability is retained for the turn; directories are opened lazily, one component at a time, without following links. Tests attempted replacing the workspace, using a junction as root or child, and reading through a hard link. Windows commands still require per-call approval and are not sandboxed.
- Persistence: an exclusive lock covers initial load through final save, and shutdown drains queued worker events before cancelling incomplete cards. Regressions cover concurrent store ownership and a completed tool result arriving at shutdown.
- Protocol: schema-directed parsing leaves raw text (including JSON) verbatim. The reserved `@qwen4-json ` escape represents a string containing a delimiter or a literal escape prefix without ambiguity. Tests cover these round trips, multiline CRLF edits, and rejection of mixed-line-ending duplicate matches.
- Prompt budget: bound each tool body to 1024 tokens and trim further under window pressure before spending the follow-up budget. Truncation cannot cut a UTF-8 character or remove framing; displayed and persisted tool results are unchanged.
- The pending approval card can override scroll sticking. Shutdown waits briefly for the last stderr lines after reaping the engine, and `cmd /U` handles newline-free Cyrillic. All three have regression tests.
- Live verification on RX 6800: V5 streamed and shut down at `512` (36 reused tokens) and `32k` (32 reused tokens with `QWEN4_QSA_RESIDENT=0`). With the default resident pool, the engine sometimes has insufficient VRAM for the prefix checkpoint and reports zero reuse; keep V5's normal fallback and document the test override rather than change the engine's default. Public HTTPS/DuckDuckGo and GUI open/close with a Cyrillic history fixture also passed.

Implementation stays in the current worktree; no commit, merge, or push is required for the handoff.
