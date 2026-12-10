"""Local and web tools for Qwen4 agentic tool calling."""
from __future__ import annotations

import html
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

SAFE_TOOLS = frozenset({"web_search", "fetch_url", "list_dir", "read_file"})
RISKY_TOOLS = frozenset({"write_file", "edit_file", "run_command"})

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet for up-to-date information and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-8, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and extract readable text from an http/https web page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL."},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a local directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (relative to workspace or absolute)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a local text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a local file with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact text block in an existing local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "New replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a PowerShell command on the local PC and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "PowerShell command to execute."},
                    "cwd": {"type": "string", "description": "Working directory (optional)."},
                },
                "required": ["command"],
            },
        },
    },
]

_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_DDG_LINK_RE = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)
_DDG_SNIP_RE = re.compile(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE)


def _clean_html(raw: str) -> str:
    text = _SCRIPT_STYLE_RE.sub(" ", raw)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def _unwrap_ddg_url(href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    return href


def web_search(query: str, max_results: int = 5) -> str:
    if not isinstance(query, str) or not query.strip():
        return "Error: empty query."
    limit = max(1, min(int(max_results or 5), 8))
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query.strip()})
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=12) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    links = _DDG_LINK_RE.findall(body)
    snippets = [a or b for a, b in _DDG_SNIP_RE.findall(body)]
    if not links:
        return f"No results found for: {query}"
    out = []
    for i, (href, title_html) in enumerate(links[:limit]):
        title = _clean_html(title_html)
        real_url = _unwrap_ddg_url(href)
        snip = _clean_html(snippets[i]) if i < len(snippets) else ""
        out.append(f"{i + 1}. {title}\n   URL: {real_url}\n   {snip}")
    return "\n\n".join(out)


def fetch_url(url: str, max_chars: int = 8000) -> str:
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://."
    cap = max(500, min(int(max_chars or 8000), 24000))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=12) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if not any(t in ctype.lower() for t in ("text/", "json", "xml", "javascript", "")):
            return f"Error: unsupported content-type {ctype}"
        raw = resp.read(512 * 1024).decode("utf-8", errors="replace")
    text = _clean_html(raw) if "<html" in raw.lower() or "<body" in raw.lower() or "</p>" in raw.lower() else raw.strip()
    if len(text) > cap:
        text = text[:cap] + "\n...[truncated]"
    return text or "(empty page)"


def _resolve_path(workspace: Path, raw_path: str | None) -> Path:
    p = Path(raw_path or ".")
    return p if p.is_absolute() else (workspace / p)


def list_dir(workspace: Path, path: str = ".") -> str:
    target = _resolve_path(workspace, path)
    if not target.exists():
        return f"Error: path does not exist: {target}"
    if not target.is_dir():
        return f"Error: not a directory: {target}"
    entries = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    lines = []
    for item in entries[:150]:
        if item.is_dir():
            lines.append(f"[DIR]  {item.name}/")
        else:
            lines.append(f"[FILE] {item.name} ({item.stat().st_size} B)")
    if len(entries) > 150:
        lines.append(f"... and {len(entries) - 150} more entries")
    return "\n".join(lines) or "(empty directory)"


def read_file(workspace: Path, path: str, start_line: int = 1, end_line: int = 200) -> str:
    target = _resolve_path(workspace, path)
    if not target.is_file():
        return f"Error: file not found: {target}"
    s = max(1, int(start_line or 1))
    e = max(s, min(int(end_line or (s + 199)), s + 299))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    slice_lines = lines[s - 1 : e]
    out = [f"{s + idx}: {line}" for idx, line in enumerate(slice_lines)]
    text = "\n".join(out)
    if len(text) > 16000:
        text = text[:16000] + "\n...[truncated]"
    return f"File: {target} (lines {s}-{min(e, len(lines))} of {len(lines)})\n{text}"


def write_file(workspace: Path, path: str, content: str) -> str:
    target = _resolve_path(workspace, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {target}"


def edit_file(workspace: Path, path: str, target_text: str, replacement: str) -> str:
    target = _resolve_path(workspace, path)
    if not target.is_file():
        return f"Error: file not found: {target}"
    text = target.read_text(encoding="utf-8", errors="replace")
    count = text.count(target_text)
    if count == 0:
        return f"Error: target block not found in {target}"
    if count > 1:
        return f"Error: target block matched {count} times in {target}; make it unique."
    target.write_text(text.replace(target_text, replacement, 1), encoding="utf-8")
    return f"Updated {target}"


def run_command(workspace: Path, command: str, cwd: str | None = None) -> str:
    if not isinstance(command, str) or not command.strip():
        return "Error: empty command."
    work_dir = _resolve_path(workspace, cwd) if cwd else workspace
    if not work_dir.is_dir():
        return f"Error: cwd does not exist: {work_dir}"
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    combined = f"Exit code: {proc.returncode}"
    if out:
        combined += f"\nSTDOUT:\n{out}"
    if err:
        combined += f"\nSTDERR:\n{err}"
    return combined[:8000] + ("\n...[truncated]" if len(combined) > 8000 else "")


def execute_tool(name: str, arguments: dict | None, *, workspace: Path) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    try:
        if name == "web_search":
            return web_search(args.get("query", ""), args.get("max_results", 5))
        if name == "fetch_url":
            return fetch_url(args.get("url", ""), args.get("max_chars", 8000))
        if name == "list_dir":
            return list_dir(workspace, args.get("path", "."))
        if name == "read_file":
            return read_file(workspace, args.get("path", ""), args.get("start_line", 1), args.get("end_line", 200))
        if name == "write_file":
            return write_file(workspace, args.get("path", ""), args.get("content", ""))
        if name == "edit_file":
            return edit_file(workspace, args.get("path", ""), args.get("target", ""), args.get("replacement", ""))
        if name == "run_command":
            return run_command(workspace, args.get("command", ""), args.get("cwd"))
        return f"Error: unknown tool '{name}'."
    except Exception as exc:
        return f"Error executing {name}: {exc}"
