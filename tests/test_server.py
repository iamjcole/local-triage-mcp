from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from openai import APIConnectionError, APITimeoutError

import server


def _fake_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class _FakeCompletions:
    def __init__(self, reply: str = "Lines 1-2: ok", exc: Exception | None = None):
        self.reply = reply
        self.exc = exc
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return _fake_response(self.reply)


def _patch_client(monkeypatch, completions: _FakeCompletions):
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(server, "get_llm_client", lambda: fake_client)


def test_missing_file():
    out = server.summarize_file_for_task("/nonexistent/path/file.py", "find bug")
    assert out.startswith("Error: File not found:")


def test_directory_path_rejected(tmp_path: Path):
    out = server.summarize_file_for_task(str(tmp_path), "find bug")
    assert out.startswith("Error: Path is not a regular file:")


def test_binary_file_rejected(tmp_path: Path):
    bin_file = tmp_path / "data.bin"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR")
    out = server.summarize_file_for_task(str(bin_file), "inspect")
    assert out.startswith("Error: Binary file is not supported:")


def test_empty_file_skips_llm(tmp_path: Path, monkeypatch):
    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")
    completions = _FakeCompletions()
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(empty), "inspect")
    assert "File is empty" in out
    assert completions.calls == []


def test_invalid_line_ranges(tmp_path: Path):
    f = tmp_path / "a.py"
    f.write_text("line1\nline2\n", encoding="utf-8")

    assert "start_line must be >= 1" in server.summarize_file_for_task(
        str(f), "task", start_line=0
    )
    assert "must be >= start_line" in server.summarize_file_for_task(
        str(f), "task", start_line=5, end_line=2
    )
    assert "exceeds total line count" in server.summarize_file_for_task(
        str(f), "task", start_line=10
    )


def test_line_slicing_and_think_stripping(tmp_path: Path, monkeypatch):
    f = tmp_path / "sample.py"
    f.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
    completions = _FakeCompletions(
        reply='<think>internal reasoning</think>\n[{"start": 2, "end": 3, "why": "target lines"}]'
    )
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(
        str(f), "find beta and gamma", start_line=2, end_line=3
    )

    assert "Lines 2-3 (target lines):" in out
    assert "2: beta\n3: gamma" in out
    assert "alpha" not in out
    assert "delta" not in out
    assert len(completions.calls) == 1
    call = completions.calls[0]
    assert call["model"] == server.DEFAULT_MODEL
    assert call["temperature"] == 0.0
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    user_msg = call["messages"][1]["content"]
    assert "2: beta\n3: gamma" in user_msg
    assert "1: alpha" not in user_msg
    assert "4: delta" not in user_msg


def test_fenced_json_and_overlapping_range_merge(tmp_path: Path, monkeypatch):
    f = tmp_path / "sample.py"
    f.write_text("l1\nl2\nl3\nl4\nl5\n", encoding="utf-8")
    completions = _FakeCompletions(
        reply='```json\n[{"start": 3, "end": 4, "why": "part B"}, {"start": 1, "end": 2, "why": "part A"}]\n```'
    )
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "get parts")
    assert "Lines 1-4 (part A; part B):" in out
    assert "1: l1\n2: l2\n3: l3\n4: l4" in out
    assert "5: l5" not in out


def test_empty_json_ranges(tmp_path: Path, monkeypatch):
    f = tmp_path / "sample.py"
    f.write_text("x = 1\n", encoding="utf-8")
    completions = _FakeCompletions(reply="[]")
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "unrelated query")
    assert out == "No relevant lines found in sample.py."


def test_non_json_falls_back_to_cleaned_output(tmp_path: Path, monkeypatch):
    f = tmp_path / "sample.py"
    f.write_text("x = 1\n", encoding="utf-8")
    completions = _FakeCompletions(reply="<think>hmm</think>\nLines 1-1: x = 1")
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "find x")
    assert out == "Lines 1-1: x = 1"


def test_truncation_notice_on_max_chars(tmp_path: Path, monkeypatch):
    f = tmp_path / "big.py"
    f.write_text("\n".join(f"x = {i}" for i in range(1, 50)), encoding="utf-8")
    monkeypatch.setenv("TRIAGE_MAX_CHARS", "40")
    completions = _FakeCompletions(reply="Lines 1-3 relevant")
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "check assignments")

    assert "Lines 1-3 relevant" in out
    assert "Input truncated to lines 1-" in out
    assert "start_line=" in out


def test_connection_error_returns_clean_message(tmp_path: Path, monkeypatch):
    f = tmp_path / "a.py"
    f.write_text("print('hi')\n", encoding="utf-8")
    req = httpx2.Request("POST", "http://localhost:1234/v1/chat/completions")
    completions = _FakeCompletions(exc=APIConnectionError(request=req))
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "summarize")
    assert "Could not connect to local inference server" in out


def test_timeout_error_returns_clean_message(tmp_path: Path, monkeypatch):
    f = tmp_path / "a.py"
    f.write_text("print('hi')\n", encoding="utf-8")
    req = httpx2.Request("POST", "http://localhost:1234/v1/chat/completions")
    completions = _FakeCompletions(exc=APITimeoutError(request=req))
    _patch_client(monkeypatch, completions)

    out = server.summarize_file_for_task(str(f), "summarize")
    assert "Timed out" in out


def test_env_config_overrides(monkeypatch):
    monkeypatch.setenv("TRIAGE_BASE_URL", "http://macmini.local:1234/v1")
    monkeypatch.setenv("TRIAGE_MODEL", "google/gemma-4-e4b")
    monkeypatch.setenv("TRIAGE_TIMEOUT", "45")
    monkeypatch.setenv("TRIAGE_MAX_CHARS", "16000")

    cfg = server.get_config()
    assert cfg["base_url"] == "http://macmini.local:1234/v1"
    assert cfg["model"] == "google/gemma-4-e4b"
    assert cfg["timeout"] == 45.0
    assert cfg["max_chars"] == 16000


def test_mcp_stdio_lists_tool():
    import asyncio
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    repo_root = Path(__file__).resolve().parent.parent

    async def _list() -> list[str]:
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(repo_root / "server.py")],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                return [t.name for t in tools.tools]

    tool_names = asyncio.run(_list())
    assert "summarize_file_for_task" in tool_names

