import json
import os
import re
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "qwen3.5-4b-mlx"
DEFAULT_API_KEY = "not-needed"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_CHARS = 48_000

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a code triage assistant. Given a numbered source file and a task, "
    "return ONLY a JSON array of relevant line ranges, e.g. "
    '[{"start": 10, "end": 22, "why": "short reason"}]. '
    "Return [] if nothing is relevant. Do NOT include code snippets or extra text."
)


def _get_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def _get_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def get_config() -> dict[str, object]:
    return {
        "base_url": os.environ.get("TRIAGE_BASE_URL", DEFAULT_BASE_URL),
        "model": os.environ.get("TRIAGE_MODEL", DEFAULT_MODEL),
        "api_key": os.environ.get("TRIAGE_API_KEY", DEFAULT_API_KEY),
        "timeout": _get_env_float("TRIAGE_TIMEOUT", DEFAULT_TIMEOUT_SECONDS),
        "max_chars": _get_env_int("TRIAGE_MAX_CHARS", DEFAULT_MAX_CHARS),
    }


def create_llm_client() -> OpenAI:
    cfg = get_config()
    return OpenAI(
        base_url=str(cfg["base_url"]),
        api_key=str(cfg["api_key"]),
        timeout=float(cfg["timeout"]),
    )


def strip_thinking(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _parse_ranges(
    text: str, min_line: int, max_line: int
) -> list[tuple[int, int, str]] | None:
    """Parse a JSON array of {start, end, why?} objects, or return None on failure."""
    candidate = _CODE_FENCE_RE.sub("", text.strip()).strip()
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, list):
        return None

    parsed: list[tuple[int, int, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        raw_start = item.get("start")
        raw_end = item.get("end", raw_start)
        if not isinstance(raw_start, int) or isinstance(raw_start, bool):
            continue
        if not isinstance(raw_end, int) or isinstance(raw_end, bool):
            raw_end = raw_start

        start = max(min_line, min(raw_start, max_line))
        end = max(min_line, min(raw_end, max_line))
        if end < start:
            start, end = end, start
        reason = str(item.get("why", "")).strip()
        parsed.append((start, end, reason))

    if not parsed:
        return []

    parsed.sort(key=lambda r: (r[0], r[1]))
    merged: list[tuple[int, int, str]] = [parsed[0]]
    for start, end, reason in parsed[1:]:
        prev_start, prev_end, prev_reason = merged[-1]
        if start <= prev_end + 1:
            combined_reason = prev_reason
            if reason and reason not in prev_reason:
                combined_reason = f"{prev_reason}; {reason}" if prev_reason else reason
            merged[-1] = (prev_start, max(prev_end, end), combined_reason)
        else:
            merged.append((start, end, reason))
    return merged


def _format_sliced_ranges(
    lines: list[str],
    ranges: list[tuple[int, int, str]],
    file_name: str,
) -> str:
    if not ranges:
        return f"No relevant lines found in {file_name}."

    blocks: list[str] = []
    for start, end, reason in ranges:
        header = f"Lines {start}-{end}" if start != end else f"Line {start}"
        if reason:
            header = f"{header} ({reason})"
        snippet = "\n".join(
            f"{line_no}: {lines[line_no - 1]}" for line_no in range(start, end + 1)
        )
        blocks.append(f"{header}:\n```\n{snippet}\n```")
    return "\n\n".join(blocks)


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _format_numbered_window(
    lines: list[str],
    start_line: int,
    end_line: int,
    max_chars: int,
) -> tuple[str, int, int, bool]:
    """Return (numbered_text, actual_start, actual_end, truncated)."""
    selected = lines[start_line - 1 : end_line]
    formatted_lines: list[str] = []
    char_count = 0
    last_included_line = start_line - 1
    truncated = False

    for offset, line in enumerate(selected):
        line_no = start_line + offset
        entry = f"{line_no}: {line}"
        projected = char_count + len(entry) + (1 if formatted_lines else 0)
        if formatted_lines and projected > max_chars:
            truncated = True
            break
        if not formatted_lines and len(entry) > max_chars:
            formatted_lines.append(entry[:max_chars])
            last_included_line = line_no
            truncated = True
            break
        formatted_lines.append(entry)
        char_count = projected
        last_included_line = line_no

    return "\n".join(formatted_lines), start_line, last_included_line, truncated


# Lazily created so env vars and test mocks take effect cleanly.
_llm_client: OpenAI | None = None


def get_llm_client() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = create_llm_client()
    return _llm_client


mcp = MCPServer("local-triage")


@mcp.tool()
def summarize_file_for_task(
    file_path: str,
    task_description: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Extract only the relevant line ranges and snippets from a file for a task.

    Args:
        file_path: Path to the source file to inspect.
        task_description: What you are looking for or trying to change.
        start_line: Optional 1-indexed starting line (inclusive) for large files.
        end_line: Optional 1-indexed ending line (inclusive) for large files.
    """
    path = Path(file_path).expanduser()
    if not path.exists():
        return f"Error: File not found: {file_path}"
    if not path.is_file():
        return f"Error: Path is not a regular file: {file_path}"

    if start_line is not None and start_line < 1:
        return f"Error: start_line must be >= 1 (got {start_line})"
    if end_line is not None and end_line < 1:
        return f"Error: end_line must be >= 1 (got {end_line})"
    if start_line is not None and end_line is not None and end_line < start_line:
        return f"Error: end_line ({end_line}) must be >= start_line ({start_line})"

    try:
        with path.open("rb") as fh:
            sample = fh.read(8192)
        if _is_binary_bytes(sample):
            return f"Error: Binary file is not supported: {file_path}"
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error reading {file_path}: {exc}"

    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return f"File is empty: {file_path}"

    effective_start = start_line or 1
    effective_end = min(end_line or total_lines, total_lines)
    if effective_start > total_lines:
        return (
            f"Error: start_line ({effective_start}) exceeds total line count "
            f"({total_lines}) in {file_path}"
        )

    cfg = get_config()
    numbered, actual_start, actual_end, truncated = _format_numbered_window(
        lines,
        start_line=effective_start,
        end_line=effective_end,
        max_chars=int(cfg["max_chars"]),
    )

    user_prompt = f"Task: {task_description}\n\nFile ({path.name}, lines {actual_start}-{actual_end} of {total_lines}):\n{numbered}"

    try:
        resp = get_llm_client().chat.completions.create(
            model=str(cfg["model"]),
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except APITimeoutError:
        return (
            f"Error: Timed out after {cfg['timeout']}s waiting for local model "
            f"'{cfg['model']}' at {cfg['base_url']}. If LM Studio is JIT-loading "
            "the model, retry or increase TRIAGE_TIMEOUT."
        )
    except APIConnectionError:
        return (
            f"Error: Could not connect to local inference server at {cfg['base_url']}. "
            "Ensure LM Studio's Local Server is running."
        )
    except APIError as exc:
        return f"Error from local inference server ({cfg['model']}): {exc}"

    raw_output = (resp.choices[0].message.content or "") if resp.choices else ""
    cleaned = strip_thinking(raw_output)

    ranges = _parse_ranges(cleaned, min_line=actual_start, max_line=actual_end)
    if ranges is not None:
        result_text = _format_sliced_ranges(lines, ranges, path.name)
    else:
        result_text = cleaned

    if truncated:
        note = (
            f"\n\n[Note: Input truncated to lines {actual_start}-{actual_end} of "
            f"{total_lines} due to TRIAGE_MAX_CHARS={cfg['max_chars']}. "
            f"Call again with start_line={actual_end + 1} to inspect remaining lines.]"
        )
        return f"{result_text}{note}"

    return result_text


if __name__ == "__main__":
    mcp.run()
