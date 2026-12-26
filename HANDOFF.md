# Local Triage MCP Server — Handoff Report

**Status:** Hardened, unit-tested, registered in Antigravity, and verified end-to-end over MCP stdio against LM Studio.
**Environment:** 16 GB M3 MacBook Air (travel setup; designed to port directly to a 16 GB M4 Mac mini).
**Project Path:** `/Users/jeremy/ws/local-triage-mcp/`

---

## 1. Architecture & Context
This repo implements **Tier 1 (Filter/Triage Box)** of a three-tier local/cloud AI workflow:
- **Tier 1 (This Server):** Local MLX model on Apple Silicon handling stateless context reduction (line-range extraction, file summaries, log filtering) to keep raw bloat out of frontier model context windows.
- **Tier 2 (Future):** Headless Linux desktop (64 GB DDR5 + 16 GB RTX 4080) for scoped local coding execution.
- **Tier 3 (Architect):** Frontier Gemini models via Antigravity (used across both VS Code and Android Studio workspaces).

## 2. Current Verified State
- **Inference Server:** **LM Studio** running on `http://localhost:1234/v1` with **Just-in-time model loading** enabled.
- **Available Model IDs** (verified via `GET http://localhost:1234/v1/models`):
  - `qwen3.5-4b-mlx` *(Active target — ~3–3.75 GB 4-bit MLX, chosen to keep 16 GB RAM pressure green alongside Chrome/IDE)*
  - `google/gemma-4-e4b` *(6.86 GB — installed, causes yellow memory pressure under multitasking)*
  - `text-embedding-nomic-embed-text-v1.5` *(available if needed later)*
- **Python Environment:** `/Users/jeremy/ws/local-triage-mcp/.venv` (Python 3.12 via Homebrew `python@3.12`), editable install from `pyproject.toml` with `mcp>=2.0.0`, `openai`, and `pytest`.
- **MCP Server (`server.py`):** Uses `MCPServer("local-triage")` (`mcp` v2.x API) over stdio, exposing:
  - `summarize_file_for_task(file_path: str, task_description: str, start_line: int | None = None, end_line: int | None = None) -> str`
  - Guardrails: rejects missing paths, directories, binary files, and invalid line ranges; skips LLM calls for empty files; enforces `TRIAGE_MAX_CHARS` line-boundary truncation with continuation hint (`start_line=...`); catches connection/timeout/API errors cleanly; strips any `<think>...</think>` blocks.
  - Configurable via env vars (for M3 Air -> M4 Mac mini portability):
    - `TRIAGE_BASE_URL` (default: `http://localhost:1234/v1`)
    - `TRIAGE_MODEL` (default: `qwen3.5-4b-mlx`)
    - `TRIAGE_API_KEY` (default: `not-needed`)
    - `TRIAGE_TIMEOUT` (default: `120.0` seconds)
    - `TRIAGE_MAX_CHARS` (default: `48000` characters)
- **Verification Results:**
  - `pytest`: 11/11 passing (`tests/test_server.py`, including offline MCP stdio `list_tools` check).
  - Live MCP stdio smoke test (`scripts/smoke_test.py`): passing end-to-end against `qwen3.5-4b-mlx` (~5.0s with thinking disabled; previously ~22s cold / ~13.4s warm before the Jinja override).
  - **Thinking tokens disabled:** Prepending `{%- set enable_thinking = false -%}` to line 1 of `qwen3.5-4b-mlx`'s **Prompt Template (Jinja)** in LM Studio reduced a trivial `"OK"` call from `3.36s` / `99` reasoning tokens to `0.65s` / `0` reasoning tokens.

## 3. Verification Commands
```bash
# Offline unit tests + MCP stdio tool registration
.venv/bin/pytest -v

# Live end-to-end MCP stdio + LM Studio smoke test
.venv/bin/python scripts/smoke_test.py
```

## 4. Immediate Next Steps

### Step 1: Verify Antigravity Registration (`~/.gemini/config/mcp_config.json`)
`local-triage` is registered under `mcpServers`:
```json
{
  "mcpServers": {
    "local-triage": {
      "command": "/Users/jeremy/ws/local-triage-mcp/.venv/bin/python",
      "args": ["/Users/jeremy/ws/local-triage-mcp/server.py"],
      "env": {
        "TRIAGE_BASE_URL": "http://localhost:1234/v1",
        "TRIAGE_MODEL": "qwen3.5-4b-mlx"
      }
    }
  }
}
```
Verify in Antigravity under **Additional Options (...) > MCP Servers** that `local-triage` connects and exposes `summarize_file_for_task`.

### Step 2: Expand Tier-1 Triage Toolset
- Add `filter_log_for_issue` for collapsing noisy Gradle / Android Studio / test logs into root-cause excerpts.
- Add a lightweight multi-file relevance filter to rank candidate files before handing line ranges to Tier 3.
