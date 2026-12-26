"""End-to-end MCP stdio + LM Studio smoke test.

Run with:
    .venv/bin/python scripts/smoke_test.py
"""

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import server

REPO_ROOT = Path(__file__).resolve().parent.parent


def check_models_endpoint(base_url: str, target_model: str) -> list[str]:
    url = f"{base_url.rstrip('/')}/models"
    with urllib.request.urlopen(url, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    ids = [m["id"] for m in payload.get("data", []) if "id" in m]
    print(f"[1/3] Models at {url}: {ids}")
    if target_model not in ids:
        raise RuntimeError(f"Target model '{target_model}' not found in {ids}")
    return ids


async def run_mcp_stdio_smoke(target_file: Path, task: str) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(REPO_ROOT / "server.py")],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            print(f"[2/3] MCP stdio tools registered: {tool_names}")
            if "summarize_file_for_task" not in tool_names:
                raise RuntimeError("summarize_file_for_task not registered")

            t0 = time.perf_counter()
            result = await session.call_tool(
                "summarize_file_for_task",
                arguments={
                    "file_path": str(target_file),
                    "task_description": task,
                },
            )
            elapsed = time.perf_counter() - t0

            text = "\n".join(
                block.text for block in result.content if hasattr(block, "text")
            )
            print(f"[3/3] Tool call completed in {elapsed:.2f}s (is_error={result.is_error})")
            if "<think>" in text:
                print("WARNING: '<think>' tag appeared in output!")
            print("--- Output ---")
            print(text)
            print("--------------")
            if result.is_error or text.startswith("Error:"):
                raise RuntimeError(f"Tool returned error: {text}")


def main() -> None:
    cfg = server.get_config()
    check_models_endpoint(str(cfg["base_url"]), str(cfg["model"]))
    asyncio.run(
        run_mcp_stdio_smoke(
            target_file=REPO_ROOT / "server.py",
            task="Find where environment variables control the base URL, model, and timeout.",
        )
    )


if __name__ == "__main__":
    main()
