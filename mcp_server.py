#!/usr/bin/env python3
"""
LFM2.5 MCP Server — Exposes the local LFM2.5 model as MCP tools, resources, and prompts.

Tools like OpenClaw, Claude Desktop, and Cursor can call these tools to
run inference on your local LFM2.5-1.2B-Instruct model via the MLX server.

Usage:
    # stdio transport (for Claude Desktop / Cursor):
    python mcp_server.py

    # HTTP transport (for OpenClaw / network access):
    fastmcp run mcp_server.py:mcp --transport http --port 5100

Prerequisites:
    MLX server must be running:
    python3 -m mlx_lm.server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --port 8080
"""

from fastmcp import FastMCP
import httpx
import json
import os

# ── Config ────────────────────────────────────────────────────────
# Auto-detect: use cluster LB if available, otherwise direct MLX
MLX_BASE = os.environ.get("LFM25_API", "http://localhost:8080/v1")
CLUSTER_URL = os.environ.get("LFM25_CLUSTER", "http://localhost:5200")
MODEL = "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit"

mcp = FastMCP(
    "LFM2.5",
    instructions=(
        "You have access to a local LFM2.5-1.2B-Instruct model running on-device via MLX. "
        "Use the tools below to run inference. The model is fast (~120 tok/s on Apple Silicon) "
        "but relatively small (1.2B params), so it works best for concise tasks."
    ),
)


# ── Helper ────────────────────────────────────────────────────────
async def _complete(
    messages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> dict:
    """Send a chat completion request to the MLX server."""
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{MLX_BASE}/chat/completions",
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {"content": content, "usage": usage}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TOOLS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@mcp.tool
async def chat(
    message: str,
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> str:
    """
    Send a message to LFM2.5 and get a response.

    Use this for general-purpose questions, reasoning, writing,
    brainstorming, or any task you'd ask a language model.

    Args:
        message: The message or question to send.
        temperature: Creativity level (0.0 = deterministic, 1.0 = creative). Default 0.1.
        max_tokens: Maximum response length in tokens. Default 512.
    """
    result = await _complete(
        messages=[{"role": "user", "content": message}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return result["content"]


@mcp.tool
async def summarize(text: str, max_length: int = 100) -> str:
    """
    Summarize a piece of text using LFM2.5.

    Args:
        text: The text to summarize.
        max_length: Approximate maximum length of the summary in words. Default 100.
    """
    result = await _complete(
        messages=[
            {
                "role": "user",
                "content": (
                    f"Summarize the following text in approximately {max_length} words. "
                    f"Be concise and capture the key points.\n\n{text}"
                ),
            }
        ],
        max_tokens=max(256, max_length * 2),
    )
    return result["content"]


@mcp.tool
async def analyze_code(code: str, language: str = "python") -> str:
    """
    Analyze, review, or explain a code snippet using LFM2.5.

    Returns a brief analysis covering: purpose, potential issues,
    and suggestions for improvement.

    Args:
        code: The code snippet to analyze.
        language: The programming language. Default "python".
    """
    result = await _complete(
        messages=[
            {
                "role": "user",
                "content": (
                    f"Analyze this {language} code. Explain what it does, "
                    f"identify any potential issues or bugs, and suggest improvements.\n\n"
                    f"```{language}\n{code}\n```"
                ),
            }
        ],
        max_tokens=768,
    )
    return result["content"]


@mcp.tool
async def translate(text: str, target_language: str) -> str:
    """
    Translate text into a target language using LFM2.5.

    Args:
        text: The text to translate.
        target_language: The language to translate into (e.g. "French", "Spanish", "Japanese").
    """
    result = await _complete(
        messages=[
            {
                "role": "user",
                "content": (
                    f"Translate the following text into {target_language}. "
                    f"Output only the translation, nothing else.\n\n{text}"
                ),
            }
        ],
        max_tokens=512,
    )
    return result["content"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RESOURCES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@mcp.resource("lfm25://model/info")
async def model_info() -> str:
    """Detailed information about the LFM2.5 model architecture and capabilities."""
    return json.dumps(
        {
            "name": "LFM2.5-1.2B-Instruct",
            "developer": "Liquid AI",
            "parameters": "1.17B",
            "architecture": {
                "type": "Hybrid (NOT a Transformer)",
                "layers": 16,
                "components": [
                    "10× Gated Short Convolution",
                    "6× Grouped Query Attention",
                ],
            },
            "context_length": 32768,
            "vocabulary_size": 65536,
            "training_data": "28 trillion tokens",
            "quantization": "8-bit (MLX)",
            "runtime": "MLX on Apple Silicon",
            "typical_speed": "~120 tok/s on M-series Mac",
            "strengths": [
                "Fast local inference",
                "Good at summarization and code",
                "Privacy-preserving (fully on-device)",
                "Low memory footprint (~1.5 GB)",
            ],
            "limitations": [
                "1.2B params — best for concise tasks",
                "Not suitable for very long-form generation",
                "English-primary (multilingual with reduced quality)",
            ],
        },
        indent=2,
    )


@mcp.resource("lfm25://server/status")
async def server_status() -> str:
    """Check if the MLX server is running and responsive."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{MLX_BASE}/models")
            if resp.status_code == 200:
                models = resp.json()
                return json.dumps(
                    {
                        "status": "online",
                        "endpoint": MLX_BASE,
                        "models": [m["id"] for m in models.get("data", [])],
                    },
                    indent=2,
                )
    except Exception as e:
        pass
    return json.dumps(
        {
            "status": "offline",
            "endpoint": MLX_BASE,
            "error": "MLX server not reachable. Start it with: python3 -m mlx_lm.server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --port 8080",
        },
        indent=2,
    )


@mcp.resource("lfm25://cluster/status")
async def cluster_status() -> str:
    """Check the status of the multi-Mac cluster load balancer."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{CLUSTER_URL}/cluster/status")
            if resp.status_code == 200:
                return resp.text
    except Exception:
        pass
    return json.dumps(
        {
            "status": "not_running",
            "message": "Cluster load balancer not running. Start with: python cluster.py",
        },
        indent=2,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROMPTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@mcp.prompt
def code_review(code: str, language: str = "python") -> str:
    """
    Generate a structured code review prompt for LFM2.5.

    Args:
        code: The code to review.
        language: The programming language.
    """
    return (
        f"Perform a thorough code review of this {language} code. "
        f"Structure your response as:\n\n"
        f"## Summary\nBrief overview of what the code does.\n\n"
        f"## Issues\nList any bugs, security concerns, or anti-patterns.\n\n"
        f"## Suggestions\nImprovements for readability, performance, or maintainability.\n\n"
        f"## Rating\nOverall quality score out of 10.\n\n"
        f"```{language}\n{code}\n```"
    )


@mcp.prompt
def explain_concept(concept: str) -> str:
    """
    Generate an ELI5-style explanation prompt.

    Args:
        concept: The concept to explain.
    """
    return (
        f'Explain "{concept}" in simple terms that a 10-year-old would understand. '
        f"Use analogies and examples. Keep it under 200 words."
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    mcp.run()
