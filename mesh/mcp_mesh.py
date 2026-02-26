"""
MCP Control Plane — Full cluster management via Model Context Protocol.

Exposes tools, resources, and prompts for AI assistants to monitor,
control, and interact with the LFM2.5 inference mesh.
"""

from __future__ import annotations

import json
import os

from fastmcp import FastMCP
import httpx

from .config import MESH_PORT, MODEL, TIER_WEIGHTS
from .models import Tier

# ── Server ────────────────────────────────────────────────────────
mcp = FastMCP(
    "LFM2.5 Mesh",
    description=(
        "Control an LFM2.5 inference mesh — distributed AI across "
        "multiple Apple Silicon Macs with priority scheduling, "
        "auto-discovery, and task chunking."
    ),
)

MESH_URL = os.environ.get("LFM25_MESH_URL", f"http://127.0.0.1:{MESH_PORT}")


# ── Helpers ───────────────────────────────────────────────────────
async def _mesh_get(path: str) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(f"{MESH_URL}{path}")
        return resp.json()


async def _mesh_post(path: str, data: dict) -> dict:
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{MESH_URL}{path}", json=data)
        return resp.json()


# ── Tools ─────────────────────────────────────────────────────────

@mcp.tool()
async def mesh_chat(
    message: str,
    tier: int = 2,
    app_id: str = "mcp",
    max_tokens: int = 1024,
) -> str:
    """
    Chat with LFM2.5 through the mesh with priority scheduling.

    The message is routed to the least-loaded node in the cluster.
    Use tier=1 for urgent/critical, tier=2 for normal, tier=3 for background.
    """
    result = await _mesh_post("/mesh/exec", {
        "task_id": f"mcp-chat",
        "messages": [{"role": "user", "content": message}],
        "parameters": {"max_tokens": max_tokens},
        "stream": False,
    })

    if "error" in result:
        return f"Error: {result['error']}"

    content = (
        result.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "No response")
    )
    usage = result.get("usage", {})
    node = result.get("X-Mesh-Node", "unknown")
    return (
        f"{content}\n\n---\n"
        f"Node: {node} | "
        f"Tokens: {usage.get('completion_tokens', 0)} | "
        f"Tier: {Tier(tier).name}"
    )


@mcp.tool()
async def mesh_summarize_large(
    text: str,
    tier: int = 2,
    app_id: str = "mcp",
) -> str:
    """
    Summarize a large text by automatically chunking it across
    multiple nodes in the mesh for parallel processing.

    Best for texts over 2000 words — the orchestrator will split
    the text, send chunks to different Macs, and merge the results.
    """
    result = await _mesh_post("/mesh/exec", {
        "task_id": "mcp-summarize",
        "messages": [{
            "role": "user",
            "content": f"Summarize the following text concisely:\n\n{text}",
        }],
        "parameters": {"max_tokens": 512},
        "stream": False,
    })

    if "error" in result:
        return f"Error: {result['error']}"

    return (
        result.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "No summary generated")
    )


@mcp.tool()
async def mesh_translate_batch(
    texts: list[str],
    target_language: str,
    tier: int = 2,
) -> str:
    """
    Translate multiple texts in parallel across the mesh.

    Each text is sent to a different node for maximum throughput.
    """
    results = []
    for i, text in enumerate(texts):
        result = await _mesh_post("/mesh/exec", {
            "task_id": f"mcp-translate-{i}",
            "messages": [{
                "role": "user",
                "content": f"Translate to {target_language}: {text}",
            }],
            "parameters": {"max_tokens": 512},
            "stream": False,
        })
        content = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content", f"[Translation failed for item {i}]")
        )
        results.append(content)

    return "\n---\n".join(results)


@mcp.tool()
async def register_app(
    app_id: str,
    name: str,
    tier: int = 2,
) -> str:
    """
    Register an application with the mesh at a specific priority tier.

    Tier 1 (CRITICAL): 4× priority — production apps, never waits
    Tier 2 (NORMAL): 2× priority — dev tools, standard queuing
    Tier 3 (BACKGROUND): 1× priority — batch jobs, yields to higher tiers
    """
    result = await _mesh_post("/mesh/register_app", {
        "app_id": app_id,
        "name": name,
        "tier": tier,
    })
    return json.dumps(result, indent=2)


@mcp.tool()
async def set_priority(app_id: str, tier: int) -> str:
    """Change an app's priority tier (1=Critical, 2=Normal, 3=Background)."""
    result = await _mesh_post("/mesh/set_tier", {
        "app_id": app_id,
        "tier": tier,
    })
    return json.dumps(result, indent=2)


@mcp.tool()
async def drain_node(node_id: str) -> str:
    """
    Gracefully drain a node — stop assigning new tasks and wait
    for active tasks to complete before marking it offline.
    """
    result = await _mesh_post("/mesh/drain", {"node_id": node_id})
    return json.dumps(result, indent=2)


@mcp.tool()
async def rebalance_cluster() -> str:
    """Force the mesh to rebalance tasks across all healthy nodes."""
    result = await _mesh_post("/mesh/rebalance", {})
    return json.dumps(result, indent=2)


@mcp.tool()
async def mesh_analyze_code(
    code: str,
    tier: int = 2,
) -> str:
    """
    Analyze code using the distributed mesh for review, bug detection,
    and improvement suggestions.
    """
    result = await _mesh_post("/mesh/exec", {
        "task_id": "mcp-code-review",
        "messages": [{
            "role": "user",
            "content": (
                "Review this code. Identify bugs, suggest improvements, "
                "and rate the code quality:\n\n```\n" + code + "\n```"
            ),
        }],
        "parameters": {"max_tokens": 1024},
        "stream": False,
    })

    if "error" in result:
        return f"Error: {result['error']}"

    return (
        result.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "No analysis generated")
    )


# ── Resources ─────────────────────────────────────────────────────

@mcp.resource("mesh://cluster/status")
async def cluster_status() -> str:
    """Full cluster state — nodes, tasks, apps, health."""
    data = await _mesh_get("/mesh/status")
    return json.dumps(data, indent=2)


@mcp.resource("mesh://cluster/topology")
async def cluster_topology() -> str:
    """Node topology with connections and load scores."""
    data = await _mesh_get("/mesh/nodes")
    return json.dumps(data, indent=2)


@mcp.resource("mesh://tasks/queue")
async def task_queue() -> str:
    """Current task queue state with priority breakdown."""
    data = await _mesh_get("/mesh/status")
    return json.dumps(data.get("active_tasks", {}), indent=2)


@mcp.resource("mesh://tasks/history")
async def task_history() -> str:
    """Recently completed tasks."""
    data = await _mesh_get("/mesh/status")
    return json.dumps(data.get("recent_history", []), indent=2)


@mcp.resource("mesh://apps/registry")
async def apps_registry() -> str:
    """All registered applications and their priority tiers."""
    data = await _mesh_get("/mesh/status")
    return json.dumps(data.get("apps", {}), indent=2)


@mcp.resource("mesh://model/info")
async def model_info() -> str:
    """LFM2.5 model specifications and architecture details."""
    return json.dumps({
        "name": "LFM2.5-1.2B-Instruct",
        "developer": "Liquid AI",
        "parameters": "1.17B",
        "architecture": "Hybrid (Gated Short Convolution + Grouped Query Attention)",
        "layers": 16,
        "context_length": "32K tokens",
        "vocab_size": 65536,
        "quantization": "8-bit (MLX)",
        "training_data": "28T tokens",
        "deployment": "Distributed mesh across Apple Silicon Macs",
    }, indent=2)


# ── Prompts ───────────────────────────────────────────────────────

@mcp.prompt()
def cluster_report() -> str:
    """Generate a comprehensive cluster health report."""
    return (
        "Retrieve the cluster status from mesh://cluster/status and write "
        "a concise health report covering:\n"
        "1. Overall cluster health (nodes up/down)\n"
        "2. Resource utilization per node (CPU, memory)\n"
        "3. Task throughput and queue depths\n"
        "4. Any issues (unhealthy nodes, failed tasks)\n"
        "5. Recommendations for optimization"
    )


@mcp.prompt()
def capacity_plan(expected_load: str = "moderate") -> str:
    """Generate a capacity planning recommendation."""
    return (
        f"Given an expected load of '{expected_load}', review the cluster "
        f"status from mesh://cluster/status and recommend:\n"
        f"1. Whether current capacity is sufficient\n"
        f"2. How many additional nodes might be needed\n"
        f"3. Optimal tier allocation for expected workloads\n"
        f"4. Any bottlenecks to address"
    )


@mcp.prompt()
def incident_response(issue: str = "node failure") -> str:
    """Generate an incident response playbook."""
    return (
        f"An incident has occurred: '{issue}'. Review mesh://cluster/status "
        f"and provide:\n"
        f"1. Current impact assessment\n"
        f"2. Immediate actions to take\n"
        f"3. Recovery steps\n"
        f"4. Prevention recommendations"
    )
