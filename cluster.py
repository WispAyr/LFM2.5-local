#!/usr/bin/env python3
"""
LFM2.5 Cluster Load Balancer — Distributes inference across multiple M4 Macs.

Runs an async HTTP proxy that round-robins requests across MLX server nodes,
with health checking, streaming passthrough, and automatic failover.

Usage:
    # Start with config file:
    python cluster.py

    # Start with custom config:
    python cluster.py --config cluster_config.json --port 5200

Architecture:
    Client → Cluster LB (:5200) → Mac 1 MLX (:8080)
                                 → Mac 2 MLX (:8080)
                                 → Mac 3 MLX (:8080)
                                 → Mac 4 MLX (:8080)

Each Mac runs:
    python3 -m mlx_lm.server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --port 8080 --host 0.0.0.0
"""

import argparse
import asyncio
import json
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web, ClientSession, ClientTimeout, ClientError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cluster")


# ── Node ──────────────────────────────────────────────────────────
@dataclass
class Node:
    name: str
    host: str
    port: int
    weight: int = 1
    healthy: bool = False
    active_requests: int = 0
    total_requests: int = 0
    total_tokens: int = 0
    total_generation_time: float = 0.0
    avg_tok_s: float = 0.0
    last_check: float = 0.0
    last_error: str = ""

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/v1"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "host": self.host,
            "port": self.port,
            "weight": self.weight,
            "healthy": self.healthy,
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "total_generation_time": round(self.total_generation_time, 2),
            "avg_tok_s": round(self.avg_tok_s, 1),
            "last_error": self.last_error,
        }


# ── Cluster ───────────────────────────────────────────────────────
class Cluster:
    def __init__(self, nodes: list[Node], health_interval: float = 5.0):
        self.nodes = nodes
        self.health_interval = health_interval
        self._rr_index = 0
        self._session: ClientSession | None = None
        self._health_task: asyncio.Task | None = None

    async def start(self):
        self._session = ClientSession(timeout=ClientTimeout(total=120))
        # Initial health check
        await self._check_all_nodes()
        # Start background health checks
        self._health_task = asyncio.create_task(self._health_loop())
        healthy = [n for n in self.nodes if n.healthy]
        log.info(
            f"Cluster started: {len(healthy)}/{len(self.nodes)} nodes healthy"
        )

    async def stop(self):
        if self._health_task:
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass
        if self._session:
            await self._session.close()

    def next_node(self) -> Node | None:
        """Weighted round-robin selection of the next healthy node."""
        healthy = [n for n in self.nodes if n.healthy]
        if not healthy:
            return None

        # Weighted round-robin: build expanded list based on weights
        weighted = []
        for node in healthy:
            weighted.extend([node] * node.weight)

        if not weighted:
            return None

        node = weighted[self._rr_index % len(weighted)]
        self._rr_index = (self._rr_index + 1) % len(weighted)
        return node

    def least_loaded_node(self) -> Node | None:
        """Select the healthy node with fewest active requests."""
        healthy = [n for n in self.nodes if n.healthy]
        if not healthy:
            return None
        return min(healthy, key=lambda n: n.active_requests)

    async def _check_node(self, node: Node):
        """Health check a single node."""
        try:
            async with self._session.get(
                f"{node.api_url}/models",
                timeout=ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    if not node.healthy:
                        log.info(f"✅ {node.name} ({node.host}:{node.port}) is UP")
                    node.healthy = True
                    node.last_error = ""
                else:
                    if node.healthy:
                        log.warning(
                            f"⚠️  {node.name} returned {resp.status}"
                        )
                    node.healthy = False
                    node.last_error = f"HTTP {resp.status}"
        except Exception as e:
            if node.healthy:
                log.warning(f"❌ {node.name} is DOWN: {e}")
            node.healthy = False
            node.last_error = str(e)
        node.last_check = time.time()

    async def _check_all_nodes(self):
        await asyncio.gather(*[self._check_node(n) for n in self.nodes])

    async def _health_loop(self):
        while True:
            await asyncio.sleep(self.health_interval)
            await self._check_all_nodes()

    def status(self) -> dict:
        healthy = [n for n in self.nodes if n.healthy]
        return {
            "cluster": {
                "total_nodes": len(self.nodes),
                "healthy_nodes": len(healthy),
                "total_requests": sum(n.total_requests for n in self.nodes),
                "active_requests": sum(n.active_requests for n in self.nodes),
            },
            "nodes": [n.to_dict() for n in self.nodes],
        }


# ── HTTP Handlers ─────────────────────────────────────────────────
class ClusterApp:
    def __init__(self, cluster: Cluster):
        self.cluster = cluster

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        """Proxy any /v1/* request to a backend node."""
        # Pick a node (least-loaded for POST, round-robin for GET)
        if request.method == "POST":
            node = self.cluster.least_loaded_node()
        else:
            node = self.cluster.next_node()

        if not node:
            return web.json_response(
                {"error": "No healthy nodes available"},
                status=503,
            )

        # Build target URL
        target = f"{node.base_url}{request.path}"
        if request.query_string:
            target += f"?{request.query_string}"

        # Read request body
        body = await request.read() if request.can_read_body else None

        # Check if this is a streaming request
        is_streaming = False
        if body:
            try:
                payload = json.loads(body)
                is_streaming = payload.get("stream", False)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        # Forward headers (strip hop-by-hop)
        headers = {}
        for key, value in request.headers.items():
            if key.lower() not in (
                "host", "transfer-encoding", "connection",
                "keep-alive", "upgrade",
            ):
                headers[key] = value

        node.active_requests += 1
        node.total_requests += 1
        start_time = time.time()

        try:
            async with self.cluster._session.request(
                method=request.method,
                url=target,
                headers=headers,
                data=body,
                timeout=ClientTimeout(total=120),
            ) as resp:
                if is_streaming:
                    return await self._stream_response(resp, request, node)
                else:
                    return await self._buffer_response(resp, node, start_time)
        except ClientError as e:
            node.last_error = str(e)
            log.error(f"Proxy error to {node.name}: {e}")
            return web.json_response(
                {"error": f"Backend error: {e}"}, status=502
            )
        finally:
            node.active_requests -= 1

    async def _stream_response(
        self, resp, request: web.Request, node: Node
    ) -> web.StreamResponse:
        """Stream SSE response from backend to client."""
        stream = web.StreamResponse(
            status=resp.status,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "X-Cluster-Node": node.name,
            },
        )
        await stream.prepare(request)

        token_count = 0
        stream_start = time.time()
        async for chunk in resp.content.iter_any():
            await stream.write(chunk)
            # Count tokens from SSE data
            for line in chunk.decode("utf-8", errors="ignore").split("\n"):
                if line.startswith("data: ") and line.strip() != "data: [DONE]":
                    try:
                        data = json.loads(line[6:])
                        choices = data.get("choices", [])
                        if choices and choices[0].get("delta", {}).get("content"):
                            token_count += 1
                    except (json.JSONDecodeError, KeyError):
                        pass

        elapsed = time.time() - stream_start
        node.total_tokens += token_count
        if elapsed > 0:
            node.total_generation_time += elapsed
        if node.total_generation_time > 0:
            node.avg_tok_s = node.total_tokens / node.total_generation_time

        await stream.write_eof()
        return stream

    async def _buffer_response(self, resp, node: Node, start_time: float) -> web.Response:
        """Buffer and return non-streaming response, tracking token stats."""
        body = await resp.read()
        elapsed = time.time() - start_time

        # Parse usage for token tracking
        try:
            data = json.loads(body)
            completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
            if completion_tokens > 0:
                node.total_tokens += completion_tokens
                if elapsed > 0:
                    node.total_generation_time += elapsed
                if node.total_generation_time > 0:
                    node.avg_tok_s = node.total_tokens / node.total_generation_time
        except (json.JSONDecodeError, KeyError):
            pass

        headers = {
            "Access-Control-Allow-Origin": "*",
            "X-Cluster-Node": node.name,
        }
        content_type = resp.headers.get("Content-Type", "application/json")
        return web.Response(
            status=resp.status,
            body=body,
            content_type=content_type,
            headers=headers,
        )

    async def handle_options(self, request: web.Request) -> web.Response:
        """Handle CORS preflight."""
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
                "Access-Control-Max-Age": "86400",
            },
        )

    async def handle_status(self, request: web.Request) -> web.Response:
        """Return cluster status as JSON."""
        return web.json_response(
            self.cluster.status(),
            headers={"Access-Control-Allow-Origin": "*"},
        )

    async def handle_root(self, request: web.Request) -> web.Response:
        """Welcome page."""
        status = self.cluster.status()
        healthy = status["cluster"]["healthy_nodes"]
        total = status["cluster"]["total_nodes"]
        return web.Response(
            text=(
                f"LFM2.5 Cluster Load Balancer\n"
                f"Nodes: {healthy}/{total} healthy\n"
                f"API:   /v1/chat/completions\n"
                f"Status: /cluster/status\n"
            ),
            content_type="text/plain",
        )

    def create_app(self) -> web.Application:
        app = web.Application()
        # CORS preflight for all /v1 routes
        app.router.add_route("OPTIONS", "/v1/{path:.*}", self.handle_options)
        # Proxy all /v1 routes
        app.router.add_route("GET", "/v1/{path:.*}", self.handle_proxy)
        app.router.add_route("POST", "/v1/{path:.*}", self.handle_proxy)
        # Cluster management
        app.router.add_get("/cluster/status", self.handle_status)
        app.router.add_get("/", self.handle_root)
        # Lifecycle
        app.on_startup.append(lambda _: self.cluster.start())
        app.on_cleanup.append(lambda _: self.cluster.stop())
        return app


# ── Config Loading ────────────────────────────────────────────────
def load_config(config_path: str) -> list[Node]:
    """Load nodes from cluster_config.json."""
    path = Path(config_path)
    if not path.exists():
        log.warning(f"Config {config_path} not found, using localhost:8080")
        return [Node(name="local", host="127.0.0.1", port=8080)]

    with open(path) as f:
        config = json.load(f)

    nodes = []
    for i, entry in enumerate(config.get("nodes", [])):
        nodes.append(
            Node(
                name=entry.get("name", f"node-{i+1}"),
                host=entry.get("host", "127.0.0.1"),
                port=entry.get("port", 8080),
                weight=entry.get("weight", 1),
            )
        )

    if not nodes:
        log.warning("No nodes in config, using localhost:8080")
        return [Node(name="local", host="127.0.0.1", port=8080)]

    return nodes


# ── Entry Point ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="LFM2.5 Cluster Load Balancer"
    )
    parser.add_argument(
        "--config", default="cluster_config.json",
        help="Path to cluster config file (default: cluster_config.json)",
    )
    parser.add_argument(
        "--port", type=int, default=5200,
        help="Load balancer port (default: 5200)",
    )
    parser.add_argument(
        "--host", default="0.0.0.0",
        help="Load balancer bind address (default: 0.0.0.0)",
    )
    args = parser.parse_args()

    nodes = load_config(args.config)
    log.info(f"Loaded {len(nodes)} nodes from config:")
    for n in nodes:
        log.info(f"  • {n.name}: {n.host}:{n.port} (weight={n.weight})")

    cluster = Cluster(nodes)
    app = ClusterApp(cluster)

    log.info(f"Starting load balancer on http://{args.host}:{args.port}")
    web.run_app(app.create_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
