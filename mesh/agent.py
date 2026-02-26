"""
Node Agent — Runs on every Mac in the LFM2.5 inference mesh.

Responsibilities:
  - Advertise this node via mDNS (Bonjour)
  - Send heartbeat with resource stats to mesh peers
  - Accept and execute inference tasks from the orchestrator
  - Monitor local MLX server health
  - Serve the cluster dashboard UI
  - Integrate priority scheduler + resilience manager

Usage:
    python -m mesh --name Mac-1 --mlx-port 8080 --mesh-port 5200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import platform
import time
import uuid

import httpx
import psutil
from aiohttp import web

from .config import (
    MESH_PORT, MLX_PORT, HEARTBEAT_INTERVAL, MODEL,
)
from .discovery import MeshDiscovery
from .models import NodeInfo, Task, TaskStatus, Tier, ClusterState, RegisteredApp
from .priority import PriorityScheduler
from .orchestrator import TaskOrchestrator
from .resilience import ResilienceManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("mesh.agent")

DASHBOARD_DIR = pathlib.Path(__file__).parent / "dashboard"


class NodeAgent:
    """Agent process running on each Mac in the mesh."""

    def __init__(
        self,
        name: str | None = None,
        mlx_port: int = MLX_PORT,
        mesh_port: int = MESH_PORT,
    ):
        self.node_id = str(uuid.uuid4())[:8]
        self.name = name or f"{platform.node().split('.')[0]}"
        self.mlx_port = mlx_port
        self.mesh_port = mesh_port

        # Self node info
        self.node_info = NodeInfo(
            node_id=self.node_id,
            name=self.name,
            host="0.0.0.0",
            port=self.mlx_port,
        )

        # Cluster state (this node's view)
        self.state = ClusterState(controller_id=None)
        self.state.nodes[self.node_id] = self.node_info

        # Discovery
        self.discovery = MeshDiscovery(
            node_id=self.node_id,
            node_name=self.name,
            mesh_port=self.mesh_port,
            mlx_port=self.mlx_port,
            on_node_added=self._on_peer_discovered,
            on_node_removed=self._on_peer_lost,
        )

        # Priority scheduler
        self.scheduler = PriorityScheduler()

        # Task orchestrator
        self.orchestrator = TaskOrchestrator(self.state, self.scheduler)

        # Resilience manager
        self.resilience = ResilienceManager(self.state, self.node_id)

        # SSE subscribers for dashboard
        self._sse_queues: list[asyncio.Queue] = []

        # Background tasks
        self._bg_tasks: list[asyncio.Task] = []

    # ── Lifecycle ─────────────────────────────────────────────────

    async def start(self, app: web.Application):
        """Called on app startup."""
        self.node_info.host = MeshDiscovery._get_local_ip()

        await self.discovery.start()
        await self.orchestrator.start()
        await self.resilience.start()

        self._bg_tasks.append(asyncio.create_task(self._heartbeat_loop()))
        self._bg_tasks.append(asyncio.create_task(self._mlx_health_loop()))

        # Elect self as initial leader
        self.resilience.elect_leader()

        log.info(
            f"🚀 Mesh node '{self.name}' ({self.node_id}) started on "
            f"{self.node_info.host}:{self.mesh_port}"
        )
        log.info(f"📊 Dashboard: http://{self.node_info.host}:{self.mesh_port}/mesh/dashboard")

    async def stop(self, app: web.Application):
        """Called on app cleanup."""
        await self.orchestrator.stop()
        await self.resilience.stop()
        for t in self._bg_tasks:
            t.cancel()
        await self.discovery.stop()
        log.info(f"🛑 Node agent '{self.name}' stopped")

    # ── Peer Callbacks ────────────────────────────────────────────

    async def _on_peer_discovered(self, node: NodeInfo):
        self.state.nodes[node.node_id] = node
        self.resilience.elect_leader()
        await self._broadcast_event("node_joined", node.to_dict())

    async def _on_peer_lost(self, node: NodeInfo):
        self.state.nodes.pop(node.node_id, None)
        self.resilience.elect_leader()
        await self._broadcast_event("node_left", {
            "node_id": node.node_id, "name": node.name
        })

    # ── Background Loops ──────────────────────────────────────────

    async def _heartbeat_loop(self):
        while True:
            try:
                mem = psutil.virtual_memory()
                self.node_info.cpu_percent = psutil.cpu_percent(interval=0.5)
                self.node_info.memory_total_gb = mem.total / (1024 ** 3)
                self.node_info.memory_used_gb = mem.used / (1024 ** 3)
                self.node_info.last_heartbeat = time.time()

                await self._broadcast_event("heartbeat", self.node_info.to_dict())

                for nid, peer in list(self.state.nodes.items()):
                    if nid == self.node_id:
                        continue
                    try:
                        async with httpx.AsyncClient(timeout=3) as client:
                            await client.post(
                                f"http://{peer.host}:{self.mesh_port}/mesh/heartbeat",
                                json=self.node_info.to_dict(),
                            )
                    except Exception:
                        pass
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning(f"Heartbeat error: {e}")
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    async def _mlx_health_loop(self):
        while True:
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    resp = await client.get(
                        f"http://127.0.0.1:{self.mlx_port}/v1/models"
                    )
                    if resp.status_code == 200:
                        if not self.node_info.healthy:
                            log.info(f"✅ Local MLX server healthy on :{self.mlx_port}")
                        self.node_info.healthy = True
                        self.node_info.gpu_active = True
                        self.node_info.last_error = ""
                    else:
                        self.node_info.healthy = False
                        self.node_info.last_error = f"HTTP {resp.status_code}"
            except Exception as e:
                if self.node_info.healthy:
                    log.warning(f"❌ Local MLX unreachable: {e}")
                self.node_info.healthy = False
                self.node_info.gpu_active = False
                self.node_info.last_error = str(e)[:80]
            await asyncio.sleep(5.0)

    # ── SSE Broadcasting ──────────────────────────────────────────

    async def _broadcast_event(self, event_type: str, data: dict):
        message = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
        dead = []
        for i, queue in enumerate(self._sse_queues):
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                dead.append(i)
        for i in reversed(dead):
            self._sse_queues.pop(i)

    # ── HTTP Handlers ─────────────────────────────────────────────

    async def handle_status(self, request: web.Request) -> web.Response:
        """GET /mesh/status"""
        data = self.state.to_dict()
        data["orchestrator"] = self.orchestrator.to_dict()
        data["resilience"] = self.resilience.to_dict()
        return web.json_response(
            data, headers={"Access-Control-Allow-Origin": "*"}
        )

    async def handle_heartbeat(self, request: web.Request) -> web.Response:
        """POST /mesh/heartbeat"""
        data = await request.json()
        peer_id = data.get("node_id")
        if peer_id and peer_id != self.node_id:
            if peer_id in self.state.nodes:
                node = self.state.nodes[peer_id]
                for k in ("cpu_percent", "memory_total_gb", "memory_used_gb",
                           "active_tasks", "total_tasks", "total_tokens",
                           "avg_tok_s"):
                    setattr(node, k, data.get(k, 0))
                node.healthy = data.get("healthy", False)
                node.last_heartbeat = time.time()
            else:
                node = NodeInfo(
                    node_id=peer_id,
                    name=data.get("name", peer_id),
                    host=request.remote or data.get("host", "unknown"),
                    port=data.get("port", 8080),
                    healthy=data.get("healthy", False),
                    cpu_percent=data.get("cpu_percent", 0),
                    memory_total_gb=data.get("memory_total_gb", 0),
                    memory_used_gb=data.get("memory_used_gb", 0),
                )
                node.last_heartbeat = time.time()
                self.state.nodes[peer_id] = node
                log.info(f"🟢 Auto-registered peer: {node.name}")
        return web.json_response({"ok": True})

    async def handle_exec_task(self, request: web.Request) -> web.StreamResponse:
        """POST /mesh/exec — Execute inference task on local MLX."""
        data = await request.json()
        messages = data.get("messages", [])
        params = data.get("parameters", {})
        task_id = data.get("task_id", "unknown")
        stream = data.get("stream", False)

        self.node_info.active_tasks += 1
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                if stream:
                    response = web.StreamResponse(
                        status=200,
                        headers={
                            "Content-Type": "text/event-stream",
                            "Cache-Control": "no-cache",
                            "Access-Control-Allow-Origin": "*",
                            "X-Mesh-Node": self.name,
                        },
                    )
                    await response.prepare(request)
                    async with client.stream(
                        "POST",
                        f"http://127.0.0.1:{self.mlx_port}/v1/chat/completions",
                        json={"model": MODEL, "messages": messages, "stream": True, **params},
                    ) as resp:
                        async for chunk in resp.aiter_bytes():
                            await response.write(chunk)
                    await response.write_eof()
                    self.node_info.total_tasks += 1
                    return response
                else:
                    resp = await client.post(
                        f"http://127.0.0.1:{self.mlx_port}/v1/chat/completions",
                        json={"model": MODEL, "messages": messages, "stream": False, **params},
                    )
                    result = resp.json()
                    tokens = result.get("usage", {}).get("completion_tokens", 0)
                    self.node_info.total_tasks += 1
                    self.node_info.total_tokens += tokens
                    return web.json_response(
                        result,
                        headers={
                            "Access-Control-Allow-Origin": "*",
                            "X-Mesh-Node": self.name,
                        },
                    )
        except Exception as e:
            log.error(f"Task {task_id} failed: {e}")
            return web.json_response(
                {"error": str(e)}, status=500,
                headers={"Access-Control-Allow-Origin": "*"},
            )
        finally:
            self.node_info.active_tasks -= 1

    async def handle_nodes(self, request: web.Request) -> web.Response:
        """GET /mesh/nodes"""
        nodes = {k: v.to_dict() for k, v in self.state.nodes.items()}
        return web.json_response(
            nodes, headers={"Access-Control-Allow-Origin": "*"}
        )

    async def handle_register_app(self, request: web.Request) -> web.Response:
        """POST /mesh/register_app — Register an app with a priority tier."""
        data = await request.json()
        app = self.scheduler.register_app(
            app_id=data.get("app_id", str(uuid.uuid4())[:8]),
            name=data.get("name", "Unknown"),
            tier=data.get("tier", 2),
        )
        self.state.apps[app.app_id] = app
        await self._broadcast_event("app_registered", app.to_dict())
        return web.json_response(
            {"status": "registered", "app": app.to_dict()},
            headers={"Access-Control-Allow-Origin": "*"},
        )

    async def handle_set_tier(self, request: web.Request) -> web.Response:
        """POST /mesh/set_tier — Change an app's priority tier."""
        data = await request.json()
        ok = self.scheduler.set_tier(data.get("app_id", ""), data.get("tier", 2))
        if ok:
            app = self.scheduler.apps[data["app_id"]]
            self.state.apps[app.app_id] = app
            return web.json_response(
                {"status": "updated", "app": app.to_dict()},
                headers={"Access-Control-Allow-Origin": "*"},
            )
        return web.json_response(
            {"error": "App not found"}, status=404,
            headers={"Access-Control-Allow-Origin": "*"},
        )

    async def handle_drain(self, request: web.Request) -> web.Response:
        """POST /mesh/drain — Gracefully drain a node."""
        data = await request.json()
        result = await self.resilience.drain_node(data.get("node_id", ""))
        return web.json_response(
            result, headers={"Access-Control-Allow-Origin": "*"}
        )

    async def handle_rebalance(self, request: web.Request) -> web.Response:
        """POST /mesh/rebalance — Re-elect leader and rebalance."""
        leader = self.resilience.elect_leader()
        return web.json_response(
            {"status": "rebalanced", "new_leader": leader},
            headers={"Access-Control-Allow-Origin": "*"},
        )

    async def handle_sse(self, request: web.Request) -> web.StreamResponse:
        """GET /mesh/events — SSE stream."""
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
            },
        )
        await response.prepare(request)

        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._sse_queues.append(queue)

        init_data = f"event: init\ndata: {json.dumps(self.state.to_dict())}\n\n"
        await response.write(init_data.encode())

        try:
            while True:
                msg = await queue.get()
                await response.write(msg.encode())
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        finally:
            if queue in self._sse_queues:
                self._sse_queues.remove(queue)
        return response

    async def handle_dashboard(self, request: web.Request) -> web.Response:
        """GET /mesh/dashboard — Serve the cluster dashboard UI."""
        html_path = DASHBOARD_DIR / "index.html"
        if html_path.exists():
            return web.Response(
                text=html_path.read_text(),
                content_type="text/html",
            )
        return web.Response(text="Dashboard not found", status=404)

    async def handle_options(self, request: web.Request) -> web.Response:
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Max-Age": "86400",
            },
        )

    async def handle_root(self, request: web.Request) -> web.Response:
        healthy = len(self.state.healthy_nodes)
        total = len(self.state.nodes)
        return web.Response(
            text=(
                f"LFM2.5 Mesh: {self.name} ({self.node_id})\n"
                f"Cluster: {healthy}/{total} nodes healthy\n"
                f"Leader: {self.state.controller_id}\n\n"
                f"Endpoints:\n"
                f"  GET  /mesh/dashboard      — Cluster dashboard\n"
                f"  GET  /mesh/status          — Full cluster state\n"
                f"  GET  /mesh/nodes           — Node list\n"
                f"  GET  /mesh/events          — SSE event stream\n"
                f"  POST /mesh/exec            — Execute task\n"
                f"  POST /mesh/heartbeat       — Peer heartbeat\n"
                f"  POST /mesh/register_app    — Register app + tier\n"
                f"  POST /mesh/set_tier        — Change app tier\n"
                f"  POST /mesh/drain           — Drain a node\n"
                f"  POST /mesh/rebalance       — Re-elect leader\n"
            ),
            content_type="text/plain",
        )

    # ── App Factory ───────────────────────────────────────────────

    def create_app(self) -> web.Application:
        app = web.Application()

        app.router.add_get("/", self.handle_root)
        app.router.add_get("/mesh/dashboard", self.handle_dashboard)
        app.router.add_get("/mesh/status", self.handle_status)
        app.router.add_get("/mesh/nodes", self.handle_nodes)
        app.router.add_get("/mesh/events", self.handle_sse)
        app.router.add_post("/mesh/heartbeat", self.handle_heartbeat)
        app.router.add_post("/mesh/exec", self.handle_exec_task)
        app.router.add_post("/mesh/register_app", self.handle_register_app)
        app.router.add_post("/mesh/set_tier", self.handle_set_tier)
        app.router.add_post("/mesh/drain", self.handle_drain)
        app.router.add_post("/mesh/rebalance", self.handle_rebalance)
        app.router.add_route("OPTIONS", "/{path:.*}", self.handle_options)

        app.on_startup.append(self.start)
        app.on_cleanup.append(self.stop)

        return app


# ── Entry Point ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LFM2.5 Mesh Node Agent")
    parser.add_argument("--name", default=None, help="Node name (default: hostname)")
    parser.add_argument("--mlx-port", type=int, default=MLX_PORT, help="Local MLX server port")
    parser.add_argument("--mesh-port", type=int, default=MESH_PORT, help="Mesh agent port")
    args = parser.parse_args()

    agent = NodeAgent(
        name=args.name,
        mlx_port=args.mlx_port,
        mesh_port=args.mesh_port,
    )

    log.info(f"Starting mesh agent on port {args.mesh_port}...")
    web.run_app(agent.create_app(), host="0.0.0.0", port=args.mesh_port, print=None)


if __name__ == "__main__":
    main()
