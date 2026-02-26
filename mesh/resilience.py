"""
Resilience — Failover, leader election, and task recovery.

Handles:
  - Detecting dead nodes (heartbeat timeout)
  - Reassigning tasks from dead nodes
  - Simple bully-algorithm leader election
  - Graceful node drain
"""

from __future__ import annotations

import asyncio
import logging
import time

from .config import HEARTBEAT_TIMEOUT
from .models import NodeInfo, Task, TaskStatus, ClusterState

log = logging.getLogger("mesh.resilience")


class ResilienceManager:
    """Manages failover, leader election, and task recovery."""

    def __init__(self, state: ClusterState, local_node_id: str):
        self.state = state
        self.local_node_id = local_node_id
        self._monitor_task: asyncio.Task | None = None
        self._running = False
        self._draining: set[str] = set()  # Nodes being drained

    async def start(self):
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        log.info("🛡️  Resilience manager started")

    async def stop(self):
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()

    # ── Leader Election ───────────────────────────────────────────

    def elect_leader(self) -> str | None:
        """
        Simple bully election — node with the most available memory wins.
        Tie-break: alphabetically highest node_id.
        """
        healthy = self.state.healthy_nodes
        if not healthy:
            return None

        # Score: available memory (higher = better)
        best = max(
            healthy,
            key=lambda n: (n.available_memory_gb, n.node_id),
        )

        old_leader = self.state.controller_id
        self.state.controller_id = best.node_id

        if old_leader != best.node_id:
            log.info(f"👑 New leader elected: {best.name} ({best.node_id})")

        # Mark in node info
        for n in self.state.nodes.values():
            n.is_controller = (n.node_id == best.node_id)

        return best.node_id

    # ── Dead Node Detection ───────────────────────────────────────

    async def _monitor_loop(self):
        """Periodically check for dead nodes and reassign tasks."""
        while self._running:
            try:
                now = time.time()
                dead_nodes = []

                for nid, node in list(self.state.nodes.items()):
                    if nid == self.local_node_id:
                        continue  # Skip self

                    age = now - node.last_heartbeat
                    if age > HEARTBEAT_TIMEOUT and node.healthy:
                        node.healthy = False
                        node.last_error = f"Heartbeat timeout ({age:.0f}s)"
                        dead_nodes.append(node)
                        log.warning(
                            f"💀 Node {node.name} unresponsive "
                            f"({age:.0f}s since last heartbeat)"
                        )

                # Reassign tasks from dead nodes
                for node in dead_nodes:
                    await self._reassign_tasks(node.node_id)

                # Re-elect leader if current leader is dead
                if self.state.controller_id:
                    leader = self.state.nodes.get(self.state.controller_id)
                    if not leader or not leader.healthy:
                        self.elect_leader()

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error(f"Monitor error: {e}")

            await asyncio.sleep(5.0)

    async def _reassign_tasks(self, dead_node_id: str):
        """Reassign all tasks from a dead node."""
        reassigned = 0
        for task in list(self.state.tasks.values()):
            if (
                task.assigned_node == dead_node_id
                and task.status == TaskStatus.RUNNING
            ):
                task.status = TaskStatus.PENDING
                task.assigned_node = None
                task.retries += 1
                task.error = f"Node {dead_node_id} failed"
                reassigned += 1

        if reassigned:
            log.info(
                f"🔄 Reassigned {reassigned} tasks from dead node {dead_node_id}"
            )

    # ── Drain ─────────────────────────────────────────────────────

    async def drain_node(self, node_id: str) -> dict:
        """Gracefully drain a node — stop new tasks, wait for active to finish."""
        node = self.state.nodes.get(node_id)
        if not node:
            return {"error": "Node not found"}

        self._draining.add(node_id)
        log.info(f"🚰 Draining node {node.name}...")

        # Wait for active tasks to complete (max 60s)
        for _ in range(60):
            active = sum(
                1 for t in self.state.tasks.values()
                if t.assigned_node == node_id and t.status == TaskStatus.RUNNING
            )
            if active == 0:
                break
            await asyncio.sleep(1)

        # Mark unhealthy so no new tasks get assigned
        node.healthy = False
        node.last_error = "Drained"
        self._draining.discard(node_id)

        log.info(f"✅ Node {node.name} drained")
        return {"status": "drained", "node": node.name}

    def is_draining(self, node_id: str) -> bool:
        return node_id in self._draining

    def to_dict(self) -> dict:
        return {
            "controller_id": self.state.controller_id,
            "draining_nodes": list(self._draining),
            "dead_nodes": [
                n.to_dict() for n in self.state.nodes.values()
                if not n.healthy and n.node_id != self.local_node_id
            ],
        }
