"""Shared data models for the inference mesh."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


# ── Priority Tiers ────────────────────────────────────────────────
class Tier(IntEnum):
    CRITICAL = 1   # 4× weight — production apps, Claude Desktop
    NORMAL = 2     # 2× weight — Cursor, dev tools
    BACKGROUND = 3 # 1× weight — batch jobs, indexing


# ── Task Status ───────────────────────────────────────────────────
class TaskStatus:
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    CHUNKED = "chunked"      # Split into sub-tasks
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    CANCELLED = "cancelled"


# ── Node ──────────────────────────────────────────────────────────
@dataclass
class NodeInfo:
    """Represents a Mac in the mesh."""
    node_id: str
    name: str
    host: str
    port: int
    healthy: bool = False
    is_controller: bool = False

    # Resource stats (updated via heartbeat)
    cpu_percent: float = 0.0
    memory_total_gb: float = 0.0
    memory_used_gb: float = 0.0
    gpu_active: bool = False
    active_tasks: int = 0
    total_tasks: int = 0
    total_tokens: int = 0
    avg_tok_s: float = 0.0

    # Timing
    joined_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    last_error: str = ""

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def available_memory_gb(self) -> float:
        return self.memory_total_gb - self.memory_used_gb

    @property
    def load_score(self) -> float:
        """Lower = more available. Combines CPU + active tasks."""
        return self.cpu_percent / 100.0 + self.active_tasks * 0.3

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "host": self.host,
            "port": self.port,
            "healthy": self.healthy,
            "is_controller": self.is_controller,
            "cpu_percent": round(self.cpu_percent, 1),
            "memory_total_gb": round(self.memory_total_gb, 2),
            "memory_used_gb": round(self.memory_used_gb, 2),
            "available_memory_gb": round(self.available_memory_gb, 2),
            "gpu_active": self.gpu_active,
            "active_tasks": self.active_tasks,
            "total_tasks": self.total_tasks,
            "total_tokens": self.total_tokens,
            "avg_tok_s": round(self.avg_tok_s, 1),
            "uptime_s": round(time.time() - self.joined_at),
            "last_heartbeat_ago": round(time.time() - self.last_heartbeat, 1),
            "last_error": self.last_error,
        }


# ── Task ──────────────────────────────────────────────────────────
@dataclass
class Task:
    """An inference task in the mesh."""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    app_id: str = "anonymous"
    tier: Tier = Tier.NORMAL
    status: str = TaskStatus.PENDING

    # Request
    task_type: str = "chat"  # chat, summarize, analyze_code, translate, custom
    messages: list[dict] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)

    # Chunking
    parent_task_id: str | None = None
    chunk_index: int = 0
    total_chunks: int = 1
    sub_task_ids: list[str] = field(default_factory=list)

    # Execution
    assigned_node: str | None = None
    retries: int = 0
    result: str | None = None
    error: str | None = None
    partial_results: list[str] = field(default_factory=list)

    # Timing
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    tokens_generated: int = 0

    @property
    def elapsed(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return end - self.started_at

    @property
    def tok_s(self) -> float | None:
        e = self.elapsed
        if e and e > 0 and self.tokens_generated > 0:
            return self.tokens_generated / e
        return None

    def to_dict(self) -> dict:
        d = {
            "task_id": self.task_id,
            "app_id": self.app_id,
            "tier": self.tier.name,
            "status": self.status,
            "task_type": self.task_type,
            "assigned_node": self.assigned_node,
            "retries": self.retries,
            "tokens_generated": self.tokens_generated,
            "created_at": self.created_at,
            "elapsed": round(self.elapsed, 2) if self.elapsed else None,
            "tok_s": round(self.tok_s, 1) if self.tok_s else None,
        }
        if self.parent_task_id:
            d["parent_task_id"] = self.parent_task_id
            d["chunk_index"] = self.chunk_index
            d["total_chunks"] = self.total_chunks
        if self.error:
            d["error"] = self.error
        return d

    def __lt__(self, other: "Task") -> bool:
        """For PriorityQueue — lower tier number = higher priority."""
        if self.tier != other.tier:
            return self.tier < other.tier
        return self.created_at < other.created_at


# ── Registered App ────────────────────────────────────────────────
@dataclass
class RegisteredApp:
    """An application registered with the mesh."""
    app_id: str
    name: str
    tier: Tier = Tier.NORMAL
    registered_at: float = field(default_factory=time.time)
    total_tasks: int = 0
    total_tokens: int = 0
    active_tasks: int = 0

    def to_dict(self) -> dict:
        return {
            "app_id": self.app_id,
            "name": self.name,
            "tier": self.tier.name,
            "registered_at": self.registered_at,
            "total_tasks": self.total_tasks,
            "total_tokens": self.total_tokens,
            "active_tasks": self.active_tasks,
        }


# ── Cluster State ─────────────────────────────────────────────────
@dataclass
class ClusterState:
    """Full cluster state — serializable for replication."""
    controller_id: str | None = None
    nodes: dict[str, NodeInfo] = field(default_factory=dict)
    apps: dict[str, RegisteredApp] = field(default_factory=dict)
    tasks: dict[str, Task] = field(default_factory=dict)
    task_history: list[dict] = field(default_factory=list)  # Last 100

    @property
    def healthy_nodes(self) -> list[NodeInfo]:
        return [n for n in self.nodes.values() if n.healthy]

    @property
    def total_active_tasks(self) -> int:
        return sum(1 for t in self.tasks.values() if t.status == TaskStatus.RUNNING)

    @property
    def total_tok_s(self) -> float:
        return sum(n.avg_tok_s for n in self.healthy_nodes)

    def add_to_history(self, task: Task):
        self.task_history.append(task.to_dict())
        if len(self.task_history) > 100:
            self.task_history = self.task_history[-100:]

    def to_dict(self) -> dict:
        return {
            "controller_id": self.controller_id,
            "cluster": {
                "total_nodes": len(self.nodes),
                "healthy_nodes": len(self.healthy_nodes),
                "total_active_tasks": self.total_active_tasks,
                "total_tok_s": round(self.total_tok_s, 1),
                "registered_apps": len(self.apps),
            },
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "apps": {k: v.to_dict() for k, v in self.apps.items()},
            "active_tasks": {
                k: v.to_dict()
                for k, v in self.tasks.items()
                if v.status in (TaskStatus.RUNNING, TaskStatus.QUEUED, TaskStatus.PENDING)
            },
            "recent_history": self.task_history[-10:],
        }
