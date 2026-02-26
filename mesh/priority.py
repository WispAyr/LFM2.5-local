"""
Priority Scheduler — Weighted fair queuing for the inference mesh.

Applications register with a tier (CRITICAL=1, NORMAL=2, BACKGROUND=3).
Higher tiers get proportionally more scheduling slots.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict

from .config import TIER_WEIGHTS, DEFAULT_TIER
from .models import Task, Tier, TaskStatus, RegisteredApp

log = logging.getLogger("mesh.priority")


class PriorityScheduler:
    """Weighted fair scheduler with priority preemption."""

    def __init__(self):
        # Per-tier queues
        self._queues: dict[int, asyncio.Queue] = {
            Tier.CRITICAL: asyncio.Queue(),
            Tier.NORMAL: asyncio.Queue(),
            Tier.BACKGROUND: asyncio.Queue(),
        }
        # Registered apps
        self.apps: dict[str, RegisteredApp] = {}
        # Stats
        self._tier_counts: dict[int, int] = defaultdict(int)
        self._round_robin_index = 0

    def register_app(self, app_id: str, name: str, tier: int = DEFAULT_TIER) -> RegisteredApp:
        """Register an application with a priority tier."""
        tier_enum = Tier(min(max(tier, 1), 3))
        app = RegisteredApp(
            app_id=app_id,
            name=name,
            tier=tier_enum,
        )
        self.apps[app_id] = app
        log.info(f"📋 Registered app '{name}' ({app_id}) at tier {tier_enum.name}")
        return app

    def set_tier(self, app_id: str, tier: int) -> bool:
        """Change an app's priority tier."""
        if app_id not in self.apps:
            return False
        tier_enum = Tier(min(max(tier, 1), 3))
        old = self.apps[app_id].tier
        self.apps[app_id].tier = tier_enum
        log.info(f"📋 App '{self.apps[app_id].name}' tier: {old.name} → {tier_enum.name}")
        return True

    async def enqueue(self, task: Task):
        """Add a task to the appropriate priority queue."""
        tier = task.tier
        task.status = TaskStatus.QUEUED
        await self._queues[tier].put(task)
        self._tier_counts[tier] += 1

        # Update app stats
        if task.app_id in self.apps:
            self.apps[task.app_id].total_tasks += 1
            self.apps[task.app_id].active_tasks += 1

        log.debug(f"Enqueued task {task.task_id} at tier {tier.name}")

    async def dequeue(self) -> Task | None:
        """
        Get the next task using weighted fair queuing.

        Weights: CRITICAL=4, NORMAL=2, BACKGROUND=1
        This means out of every 7 scheduling slots:
          - 4 go to CRITICAL
          - 2 go to NORMAL
          - 1 goes to BACKGROUND
        """
        # Build weighted schedule
        schedule = []
        for tier in [Tier.CRITICAL, Tier.NORMAL, Tier.BACKGROUND]:
            weight = TIER_WEIGHTS.get(tier, 1)
            if not self._queues[tier].empty():
                schedule.extend([tier] * weight)

        if not schedule:
            return None

        # Pick from the schedule using round-robin
        tier = schedule[self._round_robin_index % len(schedule)]
        self._round_robin_index = (self._round_robin_index + 1) % len(schedule)

        try:
            task = self._queues[tier].get_nowait()
            return task
        except asyncio.QueueEmpty:
            # Fallback: try other tiers in priority order
            for fallback_tier in [Tier.CRITICAL, Tier.NORMAL, Tier.BACKGROUND]:
                if not self._queues[fallback_tier].empty():
                    return self._queues[fallback_tier].get_nowait()
        return None

    async def dequeue_wait(self, timeout: float = 1.0) -> Task | None:
        """Dequeue with a timeout — for the dispatch loop."""
        task = await self.dequeue()
        if task:
            return task
        # Wait briefly for any queue to get a task
        await asyncio.sleep(timeout)
        return await self.dequeue()

    def task_completed(self, task: Task):
        """Update stats when a task finishes."""
        if task.app_id in self.apps:
            app = self.apps[task.app_id]
            app.active_tasks = max(0, app.active_tasks - 1)
            app.total_tokens += task.tokens_generated

    def can_preempt(self, new_tier: Tier, running_tier: Tier) -> bool:
        """Check if a new task can preempt a running one."""
        return new_tier == Tier.CRITICAL and running_tier == Tier.BACKGROUND

    @property
    def queue_depths(self) -> dict[str, int]:
        return {
            "critical": self._queues[Tier.CRITICAL].qsize(),
            "normal": self._queues[Tier.NORMAL].qsize(),
            "background": self._queues[Tier.BACKGROUND].qsize(),
        }

    def to_dict(self) -> dict:
        return {
            "queues": self.queue_depths,
            "total_enqueued": dict(self._tier_counts),
            "apps": {k: v.to_dict() for k, v in self.apps.items()},
        }
