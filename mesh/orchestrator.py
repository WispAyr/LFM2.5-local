"""
Task Orchestrator — Distributes, chunks, and aggregates inference tasks.

Handles:
  - Dispatching tasks to the least-loaded healthy node
  - Splitting large inputs into chunks for parallel processing
  - Map-reduce: fan-out to nodes, merge results
  - Retry on failure with reassignment
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx

from .config import MAX_CHUNK_TOKENS, MAX_RETRIES, TASK_TIMEOUT, MODEL
from .models import (
    NodeInfo, Task, TaskStatus, Tier, ClusterState,
)
from .priority import PriorityScheduler

log = logging.getLogger("mesh.orchestrator")


class TaskOrchestrator:
    """Distributes inference across the mesh with chunking and retry."""

    def __init__(self, state: ClusterState, scheduler: PriorityScheduler):
        self.state = state
        self.scheduler = scheduler
        self._dispatch_task: asyncio.Task | None = None
        self._running = False

    async def start(self):
        """Start the dispatch loop."""
        self._running = True
        self._dispatch_task = asyncio.create_task(self._dispatch_loop())
        log.info("🎯 Task orchestrator started")

    async def stop(self):
        """Stop the dispatch loop."""
        self._running = False
        if self._dispatch_task:
            self._dispatch_task.cancel()

    # ── Submit ────────────────────────────────────────────────────

    async def submit(self, task: Task) -> Task:
        """
        Submit a task to the mesh.

        Small tasks go directly to the queue.
        Large tasks are chunked first, then each chunk is queued.
        """
        # Estimate token count from message content
        total_chars = sum(
            len(m.get("content", "")) for m in task.messages
        )
        estimated_tokens = total_chars // 4  # Rough estimate

        if (
            estimated_tokens > MAX_CHUNK_TOKENS
            and task.task_type in ("summarize", "translate", "analyze_code")
        ):
            return await self._chunk_and_submit(task, estimated_tokens)

        self.state.tasks[task.task_id] = task
        await self.scheduler.enqueue(task)
        return task

    async def _chunk_and_submit(self, task: Task, estimated_tokens: int) -> Task:
        """Split a large task into chunks for parallel processing."""
        # Get the main content to split
        content = ""
        for msg in task.messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                break

        if not content:
            # Can't chunk, submit as-is
            self.state.tasks[task.task_id] = task
            await self.scheduler.enqueue(task)
            return task

        # Split content into chunks
        num_chunks = max(2, estimated_tokens // MAX_CHUNK_TOKENS)
        num_chunks = min(num_chunks, len(self.state.healthy_nodes) or 1, 8)

        # Split by sentences/paragraphs for natural boundaries
        chunks = self._split_text(content, num_chunks)

        task.status = TaskStatus.CHUNKED
        task.total_chunks = len(chunks)
        self.state.tasks[task.task_id] = task

        log.info(
            f"✂️  Chunked task {task.task_id} ({task.task_type}) into "
            f"{len(chunks)} chunks"
        )

        # Create sub-tasks
        for i, chunk in enumerate(chunks):
            prefix = self._chunk_instruction(task.task_type, i, len(chunks))
            sub = Task(
                app_id=task.app_id,
                tier=task.tier,
                task_type=task.task_type,
                messages=[{"role": "user", "content": f"{prefix}\n\n{chunk}"}],
                parameters=dict(task.parameters),
                parent_task_id=task.task_id,
                chunk_index=i,
                total_chunks=len(chunks),
            )
            task.sub_task_ids.append(sub.task_id)
            self.state.tasks[sub.task_id] = sub
            await self.scheduler.enqueue(sub)

        return task

    # ── Dispatch Loop ─────────────────────────────────────────────

    async def _dispatch_loop(self):
        """Continuously pull tasks from the scheduler and dispatch."""
        while self._running:
            try:
                task = await self.scheduler.dequeue_wait(timeout=0.5)
                if not task:
                    continue

                node = self._select_node(task)
                if not node:
                    # No healthy nodes — re-queue
                    log.warning(f"No healthy nodes for task {task.task_id}, re-queuing")
                    await asyncio.sleep(2)
                    await self.scheduler.enqueue(task)
                    continue

                # Dispatch to node
                asyncio.create_task(self._execute_on_node(task, node))

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error(f"Dispatch error: {e}")
                await asyncio.sleep(1)

    def _select_node(self, task: Task) -> NodeInfo | None:
        """Pick the best node for a task (least loaded)."""
        healthy = self.state.healthy_nodes
        if not healthy:
            return None

        # Sort by load score (lower = more available)
        return min(healthy, key=lambda n: n.load_score)

    async def _execute_on_node(self, task: Task, node: NodeInfo):
        """Send a task to a node for execution."""
        task.status = TaskStatus.RUNNING
        task.assigned_node = node.node_id
        task.started_at = time.time()

        log.info(
            f"➡️  Dispatching {task.task_id} ({task.task_type}) → {node.name}"
        )

        try:
            # Determine mesh port from node info or default
            mesh_port = 5200  # default
            for n in self.state.nodes.values():
                if n.node_id == node.node_id:
                    # Use configured mesh port
                    break

            async with httpx.AsyncClient(timeout=TASK_TIMEOUT) as client:
                resp = await client.post(
                    f"http://{node.host}:{mesh_port}/mesh/exec",
                    json={
                        "task_id": task.task_id,
                        "messages": task.messages,
                        "parameters": task.parameters,
                        "stream": False,
                    },
                )

                if resp.status_code == 200:
                    data = resp.json()
                    content = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    usage = data.get("usage", {})

                    task.result = content
                    task.tokens_generated = usage.get("completion_tokens", 0)
                    task.completed_at = time.time()
                    task.status = TaskStatus.COMPLETED

                    self.scheduler.task_completed(task)

                    log.info(
                        f"✅ Task {task.task_id} completed on {node.name} "
                        f"({task.tokens_generated} tokens, "
                        f"{task.tok_s:.1f} tok/s)" if task.tok_s else
                        f"✅ Task {task.task_id} completed on {node.name}"
                    )

                    # Check if this completes a parent chunked task
                    if task.parent_task_id:
                        await self._check_merge(task.parent_task_id)
                else:
                    raise Exception(f"HTTP {resp.status_code}: {resp.text}")

        except Exception as e:
            log.error(f"❌ Task {task.task_id} failed on {node.name}: {e}")
            task.error = str(e)

            if task.retries < MAX_RETRIES:
                task.retries += 1
                task.status = TaskStatus.RETRYING
                task.assigned_node = None
                log.info(
                    f"🔄 Retrying task {task.task_id} (attempt {task.retries + 1})"
                )
                await self.scheduler.enqueue(task)
            else:
                task.status = TaskStatus.FAILED
                task.completed_at = time.time()
                self.scheduler.task_completed(task)
                self.state.add_to_history(task)

    # ── Chunk Merging ─────────────────────────────────────────────

    async def _check_merge(self, parent_id: str):
        """Check if all chunks are done and merge results."""
        parent = self.state.tasks.get(parent_id)
        if not parent:
            return

        sub_tasks = [
            self.state.tasks.get(sid)
            for sid in parent.sub_task_ids
            if self.state.tasks.get(sid)
        ]

        # Check if all sub-tasks are done
        if not all(t.status == TaskStatus.COMPLETED for t in sub_tasks):
            return

        # Sort by chunk index and merge
        sub_tasks.sort(key=lambda t: t.chunk_index)
        partial_results = [t.result or "" for t in sub_tasks]

        # For summarize: do a final merge pass
        if parent.task_type == "summarize" and len(partial_results) > 1:
            combined = "\n\n".join(partial_results)
            merge_result = await self._merge_summaries(combined, parent)
            parent.result = merge_result
        else:
            parent.result = "\n\n".join(partial_results)

        parent.tokens_generated = sum(t.tokens_generated for t in sub_tasks)
        parent.completed_at = time.time()
        parent.status = TaskStatus.COMPLETED

        self.scheduler.task_completed(parent)
        self.state.add_to_history(parent)

        # Clean up sub-tasks
        for sub in sub_tasks:
            self.state.tasks.pop(sub.task_id, None)

        log.info(
            f"🔗 Merged {len(sub_tasks)} chunks for task {parent_id} "
            f"({parent.tokens_generated} total tokens)"
        )

    async def _merge_summaries(self, combined: str, parent: Task) -> str:
        """Final merge pass for chunked summarization."""
        node = self._select_node(parent)
        if not node:
            return combined  # Can't merge, return concatenation

        try:
            async with httpx.AsyncClient(timeout=TASK_TIMEOUT) as client:
                resp = await client.post(
                    f"http://{node.host}:5200/mesh/exec",
                    json={
                        "task_id": f"{parent.task_id}-merge",
                        "messages": [{
                            "role": "user",
                            "content": (
                                "Combine these partial summaries into one "
                                "coherent summary:\n\n" + combined
                            ),
                        }],
                        "parameters": {"max_tokens": 512},
                        "stream": False,
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", combined)
                    )
        except Exception as e:
            log.warning(f"Merge pass failed: {e}")

        return combined

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _split_text(text: str, num_chunks: int) -> list[str]:
        """Split text into roughly equal chunks at paragraph/sentence boundaries."""
        paragraphs = text.split("\n\n")

        if len(paragraphs) >= num_chunks:
            # Split by paragraphs
            chunk_size = max(1, len(paragraphs) // num_chunks)
            chunks = []
            for i in range(0, len(paragraphs), chunk_size):
                chunk = "\n\n".join(paragraphs[i:i + chunk_size])
                if chunk.strip():
                    chunks.append(chunk)
            return chunks[:num_chunks]

        # Fall back to splitting by character count
        chunk_len = max(100, len(text) // num_chunks)
        chunks = []
        for i in range(0, len(text), chunk_len):
            chunk = text[i:i + chunk_len]
            if chunk.strip():
                chunks.append(chunk)
        return chunks[:num_chunks]

    @staticmethod
    def _chunk_instruction(task_type: str, index: int, total: int) -> str:
        """Generate an instruction prefix for a chunk."""
        if task_type == "summarize":
            return (
                f"[Part {index + 1}/{total}] Summarize this section concisely. "
                f"Focus on the key points."
            )
        elif task_type == "translate":
            return f"[Part {index + 1}/{total}] Translate the following text:"
        elif task_type == "analyze_code":
            return (
                f"[Part {index + 1}/{total}] Analyze this code section. "
                f"Note any issues or patterns."
            )
        return f"[Part {index + 1}/{total}]"

    def to_dict(self) -> dict:
        active = [
            t.to_dict() for t in self.state.tasks.values()
            if t.status in (TaskStatus.RUNNING, TaskStatus.QUEUED)
        ]
        return {
            "scheduler": self.scheduler.to_dict(),
            "active_tasks": active,
            "running": self._running,
        }
