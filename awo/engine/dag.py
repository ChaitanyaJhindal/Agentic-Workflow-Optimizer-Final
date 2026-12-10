"""
Zero-Framework Async Topological DAG Engine with Parallel Wave Execution & HITL Gates.
Replaces LangGraph/CrewAI runtime loops with deterministic, testable asyncio primitives.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from awo.engine.events import EventBus
from awo.engine.state import CheckpointStore, WorkflowRunState


class DAGCycleError(ValueError):
    """Raised when a workflow DAG contains a cycle or missing dependency."""


@dataclass
class DAGNode:
    node_id: str
    fn: Callable[[WorkflowRunState], Any]
    dependencies: List[str] = field(default_factory=list)
    condition: Optional[Callable[[WorkflowRunState], bool]] = None
    requires_approval: bool = False
    retries: int = 0


class AsyncDAGEngine:
    """Computes topological parallel waves and runs nodes concurrently with HITL durability."""

    def __init__(
        self,
        nodes: Sequence[DAGNode],
        *,
        checkpoint_store: Optional[CheckpointStore] = None,
        event_bus: Optional[EventBus] = None,
        max_concurrency: int = 8,
    ):
        self.nodes: Dict[str, DAGNode] = {}
        for n in nodes:
            if n.node_id in self.nodes:
                raise ValueError(f"Duplicate DAG node_id: '{n.node_id}'")
            self.nodes[n.node_id] = n

        self.checkpoint_store = checkpoint_store
        self.event_bus = event_bus or EventBus()
        self.max_concurrency = max(1, int(max_concurrency))
        self.waves = self.compute_waves()

    def compute_waves(self) -> List[List[str]]:
        """Compute Kahn topological parallel execution waves."""
        indeg: Dict[str, int] = {}
        dependents: Dict[str, List[str]] = {nid: [] for nid in self.nodes}

        for nid, node in self.nodes.items():
            uniq_deps: List[str] = []
            for dep in node.dependencies:
                if dep not in self.nodes:
                    raise DAGCycleError(f"Node '{nid}' depends on unknown node '{dep}'.")
                if dep not in uniq_deps:
                    uniq_deps.append(dep)
                    dependents[dep].append(nid)
            indeg[nid] = len(uniq_deps)

        frontier = sorted([nid for nid, deg in indeg.items() if deg == 0])
        waves: List[List[str]] = []
        visited = 0

        while frontier:
            waves.append(frontier)
            visited += len(frontier)
            next_frontier: List[str] = []
            for nid in frontier:
                for dep_nid in dependents[nid]:
                    indeg[dep_nid] -= 1
                    if indeg[dep_nid] == 0:
                        next_frontier.append(dep_nid)
            frontier = sorted(next_frontier)

        if visited != len(self.nodes):
            raise DAGCycleError("Workflow DAG contains a cycle.")
        return waves

    async def _run_node(self, node: DAGNode, state: WorkflowRunState, sem: asyncio.Semaphore) -> Any:
        if node.condition is not None and not node.condition(state):
            self.event_bus.emit(state.run_id, "node_skipped", node_id=node.node_id)
            return None

        async with sem:
            self.event_bus.emit(state.run_id, "node_started", node_id=node.node_id)
            last_exc: Optional[Exception] = None
            for _ in range(node.retries + 1):
                try:
                    res = node.fn(state)
                    out = await res if inspect.isawaitable(res) else res
                    self.event_bus.emit(state.run_id, "node_completed", node_id=node.node_id)
                    return out
                except Exception as exc:
                    last_exc = exc
            assert last_exc is not None
            raise last_exc

    async def run(
        self,
        workflow_id: str,
        *,
        inputs: Optional[Dict[str, Any]] = None,
        run_id: Optional[str] = None,
        resume_state: Optional[WorkflowRunState] = None,
    ) -> WorkflowRunState:
        state = resume_state or WorkflowRunState(
            run_id=run_id or f"run_{uuid.uuid4().hex[:10]}",
            workflow_id=workflow_id,
            status="running",
            inputs=dict(inputs or {}),
        )
        state.status = "running"
        completed_set: Set[str] = set(state.completed_nodes)
        sem = asyncio.Semaphore(self.max_concurrency)

        self.event_bus.emit(state.run_id, "workflow_started", payload={"workflow_id": workflow_id, "waves": self.waves})

        for w_idx, wave in enumerate(self.waves):
            pending = [nid for nid in wave if nid not in completed_set]
            if not pending:
                continue

            # HITL checkpoint pause before running an unapproved approval-gated node
            for nid in pending:
                node = self.nodes[nid]
                if node.requires_approval and nid not in state.approval_decisions:
                    state.status = "paused"
                    state.paused_at_node = nid
                    if self.checkpoint_store is not None:
                        self.checkpoint_store.save(state)
                    self.event_bus.emit(
                        state.run_id,
                        "checkpoint_paused",
                        node_id=nid,
                        payload={"wave_index": w_idx},
                    )
                    return state

            self.event_bus.emit(
                state.run_id,
                "wave_started",
                payload={"wave_index": w_idx, "nodes": pending},
            )
            tasks = [self._run_node(self.nodes[nid], state, sem) for nid in pending]
            try:
                results = await asyncio.gather(*tasks)
            except Exception as exc:
                state.status = "failed"
                state.errors[f"wave_{w_idx}"] = str(exc)
                if self.checkpoint_store is not None:
                    self.checkpoint_store.save(state)
                self.event_bus.emit(
                    state.run_id,
                    "workflow_failed",
                    payload={"wave_index": w_idx, "error": str(exc)},
                )
                return state

            for nid, out in zip(pending, results):
                if out is not None or self.nodes[nid].condition is None:
                    state.node_outputs[nid] = out
                completed_set.add(nid)
                if nid not in state.completed_nodes:
                    state.completed_nodes.append(nid)

            if self.checkpoint_store is not None:
                self.checkpoint_store.save(state)

        state.status = "completed"
        state.paused_at_node = None
        if self.checkpoint_store is not None:
            self.checkpoint_store.save(state)
        self.event_bus.emit(state.run_id, "workflow_completed", payload={"completed_nodes": state.completed_nodes})
        return state

    async def resume(self, run_id: str, node_id: str, approval_decision: Dict[str, Any]) -> WorkflowRunState:
        if self.checkpoint_store is None:
            raise RuntimeError("Cannot resume without a CheckpointStore.")
        state = self.checkpoint_store.approve(run_id, node_id, approval_decision)
        return await self.run(state.workflow_id, resume_state=state)
