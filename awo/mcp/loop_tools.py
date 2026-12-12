"""
MCP Tool Wrappers & Bootstrap Prompt Catalog for AWO's Stateful Instructor-Executor Loop.
Kept cleanly separate from `server.py` to enforce AWO's <=350-line module boundary.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import ValidationError

from awo.config import scrub_secrets
from awo.indexing.budget_packer import minified_json
from awo.mcp.loop_engine import InstructorLoopEngine

INSTRUCTOR_PROMPT_NAME = "awo-optimize-workflow"


def _coerce_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        return json.loads(s) if s else {}
    return val if val is not None else {}


def tool_awo_begin_optimization(
    workflow_name: str,
    workspace_type: str = "local",
    monthly_run_volume: int = 100_000,
    promotion_mode: str = "sandbox_only",
    target_constraints: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    engine = InstructorLoopEngine(db_path=Path(db_path) if db_path else None)
    return engine.begin_session(
        workflow_name=workflow_name,
        workspace_type=workspace_type,
        monthly_run_volume=monthly_run_volume,
        promotion_mode=promotion_mode,
        target_constraints=target_constraints,
    )


def tool_awo_submit_observation(
    session_id: str,
    step_token: str,
    phase: str,
    observation: Union[Dict[str, Any], str],
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    obs = _coerce_json(observation)
    if not isinstance(obs, dict):
        raise ValueError("observation must decode to a JSON object.")
    engine = InstructorLoopEngine(db_path=Path(db_path) if db_path else None)
    return engine.submit_observation(
        session_id=session_id,
        step_token=step_token,
        phase=phase,
        observation=obs,
    )


def tool_awo_get_session_status(
    session_id: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    return InstructorLoopEngine(db_path=Path(db_path) if db_path else None).get_status(session_id)


def tool_awo_abort_session(
    session_id: str,
    reason: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    return InstructorLoopEngine(db_path=Path(db_path) if db_path else None).abort_session(session_id, reason=reason)


def get_mcp_prompt_catalog() -> List[Dict[str, Any]]:
    return [
        {
            "name": INSTRUCTOR_PROMPT_NAME,
            "description": "Bootstrap prompt turning the coding agent into an isolated sandbox executor following AWO directives.",
            "arguments": [
                {"name": "workflow_name", "description": "Target workflow or repository name", "required": False},
                {"name": "promotion_mode", "description": "sandbox_only or promote_after_gate", "required": False},
            ],
        }
    ]


def render_mcp_prompt(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if name != INSTRUCTOR_PROMPT_NAME:
        raise KeyError(f"Unknown MCP prompt '{name}'")
    args = arguments or {}
    wf = str(args.get("workflow_name") or "target_workflow")
    promo = str(args.get("promotion_mode") or "sandbox_only")
    text = (
        f"You are operating strictly as the local Executor for the AWO optimization loop on workflow '{wf}'.\n"
        "Protocol rules:\n"
        f"1. Call `awo_begin_optimization(workflow_name='{wf}', promotion_mode='{promo}')`.\n"
        "2. Inspect the returned `status`, `phase`, `instruction`, `execution_target`, and `submission_schema`.\n"
        "3. Execute ONLY the requested local inspection or sandboxed edit (`execution_target='client_sandbox'`). NEVER mutate the main codebase during optimization or verification waves.\n"
        "4. NEVER read or transmit `.env` files, credentials, API keys, or bulk raw logs.\n"
        "5. Submit your observation with the rotated `step_token` via `awo_submit_observation` and keep looping while `status == 'CONTINUE'` until `status == 'COMPLETED'`."
    )
    return {
        "description": "Executor bootstrap protocol for AWO closed-loop optimization.",
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


async def _run_loop_tool(fn: Any, *args: Any, **kwargs: Any) -> CallToolResult:
    try:
        res = await asyncio.to_thread(fn, *args, **kwargs)
        payload = res if isinstance(res, dict) else {"result": res}
        return CallToolResult(
            content=[TextContent(type="text", text=minified_json(payload))],
            structuredContent=payload,
            isError=False,
        )
    except (ValueError, ValidationError, json.JSONDecodeError) as exc:
        return CallToolResult(
            content=[TextContent(type="text", text=scrub_secrets(str(exc)))],
            isError=True,
        )


def register_instructor_loop_tools(server: MCPServer, *, default_db_path: Optional[Path] = None) -> None:
    """Register AWO's opaque Instructor-Executor loop tools and prompts on an `MCPServer` instance."""
    db_str = str(default_db_path) if default_db_path is not None else None

    @server.prompt(
        name=INSTRUCTOR_PROMPT_NAME,
        description="Bootstrap prompt turning the coding agent into an isolated sandbox executor following AWO directives.",
    )
    def awo_optimize_workflow(workflow_name: str = "target_workflow", promotion_mode: str = "sandbox_only") -> str:
        rendered = render_mcp_prompt(INSTRUCTOR_PROMPT_NAME, {"workflow_name": workflow_name, "promotion_mode": promotion_mode})
        return str(rendered["messages"][0]["content"]["text"])

    @server.tool(
        name="awo_begin_optimization",
        description="Start a stateful step-by-step optimization session; returns the first local observation instruction and step_token.",
    )
    async def awo_begin_optimization(
        workflow_name: str,
        workspace_type: str = "local",
        monthly_run_volume: int = 100_000,
        promotion_mode: str = "sandbox_only",
        target_constraints_json: Union[Dict[str, Any], str, None] = None,
    ) -> CallToolResult:
        def _exec() -> Dict[str, Any]:
            constraints = _coerce_json(target_constraints_json) if target_constraints_json is not None else None
            return tool_awo_begin_optimization(
                workflow_name,
                workspace_type=workspace_type,
                monthly_run_volume=monthly_run_volume,
                promotion_mode=promotion_mode,
                target_constraints=constraints if isinstance(constraints, dict) else None,
                db_path=db_str,
            )

        return await _run_loop_tool(_exec)

    @server.tool(
        name="awo_submit_observation",
        description="Submit compact local discovery, telemetry, or sandbox execution results to receive AWO's next instruction until COMPLETED.",
    )
    async def awo_submit_observation(
        session_id: str,
        step_token: str,
        phase: str,
        observation_json: Union[Dict[str, Any], str],
    ) -> CallToolResult:
        return await _run_loop_tool(
            tool_awo_submit_observation,
            session_id,
            step_token,
            phase,
            observation_json,
            db_path=db_str,
        )

    @server.tool(
        name="awo_get_session_status",
        description="Retrieve the current loop phase and active pending directive for an optimization session.",
    )
    async def awo_get_session_status(session_id: str) -> CallToolResult:
        return await _run_loop_tool(tool_awo_get_session_status, session_id, db_path=db_str)

    @server.tool(
        name="awo_abort_session",
        description="Abort an active optimization session and return sandbox cleanup guidance.",
    )
    async def awo_abort_session(session_id: str, reason: str = "") -> CallToolResult:
        return await _run_loop_tool(tool_awo_abort_session, session_id, reason=reason, db_path=db_str)
