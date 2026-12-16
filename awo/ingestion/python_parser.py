"""
Python AST + LibCST module scanner producing framework-neutral AgentNodes and DataEdges.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import libcst as cst

from awo.ingestion.prompt_polyglot import (
    extract_adk_instruction, extract_factory_agent_task_prompts, extract_python_call_prompts, resolve_python_prompt_expr,
)
from awo.ingestion.shared import (
    IMPURE_HINTS, LLM_CALL_METHODS, build_prompt_template, call_dotted_name,
    classify_tool_purity, extract_dict_keys_returned, extract_json_payload_fields,
    extract_subscript_reads, infer_provider, is_http_llm_call, is_validation_name, safe_str,
)
from awo.ir.models import AgentNode, DataEdge, ModelConfig, ToolSpec


class _PythonModuleScanner:
    """Scans a single Python module cleanly using stdlib AST + LibCST syntax guard."""

    def __init__(self, file_path: Path, rel_path: str):
        self.file_path = file_path
        self.rel_path = rel_path
        self.source = file_path.read_text(encoding="utf-8", errors="replace")
        self.frameworks: Set[str] = set()
        self.nodes: List[AgentNode] = []
        self.edges: List[DataEdge] = []
        self.module_consts: Dict[str, Any] = {}
        self.task_vars: Dict[str, Dict[str, Any]] = {}
        self.lg_nodes: Dict[str, str] = {}
        self.warnings: List[str] = []

    def analyze(self) -> None:
        try:
            cst.parse_module(self.source)
            tree = ast.parse(self.source, filename=self.rel_path)
        except Exception as exc:
            self.warnings.append(f"Parse warning in {self.rel_path}: {exc}")
            return

        self._scan_imports_and_globals(tree)
        self._scan_legacy_agent_module(tree)
        self._scan_functions_and_calls(tree)

    def _scan_imports_and_globals(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._record_import(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self._record_import(node.module)

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                s_val = resolve_python_prompt_expr(stmt.value, self.module_consts)
                if s_val is not None:
                    self.module_consts[name] = s_val
                elif isinstance(stmt.value, ast.Call):
                    self._maybe_capture_agent_or_task_ctor(name, stmt.value)

    def _record_import(self, mod: str) -> None:
        low = mod.lower()
        for fw in (
            "openai", "anthropic", "groq", "langgraph", "crewai", "pydantic_ai",
            "google", "litellm", "langchain", "llama_index", "dspy", "autogen",
            "smolagents", "httpx", "requests",
        ):
            if low == fw or low.startswith(f"{fw}."):
                if fw in ("httpx", "requests") and "openrouter" in self.source.lower():
                    self.frameworks.add("openrouter")
                elif fw in ("httpx", "requests") and "openai" in self.source.lower():
                    self.frameworks.add("openai")
                else:
                    self.frameworks.add(fw)

    def _scan_legacy_agent_module(self, tree: ast.Module) -> None:
        agent_id = self.module_consts.get("AGENT_ID")
        if not agent_id:
            return
        role = self.module_consts.get("ROLE")
        goal = self.module_consts.get("GOAL")
        backstory = self.module_consts.get("BACKSTORY")
        usr_tpl = ""
        if role is None and goal is None and backstory is None:
            role, goal, backstory, usr_tpl = extract_factory_agent_task_prompts(tree, self.module_consts)
        prompt_tpl = build_prompt_template(
            system_prompt=f"{role or ''}\n{goal or ''}\n{backstory or ''}".strip(),
            user_prompt=usr_tpl,
            role=role,
            goal=goal,
            backstory=backstory,
        )
        model_id = self.module_consts.get("MODEL_NAME") or self.module_consts.get("MODEL") or "openai/gpt-oss-120b"
        tools = [
            classify_tool_purity(fn.name)
            for fn in tree.body
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.startswith("deterministic_")
        ]
        self.nodes.append(
            AgentNode(
                node_id=agent_id,
                label=role or agent_id,
                framework="crewai" if "crewai" in self.frameworks else "python",
                kind="agent",
                model=ModelConfig(provider="groq", model_id=str(model_id)),
                prompt=prompt_tpl,
                tools=tools,
                pure_computation=all(t.is_pure for t in tools),
                is_validation_gate=is_validation_name(agent_id, f"{role or ''} {goal or ''}"),
                source_file=self.rel_path,
                start_line=1,
                end_line=max(1, len(self.source.splitlines())),
                call_site_id=f"{self.rel_path}:module:{agent_id}",
            )
        )

    def _maybe_capture_agent_or_task_ctor(self, var_name: str, call: ast.Call) -> None:
        cname = call_dotted_name(call.func)
        kws = {kw.arg: kw.value for kw in call.keywords if kw.arg}

        if cname.endswith("Agent"):
            role = safe_str(kws.get("role")) or safe_str(kws.get("name")) or var_name
            goal, sys_resolved = extract_adk_instruction(kws, self.module_consts)
            backstory = resolve_python_prompt_expr(kws.get("backstory"), self.module_consts)
            sys_p = sys_resolved or ""
            model_id = safe_str(kws.get("model")) or safe_str(kws.get("llm")) or "openai/gpt-oss-120b"
            if ":" in model_id and model_id.split(":")[0] in ("groq", "openai", "anthropic"):
                model_id = model_id.split(":", 1)[1]
            tools: List[ToolSpec] = []
            if isinstance(kws.get("tools"), (ast.List, ast.Tuple)):
                tools = [classify_tool_purity(call_dotted_name(t)) for t in kws["tools"].elts]

            fw = "pydantic_ai" if "pydantic_ai" in self.frameworks else ("crewai" if "crewai" in self.frameworks else "python")
            self.nodes.append(
                AgentNode(
                    node_id=var_name,
                    label=role,
                    framework=fw,
                    kind="agent",
                    model=ModelConfig(provider=infer_provider(self.frameworks, model_id), model_id=model_id),
                    prompt=build_prompt_template(system_prompt=sys_p, role=role, goal=goal, backstory=backstory),
                    tools=tools,
                    pure_computation=all(t.is_pure for t in tools),
                    is_validation_gate=is_validation_name(var_name, f"{role} {sys_p}"),
                    source_file=self.rel_path,
                    start_line=call.lineno,
                    end_line=getattr(call, "end_lineno", call.lineno),
                    call_site_id=f"{self.rel_path}:{call.lineno}:{var_name}",
                )
            )
        elif cname.endswith("Task"):
            desc = safe_str(kws.get("description")) or ""
            ag = call_dotted_name(kws["agent"]) if "agent" in kws else ""
            ctx: List[str] = []
            if isinstance(kws.get("context"), (ast.List, ast.Tuple)):
                ctx = [call_dotted_name(elt) for elt in kws["context"].elts]
            self.task_vars[var_name] = {"agent": ag, "context": ctx, "description": desc}

    def _scan_functions_and_calls(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "add_node" and len(node.args) >= 2:
                    nid = safe_str(node.args[0])
                    if nid:
                        self.lg_nodes[nid] = call_dotted_name(node.args[1])
                elif attr == "add_edge" and len(node.args) >= 2:
                    src = safe_str(node.args[0]) or call_dotted_name(node.args[0])
                    dst = safe_str(node.args[1]) or call_dotted_name(node.args[1])
                    if src and dst and src != "START" and dst != "END":
                        self.edges.append(DataEdge(source_node=src, target_node=dst, edge_kind="control_flow"))
                elif attr == "add_conditional_edges" and len(node.args) >= 3 and isinstance(node.args[2], ast.Dict):
                    src = safe_str(node.args[0])
                    if src:
                        for v in node.args[2].values:
                            dst = safe_str(v)
                            if dst and dst != "END":
                                self.edges.append(
                                    DataEdge(source_node=src, target_node=dst, edge_kind="control_flow", conditional=True)
                                )

        fn_defs: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            item.name: item for item in tree.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for cls in (c for c in tree.body if isinstance(c, ast.ClassDef)):
            for m in cls.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_defs[f"{cls.name}.{m.name}"] = m
        callsite_nodes_by_fn: Dict[str, str] = {}

        for fn_name, fn_node in fn_defs.items():
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    if isinstance(sub.value, ast.Call):
                        self._maybe_capture_agent_or_task_ctor(sub.targets[0].id, sub.value)

            llm_calls = self._find_llm_calls_in_fn(fn_node)
            if llm_calls:
                node_id = self._resolve_lg_alias(fn_name)
                if not any(n.node_id == node_id for n in self.nodes):
                    first = llm_calls[0]
                    consumed = [k for ks in extract_subscript_reads(fn_node).values() for k in ks]
                    impure = self._detect_impure_calls(fn_node)
                    extra_prompts = [{"call_site_id": c["call_site_id"], "system_prompt": c["prompt"].system_prompt, "user_prompt": c["prompt"].user_prompt_template} for c in llm_calls[1:] if c["prompt"].system_prompt or c["prompt"].user_prompt_template]
                    self.nodes.append(
                        AgentNode(
                            node_id=node_id,
                            label=fn_name,
                            framework=self._primary_framework(),
                            kind="llm_call",
                            model=first["model"],
                            prompt=first["prompt"],
                            tools=[ToolSpec(name=ic, is_pure=False, side_effects=[ic]) for ic in impure],
                            input_fields=sorted(set(consumed)),
                            output_fields=extract_dict_keys_returned(fn_node),
                            source_file=self.rel_path,
                            start_line=fn_node.lineno,
                            end_line=getattr(fn_node, "end_lineno", fn_node.lineno),
                            call_site_id=first["call_site_id"],
                            pure_computation=len(impure) == 0,
                            is_validation_gate=is_validation_name(fn_name, first["prompt"].system_prompt),
                            metadata={"prompt_forensics": {"additional_calls": extra_prompts}} if extra_prompts else {},
                        )
                    )
                    callsite_nodes_by_fn[fn_name] = node_id

            self._extract_intra_function_defuse(fn_node, callsite_nodes_by_fn)

        for lg_id, fn_ref in self.lg_nodes.items():
            if not any(n.node_id == lg_id for n in self.nodes) and callsite_nodes_by_fn.get(fn_ref) != lg_id:
                fn_obj = fn_defs.get(fn_ref)
                if fn_obj is not None:
                    self.nodes.append(
                        AgentNode(
                            node_id=lg_id,
                            label=lg_id,
                            framework="langgraph",
                            kind="deterministic",
                            source_file=self.rel_path,
                            start_line=fn_obj.lineno,
                            end_line=getattr(fn_obj, "end_lineno", fn_obj.lineno),
                            call_site_id=f"{self.rel_path}:{fn_obj.lineno}:{lg_id}",
                            is_validation_gate=is_validation_name(lg_id),
                        )
                    )

        for t_info in self.task_vars.values():
            tgt_ag = t_info["agent"]
            for ctx_var in t_info["context"]:
                src_ag = (self.task_vars.get(ctx_var) or {}).get("agent") or ctx_var
                if src_ag and tgt_ag and src_ag != tgt_ag:
                    self.edges.append(DataEdge(source_node=src_ag, target_node=tgt_ag, edge_kind="data_flow"))

    def _resolve_lg_alias(self, fn_name: str) -> str:
        for lg_id, ref in self.lg_nodes.items():
            if ref == fn_name:
                return lg_id
        return fn_name

    def _primary_framework(self) -> str:
        for fw in (
            "langgraph", "crewai", "pydantic_ai", "langchain", "llama_index", "dspy",
            "autogen", "smolagents", "openrouter", "google", "litellm", "anthropic", "openai", "groq",
        ):
            if fw in self.frameworks:
                return fw
        return "python"

    def _detect_impure_calls(self, fn_node: ast.AST) -> List[str]:
        found: List[str] = []
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call):
                cname = call_dotted_name(sub.func)
                low = cname.lower()
                if any(low.endswith(f".{h}") or h in low.split(".")[-1] for h in IMPURE_HINTS):
                    if not any(m in low for m in LLM_CALL_METHODS) and cname not in found:
                        found.append(cname)
        return found

    def _find_llm_calls_in_fn(self, fn_node: ast.AST) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for sub in ast.walk(fn_node):
            if not isinstance(sub, ast.Call):
                continue
            cname = call_dotted_name(sub.func)
            low_c = cname.lower()
            is_sdk = any(low_c.endswith(m) or low_c == m for m in LLM_CALL_METHODS)
            is_raw_http = is_http_llm_call(sub, cname)
            if not is_sdk and not is_raw_http:
                continue

            kws = {kw.arg: kw.value for kw in sub.keywords if kw.arg}
            j_model, j_sys, j_usr = extract_json_payload_fields(kws.get("json"))
            model_id = safe_str(kws.get("model")) or safe_str(kws.get("model_name")) or j_model or "openai/gpt-oss-120b"
            t_node, m_node = kws.get("temperature"), kws.get("max_tokens")
            temp_val = float(t_node.value) if isinstance(t_node, ast.Constant) and isinstance(t_node.value, (int, float)) else None
            max_tok = int(m_node.value) if isinstance(m_node, ast.Constant) and isinstance(m_node.value, int) else None
            sys_p, usr_p = extract_python_call_prompts(kws, self.module_consts)
            sys_p, usr_p = sys_p or j_sys, usr_p or j_usr
            url_hint = safe_str(sub.args[0]) if sub.args else (safe_str(kws.get("url")) or "")
            results.append({
                "call_site_id": f"{self.rel_path}:{sub.lineno}:{cname}",
                "model": ModelConfig(provider=infer_provider(self.frameworks, model_id, f"{cname} {url_hint or ''}"), model_id=model_id, temperature=temp_val, max_tokens=max_tok),
                "prompt": build_prompt_template(system_prompt=sys_p, user_prompt=usr_p),
            })
        return results

    def _extract_intra_function_defuse(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        callsite_nodes_by_fn: Dict[str, str],
    ) -> None:
        var_producer: Dict[str, str] = {}
        node_ids = {n.node_id for n in self.nodes} | set(callsite_nodes_by_fn) | set(self.lg_nodes.values())

        for stmt in ast.walk(fn_node):
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                continue
            target_var = stmt.targets[0].id
            call_node = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
            if not isinstance(call_node, ast.Call):
                continue
            callee = call_dotted_name(call_node.func).split(".")[-1]
            for sub in ast.walk(call_node):
                if isinstance(sub, ast.Name) and sub.id in var_producer and callee in node_ids:
                    src = var_producer[sub.id]
                    if src != callee:
                        self.edges.append(DataEdge(source_node=src, target_node=callee, edge_kind="data_flow"))
            if callee in node_ids or callee in callsite_nodes_by_fn:
                var_producer[target_var] = callsite_nodes_by_fn.get(callee, callee)


def scan_python_file(file_path: Path, rel_path: str) -> Tuple[List[AgentNode], List[DataEdge], Set[str], List[str]]:
    scanner = _PythonModuleScanner(file_path, rel_path)
    scanner.analyze()
    return scanner.nodes, scanner.edges, scanner.frameworks, scanner.warnings
