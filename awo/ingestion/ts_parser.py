"""
TypeScript / JavaScript scanner for OpenAI Node SDK, Anthropic TS SDK, Vercel AI SDK, and LangGraphJS.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from awo.ingestion.prompt_polyglot import extract_ts_call_prompts
from awo.ingestion.shared import build_prompt_template, infer_provider, is_validation_name
from awo.ir.models import AgentNode, DataEdge, ModelConfig, ToolSpec

_TS_MUTATING_RE = re.compile(
    r"(?:method\s*:\s*['\"`](?:POST|PUT|PATCH|DELETE)['\"`]"
    r"|(?:fs|db|sql|prisma\.[a-zA-Z0-9_]+|store|client)\.(?:write|writeFile|writeFileSync|insert|update|delete|create|upsert)"
    r"|(?:axios|got)\.(?:post|put|patch|delete)\s*\()",
    re.IGNORECASE,
)

_TS_LLM_RE = re.compile(
    r"(?:const|let|var)?\s*(?:([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*)?(?:await\s+)?"
    r"([a-zA-Z0-9_\.]*(?:chat\.completions\.create|messages\.create|generateText|streamText|generateObject|generateContent|fetch|axios\.post))\s*\(",
    re.MULTILINE,
)
_TS_HTTP_LLM_HINT_RE = re.compile(
    r"(?:/chat/completions|/messages|/responses|generateContent|openrouter|api\.openai\.com|api\.anthropic\.com|api\.groq\.com|generativelanguage)",
    re.IGNORECASE,
)
_TS_MODEL_RE = re.compile(r"\bmodel\s*:\s*['\"`]([^'\"`]+)['\"`]")
_TS_LG_NODE_RE = re.compile(r"\.addNode\(\s*['\"]([^'\"]+)['\"]\s*,\s*([a-zA-Z_][a-zA-Z0-9_]*)")
_TS_LG_EDGE_RE = re.compile(r"\.addEdge\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]")


def _call_statement_end(src: str, open_paren: int) -> int:
    """Return exclusive index right after matching `)` for the JS/TS call expression."""
    depth, quote, esc = 0, "", False
    n = len(src)
    for i in range(open_paren, min(n, open_paren + 2000)):
        ch = src[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and quote:
            esc = True
            continue
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return min(n, open_paren + 300)


def scan_ts_file(file_path: Path, rel_path: str) -> Tuple[List[AgentNode], List[DataEdge], Set[str]]:
    src = file_path.read_text(encoding="utf-8", errors="replace")
    fws: Set[str] = set()
    if "from 'ai'" in src or 'from "ai"' in src or "generateText(" in src:
        fws.add("vercel_ai_sdk")
    if "@anthropic-ai/sdk" in src:
        fws.add("anthropic")
    if "openai" in src.lower():
        fws.add("openai")
    if "@langchain/langgraph" in src:
        fws.add("langgraph_js")
    if "@google/generative-ai" in src or "@google/genai" in src:
        fws.add("google")
    if "groq-sdk" in src:
        fws.add("groq")
    if "openrouter" in src.lower():
        fws.add("openrouter")

    nodes: List[AgentNode] = []
    edges: List[DataEdge] = []
    lg_map: Dict[str, str] = {m.group(2): m.group(1) for m in _TS_LG_NODE_RE.finditer(src)}

    for m in _TS_LG_EDGE_RE.finditer(src):
        s_id, t_id = m.group(1), m.group(2)
        if s_id not in ("__start__", "START") and t_id not in ("__end__", "END"):
            edges.append(DataEdge(source_node=s_id, target_node=t_id, edge_kind="control_flow"))

    lines = src.splitlines()
    var_order: List[Tuple[str, str]] = []
    for idx, match in enumerate(_TS_LLM_RE.finditer(src), start=1):
        var_name = match.group(1) or f"ts_call_{idx}"
        fn_call = match.group(2)
        start_line = src[: match.start()].count("\n") + 1
        call_end = _call_statement_end(src, match.end() - 1)
        snippet = src[match.start() : call_end]
        is_http_llm = fn_call.endswith(("fetch", "axios.post"))
        if is_http_llm and not _TS_HTTP_LLM_HINT_RE.search(snippet):
            continue
        model_m = _TS_MODEL_RE.search(snippet)
        model_id = model_m.group(1) if model_m else "gpt-4o-mini"
        sys_p, usr_p = extract_ts_call_prompts(snippet)
        node_id = lg_map.get(var_name, var_name)
        fw = "vercel_ai_sdk" if "generate" in fn_call or "stream" in fn_call else infer_provider(fws, model_id)
        scan_snippet = (
            re.sub(r"method\s*:\s*['\"`]POST['\"`]", "", snippet, flags=re.IGNORECASE)
            if is_http_llm
            else snippet
        )
        mut_matches = [hm.group(0)[:48] for hm in _TS_MUTATING_RE.finditer(scan_snippet)]
        ts_tools = [ToolSpec(name=m, is_pure=False, side_effects=[m.lower()]) for m in mut_matches[:4]]
        is_known_impure = bool(ts_tools)
        nodes.append(
            AgentNode(
                node_id=node_id,
                label=var_name,
                framework=fw,
                kind="llm_call",
                model=ModelConfig(provider=infer_provider(fws, model_id), model_id=model_id),
                prompt=build_prompt_template(system_prompt=sys_p, user_prompt=usr_p),
                tools=ts_tools,
                source_file=rel_path,
                start_line=start_line,
                end_line=min(len(lines), start_line + snippet.count("\n") + 1),
                call_site_id=f"{rel_path}:{start_line}:{fn_call}",
                pure_computation=not is_known_impure,
                purity_status="known_impure" if is_known_impure else "unknown_opaque",
                is_validation_gate=is_validation_name(var_name, sys_p),
                metadata={"prompt_forensics": {"statement_start": match.start(), "statement_end": call_end}},
            )
        )
        for prev_var, prev_nid in var_order:
            if prev_nid != node_id and re.search(rf"\b{re.escape(prev_var)}\b", snippet):
                edges.append(DataEdge(source_node=prev_nid, target_node=node_id, edge_kind="data_flow"))
        var_order.append((var_name, node_id))

    return nodes, edges, fws
