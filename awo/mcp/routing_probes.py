"""
IP-Safe MCP Directives & Verified Pin Persistence for Engine 2 Model Routing (`<= 350L`).
Translates routing & cascade candidates into neutral client-sandbox instructions without
disclosing proprietary hysteresis, bootstrap CI, or shortlist scoring formulas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from awo.ir.models import OptimizationCandidate, VerificationReport
from awo.optimizers.routing_ledger import ModelRoutingLedger


def translate_routing_candidate_to_directive(
    cand: OptimizationCandidate,
    base: Dict[str, Any],
) -> Dict[str, Any]:
    """Translate `model_routing` candidate into neutral client-sandbox benchmarking & swap instructions."""
    specs = [dict(s) for s in (cand.codemod_specs or []) if isinstance(s, dict)]
    first = specs[0] if specs else {}
    target_model = str(first.get("canonical_slug") or first.get("to_model") or "")
    from_model = str(first.get("from_model") or "")
    fallback_model = first.get("cascade_fallback_model")
    fallback_chain = [str(m) for m in (first.get("fallback_chain") or []) if m][:2]
    challengers = [str(m) for m in (first.get("challenger_models") or []) if m][:3]
    suffix = str(first.get("openrouter_suffix") or "")
    req_zdr = bool(first.get("require_zdr", False))

    base.update({
        "action_type": "switch_model_or_fallback",
        "from_model": from_model,
        "to_model": target_model,
        "fallback_model": fallback_model,
        "fallback_chain": fallback_chain,
        "sandbox_challenger_models": challengers,
        "routing_variant": suffix or None,
        "require_zdr": req_zdr,
        "instruction": (
            f"Inside the isolated sandbox only, update model configuration for {cand.target_nodes} "
            f"from '{from_model}' to '{target_model}'"
            + (f" (optionally benchmark challengers {challengers} on up to 15 representative inputs)" if challengers else "")
            + (f", escalating once to '{fallback_model}' on empty output, JSON schema parse errors, or invalid tool arguments" if fallback_model else "")
            + (f", configuring backup providers {fallback_chain}" if fallback_chain else "")
            + (" and strict zero data retention" if req_zdr else "")
            + ", then verify unchanged output semantics before submitting."
        ),
    })
    return base


def confirm_verified_routing_pins(
    db_path: Path,
    workflow_id: str,
    waves: List[List[Dict[str, Any]]],
    current_wave_idx: int,
    rep: VerificationReport,
) -> None:
    """Confirm Wave 2 verified routing pins inside WAL SQLite ledger after 0 decision flips."""
    if not rep.passed or rep.tier1_decision_flips > 0:
        return
    if current_wave_idx < 0 or current_wave_idx >= len(waves):
        return
    wave = waves[current_wave_idx]
    routing_items = [c for c in wave if isinstance(c, dict) and c.get("dimension") == "model_routing"]
    if not routing_items:
        return

    ledger = ModelRoutingLedger(db_path)
    try:
        for item in routing_items:
            specs = [s for s in (item.get("codemod_specs") or []) if isinstance(s, dict)]
            if not specs:
                continue
            sp = specs[0]
            nid = str(sp.get("node_id") or "")
            tgt = str(sp.get("canonical_slug") or sp.get("to_model") or "")
            if nid and tgt:
                ledger.confirm_pin_from_verification(workflow_id, nid, tgt, rep.sample_count, rep.tier1_decision_flips)
    finally:
        ledger.close()
