"""
Agent 7: Approval Recommendation Agent
Evaluates consolidated evidence and formulates a structured approval outcome.
"""

import json
from crewai import Agent, Task
from common.agent_runner import create_groq_llm_for_agent

AGENT_ID = "approval_recommendation_agent"

def _unwrap_stage_dict(consolidated_evidence: dict, primary_key: str, nested_key: str, fallback_key: str) -> dict:
    """Resolve either nested workflow.py stage_evidence dicts or flat unit-test dicts."""
    val = consolidated_evidence.get(primary_key)
    if isinstance(val, dict):
        nested = val.get(nested_key)
        if isinstance(nested, dict):
            return nested
        return val
    fb = consolidated_evidence.get(fallback_key)
    return fb if isinstance(fb, dict) else {}


def deterministic_recommendation_rule(consolidated_evidence: dict) -> dict:
    """Deterministic baseline decision rule engine."""
    val_dict = _unwrap_stage_dict(consolidated_evidence, "validation", "deterministic_audit", "validation")
    dup_dict = _unwrap_stage_dict(consolidated_evidence, "duplicate_detection", "deterministic_duplicates", "duplicate")
    po_dict = _unwrap_stage_dict(consolidated_evidence, "po_matching", "deterministic_match", "po_match")
    pol_dict = _unwrap_stage_dict(consolidated_evidence, "policy_compliance", "deterministic_compliance", "policy")

    if "validation_status" in val_dict:
        val_status = val_dict.get("validation_status", "PASSED")
    elif "is_arithmetic_valid" in val_dict:
        val_status = "PASSED" if val_dict.get("is_arithmetic_valid") else "FAILED"
    else:
        val_status = "PASSED"

    if "duplicate_status" in dup_dict:
        dup_status = dup_dict.get("duplicate_status", "NONE")
    elif dup_dict.get("exact_matches"):
        dup_status = "EXACT_DUPLICATE"
    elif dup_dict.get("potential_matches") or dup_dict.get("is_duplicate"):
        dup_status = "POTENTIAL_DUPLICATE"
    else:
        dup_status = "NONE"

    po_status = po_dict.get("po_match_status") or po_dict.get("match_status") or "EXACT_MATCH"
    is_compliant = pol_dict.get("is_compliant", True)

    # Rejection triggers
    if val_status == "FAILED" or dup_status == "EXACT_DUPLICATE":
        return {
            "recommended_outcome": "rejected",
            "primary_reason": "Arithmetic calculation failure or confirmed exact duplicate invoice submission."
        }
    if not is_compliant:
        critical_violations = [v for v in pol_dict.get("violations", []) if v.get("severity") == "critical"]
        if critical_violations:
            return {
                "recommended_outcome": "rejected",
                "primary_reason": "Critical policy violation (e.g., suspended supplier or unapproved vendor)."
            }
        return {
            "recommended_outcome": "needs_review",
            "primary_reason": "Policy threshold flag requiring manager review."
        }

    # Review triggers
    if po_status in ["PO_NOT_FOUND", "MISSING_PO_REFERENCE", "DISCREPANCY_DETECTED"] or dup_status == "POTENTIAL_DUPLICATE":
        return {
            "recommended_outcome": "needs_review",
            "primary_reason": "Purchase order mismatch, missing PO, or potential duplicate warning."
        }

    return {
        "recommended_outcome": "recommended_for_approval",
        "primary_reason": "All validation, 3-way matching, compliance checks, and duplicate scans passed successfully."
    }

def create_agent(llm=None) -> Agent:
    if llm is None:
        llm, _ = create_groq_llm_for_agent(AGENT_ID)
    return Agent(
        role="Accounts Payable Decision Authority",
        goal="Determine final payment recommendation (recommended_for_approval, rejected, or needs_review) based on factual evidence.",
        backstory="An executive accounts payable controller applying strict fiduciary oversight to payment approvals.",
        llm=llm,
        verbose=False
    )

def create_task(agent: Agent, consolidated_evidence: dict) -> Task:
    rule_guidance = deterministic_recommendation_rule(consolidated_evidence)
    description = (
        f"Formulate a structured approval recommendation for this invoice.\n"
        f"Consolidated Evidence from all preceding stages:\n{json.dumps(consolidated_evidence, indent=2)}\n\n"
        f"Deterministic Decision Guidance:\n{json.dumps(rule_guidance, indent=2)}\n\n"
        f"Instructions:\n"
        f"1. Select outcome: 'recommended_for_approval', 'rejected', or 'needs_review'.\n"
        f"2. Provide explicit justification referencing PO match status, policy IDs, math audit, and duplicate findings.\n"
        f"3. Note: NEVER execute real financial transactions.\n"
        f"Return strictly valid JSON with keys: 'recommendation' ('recommended_for_approval', 'rejected', or 'needs_review'), 'justification', and 'conditions'."
    )
    expected_output = "Strictly valid JSON containing recommendation, justification, and conditions."
    return Task(
        description=description,
        expected_output=expected_output,
        agent=agent
    )
