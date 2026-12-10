"""
Tamper-Evident Cryptographically Hash-Chained SQLite Savings Ledger & Gain-Share Billing.
Every dollar saved via caching, model routing, handoff pruning, or topology compression
is appended into an immutable SHA-256 chain per workspace/system for auditable enterprise ROI.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel


class SavingsEntry(BaseModel):
    entry_id: str
    tenant_id: str
    workflow_id: str
    mechanism: str
    model_requested: str
    model_routed: str
    tokens_saved: int
    baseline_cost_usd: float
    optimized_cost_usd: float
    saved_usd: float
    prev_hash: str
    entry_hash: str
    created_at: float


def _compute_entry_hash(
    *,
    entry_id: str,
    tenant_id: str,
    workflow_id: str,
    mechanism: str,
    model_requested: str,
    model_routed: str,
    tokens_saved: int,
    baseline_cost_usd: float,
    optimized_cost_usd: float,
    saved_usd: float,
    prev_hash: str,
    created_at: float,
) -> str:
    payload = {
        "entry_id": entry_id,
        "tenant_id": tenant_id,
        "workflow_id": workflow_id,
        "mechanism": mechanism,
        "model_requested": model_requested,
        "model_routed": model_routed,
        "tokens_saved": int(tokens_saved),
        "baseline_cost_usd": round(float(baseline_cost_usd), 8),
        "optimized_cost_usd": round(float(optimized_cost_usd), 8),
        "saved_usd": round(float(saved_usd), 8),
        "prev_hash": prev_hash,
        "created_at": round(float(created_at), 6),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SavingsLedger:
    """Thread-safe tamper-evident SQLite savings ledger."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS savings_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT UNIQUE NOT NULL,
                    tenant_id TEXT NOT NULL,
                    workflow_id TEXT NOT NULL,
                    mechanism TEXT NOT NULL,
                    model_requested TEXT NOT NULL,
                    model_routed TEXT NOT NULL,
                    tokens_saved INTEGER NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    optimized_cost_usd REAL NOT NULL,
                    saved_usd REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_savings_tenant ON savings_ledger(tenant_id, id)"
            )
            self._conn.commit()

    def record_saving(
        self,
        *,
        tenant_id: str = "default",
        workflow_id: str = "proxy_default",
        mechanism: str,
        model_requested: str,
        model_routed: str,
        tokens_saved: int,
        baseline_cost_usd: float,
        optimized_cost_usd: float,
    ) -> SavingsEntry:
        entry_id = f"sav_{uuid.uuid4().hex[:12]}"
        created_at = round(time.time(), 6)
        b_cost = round(max(0.0, float(baseline_cost_usd)), 8)
        o_cost = round(max(0.0, float(optimized_cost_usd)), 8)
        saved = round(max(0.0, b_cost - o_cost), 8)

        with self._lock:
            row = self._conn.execute(
                "SELECT entry_hash FROM savings_ledger ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row[0]) if row else "GENESIS"
            entry_hash = _compute_entry_hash(
                entry_id=entry_id,
                tenant_id=tenant_id,
                workflow_id=workflow_id,
                mechanism=mechanism,
                model_requested=model_requested,
                model_routed=model_routed,
                tokens_saved=tokens_saved,
                baseline_cost_usd=b_cost,
                optimized_cost_usd=o_cost,
                saved_usd=saved,
                prev_hash=prev_hash,
                created_at=created_at,
            )
            self._conn.execute(
                """
                INSERT INTO savings_ledger (
                    entry_id, tenant_id, workflow_id, mechanism,
                    model_requested, model_routed, tokens_saved,
                    baseline_cost_usd, optimized_cost_usd, saved_usd,
                    prev_hash, entry_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    tenant_id,
                    workflow_id,
                    mechanism,
                    model_requested,
                    model_routed,
                    int(tokens_saved),
                    b_cost,
                    o_cost,
                    saved,
                    prev_hash,
                    entry_hash,
                    created_at,
                ),
            )
            self._conn.commit()

        return SavingsEntry(
            entry_id=entry_id,
            tenant_id=tenant_id,
            workflow_id=workflow_id,
            mechanism=mechanism,
            model_requested=model_requested,
            model_routed=model_routed,
            tokens_saved=int(tokens_saved),
            baseline_cost_usd=b_cost,
            optimized_cost_usd=o_cost,
            saved_usd=saved,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

    def verify_chain(self) -> Dict[str, Any]:
        """Recompute SHA-256 hash links from GENESIS to verify zero tampering."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, entry_id, tenant_id, workflow_id, mechanism,
                       model_requested, model_routed, tokens_saved,
                       baseline_cost_usd, optimized_cost_usd, saved_usd,
                       prev_hash, entry_hash, created_at
                FROM savings_ledger
                ORDER BY id ASC
                """
            ).fetchall()

        expected_prev = "GENESIS"
        for row in rows:
            (
                row_id,
                entry_id,
                tenant_id,
                wf_id,
                mech,
                m_req,
                m_rt,
                tok_sav,
                b_cost,
                o_cost,
                saved,
                prev_hash,
                entry_hash,
                created_at,
            ) = row
            if prev_hash != expected_prev:
                return {
                    "valid": False,
                    "entries_checked": len(rows),
                    "broken_entry_id": entry_id,
                    "reason": f"prev_hash mismatch on row {row_id}",
                }
            recomputed = _compute_entry_hash(
                entry_id=entry_id,
                tenant_id=tenant_id,
                workflow_id=wf_id,
                mechanism=mech,
                model_requested=m_req,
                model_routed=m_rt,
                tokens_saved=tok_sav,
                baseline_cost_usd=b_cost,
                optimized_cost_usd=o_cost,
                saved_usd=saved,
                prev_hash=prev_hash,
                created_at=created_at,
            )
            if recomputed != entry_hash:
                return {
                    "valid": False,
                    "entries_checked": len(rows),
                    "broken_entry_id": entry_id,
                    "reason": f"entry_hash mismatch on row {row_id}",
                }
            expected_prev = entry_hash

        return {
            "valid": True,
            "entries_checked": len(rows),
            "head_hash": expected_prev,
        }

    def tenant_summary(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if tenant_id:
                rows = self._conn.execute(
                    """
                    SELECT mechanism, tokens_saved, baseline_cost_usd, optimized_cost_usd, saved_usd
                    FROM savings_ledger WHERE tenant_id = ?
                    """,
                    (tenant_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT mechanism, tokens_saved, baseline_cost_usd, optimized_cost_usd, saved_usd
                    FROM savings_ledger
                    """
                ).fetchall()

        tot_base = sum(float(r[2]) for r in rows)
        tot_opt = sum(float(r[3]) for r in rows)
        tot_sav = sum(float(r[4]) for r in rows)
        tot_tok = sum(int(r[1]) for r in rows)
        by_mech: Dict[str, Dict[str, Any]] = {}
        for mech, toks, b, o, s in rows:
            m = by_mech.setdefault(mech, {"events": 0, "tokens_saved": 0, "saved_usd": 0.0})
            m["events"] += 1
            m["tokens_saved"] += int(toks)
            m["saved_usd"] = round(m["saved_usd"] + float(s), 6)

        chain = self.verify_chain()
        return {
            "tenant_id": tenant_id or "all",
            "total_events": len(rows),
            "total_tokens_saved": tot_tok,
            "total_baseline_cost_usd": round(tot_base, 6),
            "total_optimized_cost_usd": round(tot_opt, 6),
            "total_saved_usd": round(tot_sav, 6),
            "effective_savings_pct": round((tot_sav / tot_base) * 100.0, 2) if tot_base > 0 else 0.0,
            "by_mechanism": by_mech,
            "chain_integrity": chain,
        }

    def generate_gain_share_invoice(
        self,
        tenant_id: str = "default",
        *,
        gain_share_pct: float = 20.0,
        platform_fee_usd: float = 0.0,
    ) -> Dict[str, Any]:
        summary = self.tenant_summary(tenant_id)
        verified_sav = float(summary["total_saved_usd"])
        gain_fee = round(verified_sav * (float(gain_share_pct) / 100.0), 6)
        total_due = round(float(platform_fee_usd) + gain_fee, 6)
        net_retained = round(max(0.0, verified_sav - gain_fee), 6)
        return {
            "tenant_id": tenant_id,
            "currency": "USD",
            "total_baseline_spend_usd": summary["total_baseline_cost_usd"],
            "total_optimized_spend_usd": summary["total_optimized_cost_usd"],
            "verified_savings_usd": verified_sav,
            "gain_share_pct": gain_share_pct,
            "gain_share_fee_usd": gain_fee,
            "platform_base_fee_usd": round(float(platform_fee_usd), 2),
            "total_invoice_due_usd": total_due,
            "net_customer_retained_usd": net_retained,
            "chain_verified": summary["chain_integrity"]["valid"],
            "head_hash": summary["chain_integrity"].get("head_hash"),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
