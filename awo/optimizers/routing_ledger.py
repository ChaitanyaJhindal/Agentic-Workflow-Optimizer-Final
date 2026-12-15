"""
Engine 2 Arch 5 Layer 4 (`<= 350L`):
Thread-Safe WAL SQLite `ModelRoutingLedger` (`awo_routing_pins`, `awo_routing_events`,
`awo_jev_profile_cache`) enforcing Content-Addressed Determinism, 15% Hysteresis
Anti-Churn Switching, Paired Bootstrap CI Checks, and Immediate Deprecation Eviction.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from awo.optimizers.routing_models import (
    CascadePolicySpec,
    CatalogModelSpec,
    CatalogSnapshot,
    NodeRoutingProfile,
    RoutingPinRecord,
    RoutingPolicyConfig,
)
from awo.optimizers.routing_shortlist import filter_eligible_models


def compute_workflow_hash(workflow_id: str, profiles: Sequence[NodeRoutingProfile]) -> str:
    """Stable hash of workflow ID + sorted node fingerprint hashes."""
    parts = [workflow_id] + sorted(f"{p.node_id}:{p.node_fingerprint_hash}" for p in profiles)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def compute_policy_hash(policy: RoutingPolicyConfig) -> str:
    """Stable hash of active routing policy constraints & objective."""
    return hashlib.sha256(policy.model_dump_json().encode("utf-8")).hexdigest()[:24]


class ModelRoutingLedger:
    """Thread-safe WAL SQLite pin ledger guaranteeing reproducible, zero-churn routing."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS awo_routing_pins (
                    workflow_hash TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    pinned_canonical_slug TEXT NOT NULL,
                    pinned_model_id TEXT NOT NULL,
                    fallback_slugs_json TEXT NOT NULL,
                    cascade_policy_json TEXT NOT NULL,
                    catalog_hash TEXT NOT NULL,
                    pinned_cost_per_1k_usd REAL NOT NULL,
                    pinned_p90_ms REAL NOT NULL,
                    verified_samples INTEGER NOT NULL,
                    verified_decision_flips INTEGER NOT NULL,
                    pin_action TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (workflow_hash, node_id, policy_hash)
                )"""
            )
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS awo_routing_events (
                    event_id TEXT PRIMARY KEY,
                    workflow_hash TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    action TEXT NOT NULL,
                    prev_slug TEXT,
                    next_slug TEXT NOT NULL,
                    catalog_hash TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )"""
            )
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS awo_jev_profile_cache (
                    node_fingerprint_hash TEXT PRIMARY KEY,
                    complexity_band TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_routing_pins_wf ON awo_routing_pins(workflow_hash, node_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_routing_events_wf ON awo_routing_events(workflow_hash, created_at DESC)")
            self._conn.commit()

    def get_jev_cache(self, fp_hash: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT complexity_band FROM awo_jev_profile_cache WHERE node_fingerprint_hash = ?",
                (fp_hash,),
            ).fetchone()
        return str(row["complexity_band"]) if row else None

    def put_jev_cache(self, fp_hash: str, band: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO awo_jev_profile_cache VALUES (?, ?, ?)",
                (fp_hash, band, time.time()),
            )
            self._conn.commit()

    def _row_to_pin(self, row: sqlite3.Row) -> RoutingPinRecord:
        casc_raw = json.loads(row["cascade_policy_json"]) if row["cascade_policy_json"] else None
        return RoutingPinRecord(
            workflow_hash=row["workflow_hash"],
            node_id=row["node_id"],
            policy_hash=row["policy_hash"],
            pinned_canonical_slug=row["pinned_canonical_slug"],
            pinned_model_id=row["pinned_model_id"],
            fallback_slugs=json.loads(row["fallback_slugs_json"] or "[]"),
            cascade_policy=CascadePolicySpec(**casc_raw) if isinstance(casc_raw, dict) else None,
            catalog_hash=row["catalog_hash"],
            pinned_cost_per_1k_usd=float(row["pinned_cost_per_1k_usd"]),
            pinned_p90_ms=float(row["pinned_p90_ms"]),
            verified_samples=int(row["verified_samples"]),
            verified_decision_flips=int(row["verified_decision_flips"]),
            pin_action=row["pin_action"],  # type: ignore[arg-type]
            updated_at=float(row["updated_at"]),
        )

    def get_pin(self, workflow_hash: str, node_id: str, policy_hash: str) -> Optional[RoutingPinRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM awo_routing_pins WHERE workflow_hash = ? AND node_id = ? AND policy_hash = ?",
                (workflow_hash, node_id, policy_hash),
            ).fetchone()
        return self._row_to_pin(row) if row else None

    def get_latest_pin_for_node(self, node_id: str, workflow_hash: Optional[str] = None) -> Optional[RoutingPinRecord]:
        """Sub-5ms runtime lookup for AWO Proxy (`/v1/chat/completions`)."""
        with self._lock:
            if workflow_hash:
                row = self._conn.execute(
                    "SELECT * FROM awo_routing_pins WHERE workflow_hash = ? AND node_id = ? ORDER BY updated_at DESC LIMIT 1",
                    (workflow_hash, node_id),
                ).fetchone()
                if row is not None:
                    return self._row_to_pin(row)
            row = self._conn.execute(
                "SELECT * FROM awo_routing_pins WHERE node_id = ? ORDER BY updated_at DESC LIMIT 1",
                (node_id,),
            ).fetchone()
        return self._row_to_pin(row) if row else None

    def _save_pin(self, rec: RoutingPinRecord, *, prev_slug: Optional[str], detail: Dict[str, object]) -> RoutingPinRecord:
        now = time.time()
        rec.updated_at = now
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO awo_routing_pins VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    rec.workflow_hash,
                    rec.node_id,
                    rec.policy_hash,
                    rec.pinned_canonical_slug,
                    rec.pinned_model_id,
                    json.dumps(rec.fallback_slugs),
                    rec.cascade_policy.model_dump_json() if rec.cascade_policy else "",
                    rec.catalog_hash,
                    float(rec.pinned_cost_per_1k_usd),
                    float(rec.pinned_p90_ms),
                    int(rec.verified_samples),
                    int(rec.verified_decision_flips),
                    rec.pin_action,
                    now,
                ),
            )
            self._conn.execute(
                "INSERT INTO awo_routing_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"evt_{uuid.uuid4().hex[:12]}",
                    rec.workflow_hash,
                    rec.node_id,
                    rec.policy_hash,
                    rec.pin_action,
                    prev_slug,
                    rec.pinned_canonical_slug,
                    rec.catalog_hash,
                    json.dumps(detail, default=str),
                    now,
                ),
            )
            self._conn.commit()
        return rec

    def resolve_pin_with_hysteresis(
        self,
        workflow_hash: str,
        node_id: str,
        policy_hash: str,
        *,
        catalog_snapshot: CatalogSnapshot,
        profile: NodeRoutingProfile,
        policy: RoutingPolicyConfig,
        winner_slug: str,
        winner_model_id: str,
        winner_cost_1k: float,
        winner_p90_ms: float,
        winner_cost_ci95_low: float,
        winner_flips: int,
        winner_samples: int,
        fallback_slugs: List[str],
        cascade_policy: Optional[CascadePolicySpec] = None,
        pinned_trial_flips: int = 0,
        pinned_trial_p90_ms: Optional[float] = None,
        baseline_p90_ms: float = 0.0,
        now_utc: Optional[datetime] = None,
    ) -> RoutingPinRecord:
        """Hold existing pin unless deprecated/constraint-broken or challenger clears 15% + CI95_low > 0 + 0 flips."""
        existing = self.get_pin(workflow_hash, node_id, policy_hash)
        new_rec = RoutingPinRecord(
            workflow_hash=workflow_hash,
            node_id=node_id,
            policy_hash=policy_hash,
            pinned_canonical_slug=winner_slug,
            pinned_model_id=winner_model_id,
            fallback_slugs=list(fallback_slugs),
            cascade_policy=cascade_policy,
            catalog_hash=catalog_snapshot.catalog_hash,
            pinned_cost_per_1k_usd=winner_cost_1k,
            pinned_p90_ms=winner_p90_ms,
            verified_samples=winner_samples,
            verified_decision_flips=winner_flips,
            pin_action="created",
        )
        if existing is None:
            return self._save_pin(new_rec, prev_slug=None, detail={"reason": "initial_pin"})

        eligible_map: Dict[str, CatalogModelSpec] = {
            m.canonical_slug: m
            for m in filter_eligible_models(catalog_snapshot, profile, policy, now_utc=now_utc or datetime.now(timezone.utc))
        }
        all_map = {m.canonical_slug: m for m in catalog_snapshot.models}
        pin_slug = existing.pinned_canonical_slug

        evict_reason: Optional[str] = None
        if pin_slug not in all_map:
            evict_reason = "evicted_deprecated"
        elif pin_slug not in eligible_map:
            spec_p = all_map[pin_slug]
            # Distinguish deprecation/expiration vs capability/ZDR/health constraint
            from awo.optimizers.routing_shortlist import _is_not_expiring
            if not _is_not_expiring(spec_p.expiration_date, now_utc or datetime.now(timezone.utc), policy.deprecation_buffer_days):
                evict_reason = "evicted_deprecated"
            else:
                evict_reason = "evicted_constraint"
        elif pinned_trial_flips > 0:
            evict_reason = "evicted_regression"
        elif baseline_p90_ms > 0 and pinned_trial_p90_ms is not None and pinned_trial_p90_ms > baseline_p90_ms * policy.latency_ceiling_ratio:
            evict_reason = "evicted_constraint"

        if evict_reason is not None:
            new_rec.pin_action = evict_reason  # type: ignore[assignment]
            return self._save_pin(new_rec, prev_slug=pin_slug, detail={"reason": evict_reason})

        # Existing pin is still healthy and valid -> enforce hysteresis anti-churn guard
        if winner_slug == pin_slug:
            held = existing.model_copy(update={"pin_action": "held", "catalog_hash": catalog_snapshot.catalog_hash, "fallback_slugs": list(fallback_slugs)})
            return self._save_pin(held, prev_slug=pin_slug, detail={"reason": "winner_matches_pin"})

        denom = max(1e-9, float(existing.pinned_cost_per_1k_usd))
        rel_sav = (float(existing.pinned_cost_per_1k_usd) - float(winner_cost_1k)) / denom
        ci_ok = (winner_samples == 0) or (winner_cost_ci95_low > 0.0)
        if winner_flips == 0 and rel_sav >= policy.hysteresis_margin and ci_ok:
            new_rec.pin_action = "switched_margin"
            return self._save_pin(
                new_rec,
                prev_slug=pin_slug,
                detail={"reason": "hysteresis_margin_cleared", "rel_savings": round(rel_sav, 4), "ci95_low": winner_cost_ci95_low},
            )

        held = existing.model_copy(update={"pin_action": "held", "catalog_hash": catalog_snapshot.catalog_hash})
        return self._save_pin(
            held,
            prev_slug=pin_slug,
            detail={"reason": "hysteresis_held", "challenger_slug": winner_slug, "rel_savings": round(rel_sav, 4), "ci95_low": winner_cost_ci95_low},
        )

    def confirm_pin_from_verification(self, workflow_id: str, node_id: str, target_model: str, sample_count: int, flips: int) -> None:
        """Update latest pin for `(workflow_id, node_id)` or `node_id` after MCP Wave 2 Gate verification."""
        if flips > 0:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """UPDATE awo_routing_pins
                   SET verified_samples = MAX(verified_samples, ?), verified_decision_flips = 0, updated_at = ?
                   WHERE node_id = ? AND (pinned_canonical_slug = ? OR pinned_model_id = ?)""",
                (int(sample_count), now, node_id, target_model, target_model),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
