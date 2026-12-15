"""
Dynamic Live OpenRouter Catalog & Endpoint Telemetry Client (`<= 350L`):
Ingests `GET /api/v1/models` and targeted `GET /api/v1/models/{author}/{slug}/endpoints`,
quantizes noisy telemetry, hashes canonical catalog state, and caches snapshots in WAL SQLite (24h TTL).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote

import httpx

from awo.config import AWOSettings, scrub_secrets
from awo.optimizers.routing_models import CatalogModelSpec, CatalogSnapshot
from awo.providers.base import MODEL_PRICING_CATALOG


def quantize_latency_ms(seconds_val: Optional[float]) -> Optional[int]:
    if seconds_val is None or isinstance(seconds_val, bool):
        return None
    return int(round(max(0.0, float(seconds_val) * 1000.0) / 100.0) * 100)


def quantize_tps(tps_val: Optional[float]) -> Optional[int]:
    if tps_val is None or isinstance(tps_val, bool):
        return None
    return int(max(0, round(float(tps_val) / 10.0) * 10))


def quantize_uptime_pct(uptime_val: Optional[float]) -> Optional[int]:
    if uptime_val is None or isinstance(uptime_val, bool):
        return None
    val = float(uptime_val)
    return int(max(0, min(100, math.floor(val * 100.0 if val <= 1.0 else val))))


def compute_catalog_hash(models: Sequence[CatalogModelSpec]) -> str:
    """Compute deterministic SHA-256 over quantized, canonically sorted model specs."""
    canonical = [
        {
            "canonical_slug": m.canonical_slug, "model_id": m.model_id, "provider": m.provider,
            "context_length": m.context_length, "max_completion_tokens": m.max_completion_tokens,
            "prompt": round(m.prompt_price_per_token_usd, 12), "completion": round(m.completion_price_per_token_usd, 12),
            "cache_read": round(m.cache_read_price_per_token_usd, 12) if m.cache_read_price_per_token_usd is not None else None,
            "params": sorted(m.supported_parameters), "exp": m.expiration_date, "zdr": m.zdr_supported,
            "status": m.endpoint_status, "uptime_q": m.uptime_pct_q, "p50_ms_q": m.p50_latency_ms_q,
            "p90_ms_q": m.p90_latency_ms_q, "p50_tps_q": m.p50_tps_q,
        }
        for m in sorted(models, key=lambda x: (x.canonical_slug, x.model_id))
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_openrouter_models_payload(
    payload: Dict[str, Any], *, provider: str = "openrouter", ttl_seconds: int = 86400, fetched_at_epoch: Optional[int] = None,
) -> CatalogSnapshot:
    """Parse OpenRouter `GET /api/v1/models` JSON into quantized `CatalogSnapshot`."""
    specs: List[CatalogModelSpec] = []
    seen: set[str] = set()
    for item in (payload.get("data") if isinstance(payload, dict) else []) or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        mid = str(item["id"]).strip()
        pricing = item.get("pricing") or {}
        p_in, p_out = _safe_float(pricing.get("prompt")), _safe_float(pricing.get("completion"))
        if p_in is None or p_out is None or p_in < 0.0 or p_out < 0.0:
            continue
        p_cache = _safe_float(pricing.get("input_cache_read"))
        if p_cache is not None and p_cache < 0.0:
            p_cache = None

        top = item.get("top_provider") or {}
        m_ctx, tp_ctx = int(item.get("context_length") or 8192), int(top["context_length"]) if top.get("context_length") else 0
        ctx_len = min(m_ctx, tp_ctx) if (m_ctx > 0 and tp_ctx > 0) else max(m_ctx, tp_ctx, 4096)
        arch = item.get("architecture") or {}
        slug = str(item.get("canonical_slug") or mid).strip()
        if slug in seen:
            continue
        seen.add(slug)
        specs.append(CatalogModelSpec(
            model_id=mid, canonical_slug=slug, provider=provider, context_length=ctx_len,
            max_completion_tokens=int(top["max_completion_tokens"]) if top.get("max_completion_tokens") else None,
            prompt_price_per_token_usd=p_in, completion_price_per_token_usd=p_out, cache_read_price_per_token_usd=p_cache,
            input_modalities=[str(x).lower() for x in (arch.get("input_modalities") or ["text"])],
            output_modalities=[str(x).lower() for x in (arch.get("output_modalities") or ["text"])],
            supported_parameters=[str(x) for x in (item.get("supported_parameters") or [])],
            expiration_date=str(item["expiration_date"]) if item.get("expiration_date") else None,
            zdr_supported=bool(item.get("zdr", False)),
        ))

    now_i = int(fetched_at_epoch if fetched_at_epoch is not None else time.time())
    bucket_epoch = now_i - (now_i % max(60, int(ttl_seconds)))
    return CatalogSnapshot(provider=provider, fetched_at_epoch=bucket_epoch, ttl_seconds=int(ttl_seconds), catalog_hash=compute_catalog_hash(specs), models=specs)


def merge_endpoints_telemetry(spec: CatalogModelSpec, endpoints_payload: Dict[str, Any]) -> CatalogModelSpec:
    """Null-safely merge `GET /api/v1/models/{author}/{slug}/endpoints` metrics into `CatalogModelSpec`."""
    data = endpoints_payload.get("data") if isinstance(endpoints_payload, dict) else None
    ep_list = (data.get("endpoints") if isinstance(data, dict) else data) or []
    if not isinstance(ep_list, list) or not ep_list:
        return spec

    healthy = [e for e in ep_list if isinstance(e, dict) and str(e.get("status") or "up").lower() != "down"]
    pool = healthy or [e for e in ep_list if isinstance(e, dict)]
    if not pool:
        return spec

    def _ep_key(ep: Dict[str, Any]) -> tuple:
        lat = ep.get("latency_last_30m") or {}
        p50 = _safe_float(lat.get("p50") if isinstance(lat, dict) else None)
        return (0 if str(ep.get("status") or "up").lower() == "up" else 1, p50 if p50 is not None else 9999.0)

    best = min(pool, key=_ep_key)
    lat_obj = best.get("latency_last_30m") if isinstance(best.get("latency_last_30m"), dict) else {}
    tps_obj = best.get("throughput_last_30m") if isinstance(best.get("throughput_last_30m"), dict) else {}
    p50_q, p90_q = quantize_latency_ms(_safe_float(lat_obj.get("p50"))), quantize_latency_ms(_safe_float(lat_obj.get("p90")))
    tps_q, up_q = quantize_tps(_safe_float(tps_obj.get("p50"))), quantize_uptime_pct(_safe_float(best.get("uptime_last_30m")))
    st_raw = str(best.get("status") or "unknown").lower()
    zdr_any = spec.zdr_supported or any(isinstance(e, dict) and str(e.get("status") or "up").lower() != "down" and (bool(e.get("zdr")) or str(e.get("data_collection") or "").lower() == "deny") for e in ep_list)
    return spec.model_copy(update={
        "endpoint_status": st_raw if st_raw in ("up", "degraded", "down") else "unknown",
        "uptime_pct_q": up_q, "p50_latency_ms_q": p50_q, "p90_latency_ms_q": p90_q, "p50_tps_q": tps_q,
        "telemetry_available": (p50_q is not None or tps_q is not None or up_q is not None), "zdr_supported": zdr_any,
    })


def estimate_catalog_cost_per_1k(
    spec: CatalogModelSpec, effective_prompt_tokens: int, mean_completion_tokens: int, cache_read_ratio: float = 0.0,
) -> float:
    """Compute weighted USD cost per 1,000 invocations using exact prompt/cache_read/completion rates."""
    ratio = max(0.0, min(1.0, float(cache_read_ratio)))
    r_in = spec.prompt_price_per_token_usd
    r_cache = spec.cache_read_price_per_token_usd if spec.cache_read_price_per_token_usd is not None else r_in
    per_call = max(0, int(effective_prompt_tokens)) * ((1.0 - ratio) * r_in + ratio * r_cache) + max(0, int(mean_completion_tokens)) * spec.completion_price_per_token_usd
    return round(per_call * 1000.0, 6)


def build_legacy_adapter_snapshot(provider: str = "groq", *, ttl_seconds: int = 86400) -> CatalogSnapshot:
    """Adapter projecting `MODEL_PRICING_CATALOG` cleanly for offline/Groq compatibility tests."""
    specs = [
        CatalogModelSpec(
            model_id=mp.model_id, canonical_slug=mp.model_id, provider=provider, context_length=mp.context_window,
            prompt_price_per_token_usd=mp.input_price_per_million_usd / 1_000_000.0,
            completion_price_per_token_usd=mp.output_price_per_million_usd / 1_000_000.0,
            cache_read_price_per_token_usd=(mp.input_price_per_million_usd * 0.5) / 1_000_000.0,
            supported_parameters=["temperature", "max_tokens", "tools", "response_format", "structured_outputs"] + (["reasoning"] if mp.reasoning_tier == "heavy" else []),
            endpoint_status="up", uptime_pct_q=99, legacy_tier=mp.reasoning_tier,
        )
        for mp in MODEL_PRICING_CATALOG.values() if mp.provider == provider and mp.actively_hosted
    ]
    return CatalogSnapshot(provider=provider, fetched_at_epoch=0, ttl_seconds=ttl_seconds, catalog_hash=compute_catalog_hash(specs), stale_fallback=True, models=specs)


class OpenRouterCatalogClient:
    """WAL-cached OpenRouter `/models` & targeted `/endpoints` client (zero hardcoded models)."""

    def __init__(self, db_path: Optional[Path] = None, *, settings: Optional[AWOSettings] = None, transport: Optional[httpx.BaseTransport] = None) -> None:
        self.settings = settings or AWOSettings.from_env()
        self.db_path = Path(db_path) if db_path is not None else self.settings.resolved_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._transport = transport
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS awo_model_catalog_cache (provider TEXT PRIMARY KEY, fetched_at REAL NOT NULL, ttl_seconds INTEGER NOT NULL, catalog_hash TEXT NOT NULL, snapshot_json TEXT NOT NULL)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS awo_model_endpoint_cache (canonical_slug TEXT PRIMARY KEY, fetched_at REAL NOT NULL, ttl_seconds INTEGER NOT NULL, endpoint_json TEXT NOT NULL)")
            self._conn.commit()

    def _auth_headers(self) -> Dict[str, str]:
        raw = self.settings.openrouter_api_key.get_secret_value().strip() if self.settings.openrouter_api_key else ""
        if raw and not raw.startswith("your_") and not raw.startswith("sk-or-v1-test"):
            return {"Authorization": f"Bearer {raw}", "HTTP-Referer": self.settings.openrouter_site_url, "X-Title": self.settings.openrouter_app_name}
        return {}

    def get_snapshot(
        self, *, provider: str = "openrouter", ttl_seconds: int = 86400, allow_live_fetch: bool = True,
        allow_legacy_fallback: bool = True, override_snapshot: Optional[CatalogSnapshot] = None,
    ) -> CatalogSnapshot:
        if override_snapshot is not None:
            return override_snapshot
        if provider != "openrouter":
            return build_legacy_adapter_snapshot(provider=provider, ttl_seconds=ttl_seconds) if allow_legacy_fallback else CatalogSnapshot(provider=provider)

        now = time.time()
        stale_snap: Optional[CatalogSnapshot] = None
        with self._lock:
            row = self._conn.execute("SELECT fetched_at, ttl_seconds, snapshot_json FROM awo_model_catalog_cache WHERE provider = ?", (provider,)).fetchone()
        if row is not None:
            try:
                cached = CatalogSnapshot.model_validate_json(str(row[2]))
                if (now - float(row[0])) <= min(ttl_seconds, int(row[1])) and cached.models:
                    return cached
                stale_snap = cached.model_copy(update={"stale_fallback": True})
            except Exception:
                pass

        if allow_live_fetch:
            try:
                with httpx.Client(base_url=self.settings.openrouter_base_url.rstrip("/"), timeout=15.0, transport=self._transport) as cli:
                    resp = cli.get("/models", headers=self._auth_headers())
                if resp.status_code == 200:
                    snap = parse_openrouter_models_payload(resp.json(), provider=provider, ttl_seconds=ttl_seconds, fetched_at_epoch=int(now))
                    if snap.models:
                        with self._lock:
                            self._conn.execute("INSERT OR REPLACE INTO awo_model_catalog_cache VALUES (?, ?, ?, ?, ?)", (provider, now, ttl_seconds, snap.catalog_hash, snap.model_dump_json()))
                            self._conn.commit()
                        return snap
            except Exception as exc:
                _ = scrub_secrets(str(exc))

        if stale_snap is not None and stale_snap.models:
            return stale_snap
        return build_legacy_adapter_snapshot(provider=provider, ttl_seconds=ttl_seconds) if allow_legacy_fallback else CatalogSnapshot(provider=provider, ttl_seconds=ttl_seconds, catalog_hash=compute_catalog_hash([]))

    def enrich_endpoints_for_slugs(self, snapshot: CatalogSnapshot, slugs: Sequence[str], *, allow_live_fetch: bool = True, max_slugs: int = 15) -> CatalogSnapshot:
        """Fetch targeted `/endpoints` telemetry for <= 15 pre-shortlist slugs cleanly."""
        if snapshot.provider != "openrouter" or not snapshot.models or not slugs:
            return snapshot
        by_slug = {m.canonical_slug: m for m in snapshot.models}
        by_id = {m.model_id: m for m in snapshot.models}
        now = time.time()
        client = httpx.Client(base_url=self.settings.openrouter_base_url.rstrip("/"), timeout=10.0, transport=self._transport) if allow_live_fetch else None
        try:
            for slug in list(dict.fromkeys(slugs))[:max_slugs]:
                spec = by_slug.get(slug) or by_id.get(slug)
                if spec is None or "/" not in spec.model_id:
                    continue
                payload: Optional[Dict[str, Any]] = None
                with self._lock:
                    row = self._conn.execute("SELECT fetched_at, endpoint_json FROM awo_model_endpoint_cache WHERE canonical_slug = ?", (spec.canonical_slug,)).fetchone()
                if row is not None and (now - float(row[0])) <= snapshot.ttl_seconds:
                    try:
                        payload = json.loads(str(row[1]))
                    except Exception:
                        payload = None
                if payload is None and client is not None:
                    author, slug_tail = spec.model_id.split("/", 1)
                    try:
                        ep_resp = client.get(f"/models/{quote(author, safe='')}/{quote(slug_tail, safe='')}/endpoints", headers=self._auth_headers())
                        if ep_resp.status_code == 200:
                            payload = ep_resp.json()
                            with self._lock:
                                self._conn.execute("INSERT OR REPLACE INTO awo_model_endpoint_cache VALUES (?, ?, ?, ?)", (spec.canonical_slug, now, snapshot.ttl_seconds, json.dumps(payload)))
                                self._conn.commit()
                    except Exception:
                        payload = None
                if isinstance(payload, dict):
                    by_slug[spec.canonical_slug] = merge_endpoints_telemetry(spec, payload)
        finally:
            if client is not None:
                client.close()
        updated = [by_slug.get(m.canonical_slug, m) for m in snapshot.models]
        return snapshot.model_copy(update={"models": updated, "catalog_hash": compute_catalog_hash(updated)})

    def close(self) -> None:
        with self._lock:
            self._conn.close()
