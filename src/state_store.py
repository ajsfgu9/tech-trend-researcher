"""SQLite WAL state store for real time-series snapshots, baselines, watermarks, feedback, and caches."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.security_utils import restrict_file_permissions

log = logging.getLogger(__name__)

VALID_FEEDBACK_LABELS = frozenset({"gold", "meh", "junk"})


class StateStore:
    """Persistent SQLite WAL store backing velocity deltas, real baselines, ground-truth feedback, and caches."""

    MIN_BASELINE_SAMPLES = 10
    TELEGRAM_DIGEST_STATE_KEY = "telegram_digest_state"

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()
        restrict_file_permissions(self.db_path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS signal_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    observed_at_utc TEXT NOT NULL,
                    score REAL NOT NULL DEFAULT 0.0,
                    comments REAL NOT NULL DEFAULT 0.0,
                    shares REAL NOT NULL DEFAULT 0.0,
                    engagement_total REAL NOT NULL DEFAULT 0.0,
                    engagement_rate_per_hour REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_snapshots_signal_time
                    ON signal_snapshots (signal_id, observed_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_snapshots_platform_time
                    ON signal_snapshots (platform, observed_at_utc DESC);

                CREATE TABLE IF NOT EXISTS pipeline_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    vector_json TEXT NOT NULL DEFAULT '',
                    vector_blob BLOB,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_embedding_cache_time
                    ON embedding_cache (created_at_utc DESC);

                CREATE TABLE IF NOT EXISTS similarity_calibration (
                    model_id TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    bg_median REAL NOT NULL,
                    bg_sigma REAL NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (model_id, dimensions)
                );

                CREATE TABLE IF NOT EXISTS track2a_verdict_cache (
                    pair_key TEXT PRIMARY KEY,
                    article_key TEXT NOT NULL,
                    trend_url TEXT NOT NULL,
                    is_true_match INTEGER NOT NULL,
                    match_type TEXT NOT NULL DEFAULT 'direct',
                    rationale TEXT NOT NULL DEFAULT '',
                    evaluated_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_track2a_verdict_cache_time
                    ON track2a_verdict_cache (evaluated_at_utc DESC);

                CREATE TABLE IF NOT EXISTS previral_history (
                    url TEXT PRIMARY KEY,
                    composite_id TEXT NOT NULL,
                    last_surfaced_at_utc TEXT NOT NULL,
                    surface_count INTEGER NOT NULL DEFAULT 1,
                    title TEXT NOT NULL DEFAULT '',
                    match_text TEXT NOT NULL DEFAULT '',
                    dedup_key TEXT NOT NULL DEFAULT '',
                    convergence_count INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_previral_history_time
                    ON previral_history (last_surfaced_at_utc DESC);

                CREATE TABLE IF NOT EXISTS previral_evaluations (
                    dedup_key TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    evaluated_at_utc TEXT NOT NULL,
                    outcome TEXT NOT NULL DEFAULT 'rejected',
                    quant_score REAL NOT NULL DEFAULT 0.0,
                    convergence_count INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_previral_evaluations_time
                    ON previral_evaluations (evaluated_at_utc DESC);

                CREATE TABLE IF NOT EXISTS catalyst_alert_history (
                    dedup_key TEXT PRIMARY KEY,
                    catalyst_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    last_surfaced_at_utc TEXT NOT NULL,
                    surface_count INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_catalyst_alert_history_time
                    ON catalyst_alert_history (last_surfaced_at_utc DESC);

                CREATE TABLE IF NOT EXISTS convergence_alert_history (
                    cluster_key TEXT PRIMARY KEY,
                    label TEXT NOT NULL DEFAULT '',
                    independent_publishers INTEGER NOT NULL DEFAULT 2,
                    already_in_output1 INTEGER NOT NULL DEFAULT 0,
                    last_surfaced_at_utc TEXT NOT NULL,
                    surface_count INTEGER NOT NULL DEFAULT 1,
                    member_keys TEXT NOT NULL DEFAULT '',
                    publishers TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_convergence_alert_history_time
                    ON convergence_alert_history (last_surfaced_at_utc DESC);

                CREATE TABLE IF NOT EXISTS alert_feedback (
                    dedup_key TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    track TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    recorded_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alert_feedback_time
                    ON alert_feedback (recorded_at_utc DESC);
                """
            )

            # Safe idempotent migrations for pre-existing tables
            emb_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(embedding_cache)").fetchall()
            }
            if "vector_blob" not in emb_cols:
                conn.execute("ALTER TABLE embedding_cache ADD COLUMN vector_blob BLOB")

            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(previral_history)").fetchall()
            }
            migrations = (
                ("title", "TEXT NOT NULL DEFAULT ''"),
                ("match_text", "TEXT NOT NULL DEFAULT ''"),
                ("dedup_key", "TEXT NOT NULL DEFAULT ''"),
                ("convergence_count", "INTEGER NOT NULL DEFAULT 1"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE previral_history ADD COLUMN {col_name} {col_def}"
                    )

            conv_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(convergence_alert_history)").fetchall()
            }
            if "member_keys" not in conv_cols:
                conn.execute(
                    "ALTER TABLE convergence_alert_history ADD COLUMN member_keys TEXT NOT NULL DEFAULT ''"
                )
            if "publishers" not in conv_cols:
                conn.execute(
                    "ALTER TABLE convergence_alert_history ADD COLUMN publishers TEXT NOT NULL DEFAULT ''"
                )

    def get_state(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_value FROM pipeline_state WHERE state_key = ?",
                (key,),
            ).fetchone()
            return str(row["state_value"]) if row else None

    def set_state(self, key: str, value: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_state (state_key, state_value, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    state_value = excluded.state_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, value, now_iso),
            )

    def get_telegram_digest_state(
        self,
        *,
        item_ttl_hours: float = 72.0,
        failure_ttl_hours: float = 6.0,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Return dual-cadence Telegram notification state (last full ranked digest timestamp
        plus recently reported Output 1, Track 2A, and failure keys for clean 10-minute deltas)."""
        now = now_utc or datetime.now(timezone.utc)
        item_cutoff = (now - timedelta(hours=max(1.0, float(item_ttl_hours)))).isoformat()
        fail_cutoff = (now - timedelta(hours=max(0.5, float(failure_ttl_hours)))).isoformat()
        try:
            raw = json.loads(self.get_state(self.TELEGRAM_DIGEST_STATE_KEY) or "{}")
            if not isinstance(raw, dict):
                raw = {}
        except json.JSONDecodeError:
            raw = {}

        def _prune_map(mapping: Any, cutoff_iso: str) -> dict[str, str]:
            if not isinstance(mapping, dict):
                return {}
            return {
                str(k): str(v)
                for k, v in mapping.items()
                if str(k).strip() and str(v) >= cutoff_iso
            }

        return {
            "last_full_digest_at_utc": str(raw.get("last_full_digest_at_utc") or ""),
            "reported_output1": _prune_map(raw.get("reported_output1"), item_cutoff),
            "reported_track2a": _prune_map(raw.get("reported_track2a"), item_cutoff),
            "reported_failures": _prune_map(raw.get("reported_failures"), fail_cutoff),
        }

    def record_telegram_digest_state(
        self,
        *,
        output1_keys: list[str] | None = None,
        track2a_keys: list[str] | None = None,
        failure_keys: list[str] | None = None,
        mark_full_digest: bool = False,
        now_utc: datetime | None = None,
    ) -> None:
        """Persist delivered Telegram full-digest / delta-update state."""
        now = now_utc or datetime.now(timezone.utc)
        now_iso = now.isoformat()
        state = self.get_telegram_digest_state(now_utc=now)
        if mark_full_digest:
            state["last_full_digest_at_utc"] = now_iso
        for k in output1_keys or []:
            if str(k).strip():
                state["reported_output1"][str(k).strip()] = now_iso
        for k in track2a_keys or []:
            if str(k).strip():
                state["reported_track2a"][str(k).strip()] = now_iso
        for k in failure_keys or []:
            if str(k).strip():
                state["reported_failures"][str(k).strip()] = now_iso
        self.set_state(self.TELEGRAM_DIGEST_STATE_KEY, json.dumps(state))

    def get_previous_snapshot(
        self,
        signal_id: str,
        before_utc: str | None = None,
    ) -> dict[str, float | str] | None:
        with self._connect() as conn:
            if before_utc:
                row = conn.execute(
                    """
                    SELECT observed_at_utc, score, comments, shares, engagement_total, engagement_rate_per_hour
                    FROM signal_snapshots
                    WHERE signal_id = ? AND observed_at_utc <= ?
                    ORDER BY observed_at_utc DESC
                    LIMIT 1
                    """,
                    (signal_id, before_utc),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT observed_at_utc, score, comments, shares, engagement_total, engagement_rate_per_hour
                    FROM signal_snapshots
                    WHERE signal_id = ?
                    ORDER BY observed_at_utc DESC
                    LIMIT 1
                    """,
                    (signal_id,),
                ).fetchone()
            if not row:
                return None
            return {
                "observed_at_utc": str(row["observed_at_utc"]),
                "score": float(row["score"]),
                "comments": float(row["comments"]),
                "shares": float(row["shares"]),
                "engagement_total": float(row["engagement_total"]),
                "engagement_rate_per_hour": float(row["engagement_rate_per_hour"]),
            }

    def record_snapshot(
        self,
        signal_id: str,
        platform: str,
        observed_at_utc: str,
        score: float,
        comments: float,
        shares: float,
        engagement_total: float,
        engagement_rate_per_hour: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signal_snapshots (
                    signal_id, platform, observed_at_utc,
                    score, comments, shares, engagement_total, engagement_rate_per_hour
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id,
                    platform,
                    observed_at_utc,
                    float(score),
                    float(comments),
                    float(shares),
                    float(engagement_total),
                    float(engagement_rate_per_hour),
                ),
            )

    def get_platform_rate_baseline(
        self,
        platform: str,
        lookback_days: int = 14,
        now_utc: datetime | None = None,
    ) -> tuple[float, float, int] | None:
        """Return (mean, std, sample_count) across the full `lookback_days` window in O(1) RAM.

        Uses two-pass indexed SQLite aggregation with no row cap so high-volume platforms
        span the full 14-day window rather than truncating after 1,000 rows (~8 hours).
        Returns None when fewer than MIN_BASELINE_SAMPLES real observations exist.
        """
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=lookback_days)).isoformat()
        with self._connect() as conn:
            summary = conn.execute(
                """
                SELECT COUNT(*) AS n, AVG(engagement_rate_per_hour) AS mean
                FROM signal_snapshots
                WHERE platform = ? AND observed_at_utc >= ?
                """,
                (platform, cutoff),
            ).fetchone()
            n = int(summary["n"] or 0) if summary else 0
            if n < self.MIN_BASELINE_SAMPLES or summary is None or summary["mean"] is None:
                return None

            mean = float(summary["mean"])
            sse_row = conn.execute(
                """
                SELECT SUM((engagement_rate_per_hour - ?) * (engagement_rate_per_hour - ?)) AS sse
                FROM signal_snapshots
                WHERE platform = ? AND observed_at_utc >= ?
                """,
                (mean, mean, platform, cutoff),
            ).fetchone()

        sse = float(sse_row["sse"] or 0.0) if sse_row else 0.0
        variance = max(0.0, sse / max(1, n - 1))
        std = math.sqrt(variance)
        return mean, max(std, 1e-6), n

    def get_signal_snapshot_stats_by_ids(
        self,
        signal_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Return aggregated observation stats per `signal_id` from `signal_snapshots` for backtesting."""
        uniq = list(dict.fromkeys(str(sid).strip() for sid in signal_ids if str(sid).strip()))
        if not uniq:
            return {}
        found: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            for i in range(0, len(uniq), 200):
                chunk = uniq[i : i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT
                        signal_id,
                        platform,
                        MIN(observed_at_utc) AS first_seen_utc,
                        MAX(observed_at_utc) AS last_seen_utc,
                        MAX(score) AS max_score,
                        MAX(engagement_total) AS max_engagement_total,
                        MIN(engagement_total) AS min_engagement_total,
                        MAX(engagement_rate_per_hour) AS max_rate_per_hour,
                        COUNT(*) AS obs_count
                    FROM signal_snapshots
                    WHERE signal_id IN ({placeholders})
                    GROUP BY signal_id, platform
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    sid = str(r["signal_id"])
                    entry = {
                        "signal_id": sid,
                        "platform": str(r["platform"]),
                        "first_seen_utc": str(r["first_seen_utc"]),
                        "last_seen_utc": str(r["last_seen_utc"]),
                        "max_score": float(r["max_score"] or 0.0),
                        "max_engagement_total": float(r["max_engagement_total"] or 0.0),
                        "min_engagement_total": float(r["min_engagement_total"] or 0.0),
                        "max_rate_per_hour": float(r["max_rate_per_hour"] or 0.0),
                        "obs_count": int(r["obs_count"] or 0),
                    }
                    prev = found.get(sid)
                    if prev is None or entry["max_engagement_total"] > prev["max_engagement_total"]:
                        found[sid] = entry
        return found

    def get_track2a_verdict_cache(
        self,
        ttl_hours: float = 6.0,
        now_utc: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return unexpired Track 2A LLM verdicts keyed by `(article_key||trend_url)` pair_key.

        Entries older than `ttl_hours` age out automatically so pairs are re-evaluated when
        live trend clusters accumulate new context.
        """
        if float(ttl_hours) <= 0.0:
            return {}
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=float(ttl_hours))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT pair_key, article_key, trend_url, is_true_match, match_type, rationale, evaluated_at_utc
                FROM track2a_verdict_cache
                WHERE evaluated_at_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        return {
            str(r["pair_key"]): {
                "article_key": str(r["article_key"]),
                "trend_url": str(r["trend_url"]),
                "is_true_match": bool(r["is_true_match"]),
                "match_type": str(r["match_type"] or "direct"),
                "rationale": str(r["rationale"] or ""),
                "evaluated_at_utc": str(r["evaluated_at_utc"]),
            }
            for r in rows
        }

    def record_track2a_verdicts(
        self,
        records: list[dict[str, Any]],
        evaluated_at_utc: str | None = None,
    ) -> None:
        """Persist verified Track 2A LLM verdicts (`True`/`False` only; never failed calls)."""
        if not records:
            return
        now_iso = evaluated_at_utc or datetime.now(timezone.utc).isoformat()
        rows = []
        for r in records:
            pkey = str(r.get("pair_key") or "").strip()
            verdict = r.get("is_true_match")
            if not pkey or verdict is None:
                continue
            rows.append(
                (
                    pkey,
                    str(r.get("article_key") or "").strip(),
                    str(r.get("trend_url") or "").strip(),
                    1 if bool(verdict) else 0,
                    str(r.get("match_type") or ("direct" if verdict else "none")).strip(),
                    str(r.get("rationale") or "").strip()[:300],
                    now_iso,
                )
            )
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO track2a_verdict_cache (
                    pair_key, article_key, trend_url, is_true_match, match_type, rationale, evaluated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pair_key) DO UPDATE SET
                    article_key = excluded.article_key,
                    trend_url = excluded.trend_url,
                    is_true_match = excluded.is_true_match,
                    match_type = excluded.match_type,
                    rationale = excluded.rationale,
                    evaluated_at_utc = excluded.evaluated_at_utc
                """,
                rows,
            )

    def record_alert_feedback(
        self,
        url: str,
        label: str,
        *,
        dedup_key: str = "",
        track: str = "",
        title: str = "",
        notes: str = "",
        recorded_at_utc: str | None = None,
    ) -> dict[str, Any]:
        """Persist a permanent human ground-truth label (`gold` | `meh` | `junk`) for backtesting."""
        clean_url = str(url or "").strip()
        clean_label = str(label or "").strip().lower()
        if not clean_url:
            raise ValueError("url is required for alert feedback.")
        if clean_label not in VALID_FEEDBACK_LABELS:
            raise ValueError(
                f"Invalid feedback label {label!r}; expected one of {sorted(VALID_FEEDBACK_LABELS)}."
            )
        clean_key = str(dedup_key or "").strip() or clean_url
        now_iso = recorded_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alert_feedback (
                    dedup_key, url, track, label, title, notes, recorded_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dedup_key) DO UPDATE SET
                    url = excluded.url,
                    track = CASE WHEN excluded.track != '' THEN excluded.track ELSE alert_feedback.track END,
                    label = excluded.label,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE alert_feedback.title END,
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE alert_feedback.notes END,
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                (
                    clean_key,
                    clean_url,
                    str(track or "").strip(),
                    clean_label,
                    str(title or "").strip()[:240],
                    str(notes or "").strip()[:500],
                    now_iso,
                ),
            )
        return {
            "dedup_key": clean_key,
            "url": clean_url,
            "track": str(track or "").strip(),
            "label": clean_label,
            "title": str(title or "").strip()[:240],
            "notes": str(notes or "").strip()[:500],
            "recorded_at_utc": now_iso,
        }

    def get_alert_feedback(
        self,
        label: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return persisted human ground-truth feedback keyed by `dedup_key`."""
        clean_label = str(label or "").strip().lower()
        with self._connect() as conn:
            if clean_label:
                rows = conn.execute(
                    """
                    SELECT dedup_key, url, track, label, title, notes, recorded_at_utc
                    FROM alert_feedback
                    WHERE label = ?
                    ORDER BY recorded_at_utc DESC
                    """,
                    (clean_label,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT dedup_key, url, track, label, title, notes, recorded_at_utc
                    FROM alert_feedback
                    ORDER BY recorded_at_utc DESC
                    """
                ).fetchall()
        return {
            str(r["dedup_key"]): {
                "dedup_key": str(r["dedup_key"]),
                "url": str(r["url"]),
                "track": str(r["track"] or ""),
                "label": str(r["label"]),
                "title": str(r["title"] or ""),
                "notes": str(r["notes"] or ""),
                "recorded_at_utc": str(r["recorded_at_utc"]),
            }
            for r in rows
        }

    def get_previral_history(
        self,
        lookback_hours: int = 168,
        now_utc: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return recently surfaced Track 2B picks keyed by URL."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT url, composite_id, last_surfaced_at_utc, surface_count,
                       title, match_text, dedup_key, convergence_count
                FROM previral_history
                WHERE last_surfaced_at_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        return {
            str(r["url"]): {
                "composite_id": str(r["composite_id"]),
                "last_surfaced_at_utc": str(r["last_surfaced_at_utc"]),
                "surface_count": int(r["surface_count"] or 1),
                "title": str(r["title"] or ""),
                "match_text": str(r["match_text"] or ""),
                "dedup_key": str(r["dedup_key"] or ""),
                "convergence_count": int(r["convergence_count"] or 1),
            }
            for r in rows
        }

    def count_recent_previral_picks(
        self,
        hours: int = 24,
        now_utc: datetime | None = None,
    ) -> int:
        """Count distinct Track 2B artifacts surfaced within the trailing `hours` window."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(hours)))).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(DISTINCT COALESCE(NULLIF(dedup_key, ''), url)) AS n
                FROM previral_history
                WHERE last_surfaced_at_utc >= ?
                """,
                (cutoff,),
            ).fetchone()
            return int(row["n"] or 0) if row else 0

    def record_previral_picks(
        self,
        picks: list[dict[str, Any]],
        surfaced_at_utc: str | None = None,
    ) -> None:
        """Persist surfaced Track 2B picks so recurring daemon runs never repeat alerts."""
        if not picks:
            return
        now_iso = surfaced_at_utc or datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(p.get("url") or "").strip(),
                str(p.get("composite_id") or "").strip(),
                now_iso,
                str(p.get("title") or "").strip(),
                str(p.get("match_text") or p.get("title") or "").strip(),
                str(p.get("dedup_key") or "").strip(),
                int(p.get("convergence_count") or 1),
            )
            for p in picks
            if p.get("url")
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO previral_history (
                    url, composite_id, last_surfaced_at_utc, surface_count,
                    title, match_text, dedup_key, convergence_count
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    composite_id = excluded.composite_id,
                    last_surfaced_at_utc = excluded.last_surfaced_at_utc,
                    surface_count = previral_history.surface_count + 1,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE previral_history.title END,
                    match_text = CASE WHEN excluded.match_text != '' THEN excluded.match_text ELSE previral_history.match_text END,
                    dedup_key = CASE WHEN excluded.dedup_key != '' THEN excluded.dedup_key ELSE previral_history.dedup_key END,
                    convergence_count = MAX(previral_history.convergence_count, excluded.convergence_count)
                """,
                rows,
            )

    def forget_alerts_since(self, since_utc: str) -> None:
        """Drop cooldowns started at or after `since_utc`, because the digest that held them never arrived."""
        with self._connect() as conn:
            for table in ("previral_history", "catalyst_alert_history", "convergence_alert_history"):
                conn.execute(f"DELETE FROM {table} WHERE last_surfaced_at_utc >= ?", (since_utc,))

    def get_previral_evaluations(
        self,
        lookback_hours: int = 72,
        now_utc: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return recently LLM-evaluated Track 2B candidates keyed by dedup_key."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT dedup_key, url, evaluated_at_utc, outcome, quant_score, convergence_count
                FROM previral_evaluations
                WHERE evaluated_at_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        return {
            str(r["dedup_key"]): {
                "url": str(r["url"]),
                "evaluated_at_utc": str(r["evaluated_at_utc"]),
                "outcome": str(r["outcome"]),
                "quant_score": float(r["quant_score"] or 0.0),
                "convergence_count": int(r["convergence_count"] or 1),
            }
            for r in rows
        }

    def record_previral_evaluations(
        self,
        records: list[dict[str, Any]],
        evaluated_at_utc: str | None = None,
    ) -> None:
        """Persist LLM-evaluated/rejected Track 2B candidates so leftovers are not re-evaluated."""
        if not records:
            return
        now_iso = evaluated_at_utc or datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(r.get("dedup_key") or "").strip(),
                str(r.get("url") or "").strip(),
                now_iso,
                str(r.get("outcome") or "rejected").strip(),
                float(r.get("quant_score") or 0.0),
                int(r.get("convergence_count") or 1),
            )
            for r in records
            if str(r.get("dedup_key") or "").strip()
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO previral_evaluations (
                    dedup_key, url, evaluated_at_utc, outcome, quant_score, convergence_count
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dedup_key) DO UPDATE SET
                    url = excluded.url,
                    evaluated_at_utc = excluded.evaluated_at_utc,
                    outcome = excluded.outcome,
                    quant_score = excluded.quant_score,
                    convergence_count = MAX(previral_evaluations.convergence_count, excluded.convergence_count)
                """,
                rows,
            )

    def get_catalyst_alert_history(
        self,
        lookback_hours: int = 36,
        now_utc: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return recently surfaced Output 2A-Catalyst matches keyed by dedup_key."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT dedup_key, catalyst_id, url, last_surfaced_at_utc, surface_count
                FROM catalyst_alert_history
                WHERE last_surfaced_at_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        return {
            str(r["dedup_key"]): {
                "catalyst_id": str(r["catalyst_id"]),
                "url": str(r["url"]),
                "last_surfaced_at_utc": str(r["last_surfaced_at_utc"]),
                "surface_count": int(r["surface_count"] or 1),
            }
            for r in rows
        }

    def record_catalyst_alerts(
        self,
        records: list[dict[str, Any]],
        surfaced_at_utc: str | None = None,
    ) -> None:
        """Persist surfaced Output 2A-Catalyst matches so recurring cycles do not repeat alerts."""
        if not records:
            return
        now_iso = surfaced_at_utc or datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(r.get("dedup_key") or "").strip(),
                str(r.get("catalyst_id") or "").strip(),
                str(r.get("url") or "").strip(),
                now_iso,
            )
            for r in records
            if str(r.get("dedup_key") or "").strip()
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO catalyst_alert_history (
                    dedup_key, catalyst_id, url, last_surfaced_at_utc, surface_count
                )
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(dedup_key) DO UPDATE SET
                    catalyst_id = excluded.catalyst_id,
                    url = excluded.url,
                    last_surfaced_at_utc = excluded.last_surfaced_at_utc,
                    surface_count = catalyst_alert_history.surface_count + 1
                """,
                rows,
            )

    def get_convergence_alert_history(
        self,
        lookback_hours: int = 48,
        now_utc: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return recently surfaced Output 2C Specialist Convergence clusters keyed by cluster_key."""
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT cluster_key, label, independent_publishers, already_in_output1,
                       last_surfaced_at_utc, surface_count, member_keys, publishers
                FROM convergence_alert_history
                WHERE last_surfaced_at_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            parsed_mkeys, parsed_pubs = (self._load_str_list(r[c]) for c in ("member_keys", "publishers"))
            out[str(r["cluster_key"])] = {
                "label": str(r["label"] or ""),
                "independent_publishers": int(r["independent_publishers"] or 2),
                "already_in_output1": bool(r["already_in_output1"]),
                "last_surfaced_at_utc": str(r["last_surfaced_at_utc"]),
                "surface_count": int(r["surface_count"] or 1),
                "member_keys": parsed_mkeys,
                "publishers": parsed_pubs,
            }
        return out

    @staticmethod
    def _load_str_list(raw: Any) -> list[str]:
        try:
            loaded = json.loads(str(raw or "[]"))
        except json.JSONDecodeError:
            return []
        return [str(v) for v in loaded if str(v).strip()] if isinstance(loaded, list) else []

    def extend_convergence_members(self, cluster_key: str, member_keys: list[str]) -> None:
        """Remember follow-ups of an already-alerted cluster without restarting its cooldown."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE convergence_alert_history SET member_keys = ? WHERE cluster_key = ?",
                (json.dumps(list(dict.fromkeys(member_keys))), cluster_key),
            )

    def record_convergence_alerts(
        self,
        records: list[dict[str, Any]],
        surfaced_at_utc: str | None = None,
    ) -> None:
        """Persist surfaced Output 2C convergence clusters to prevent recurring daemon spam."""
        if not records:
            return
        now_iso = surfaced_at_utc or datetime.now(timezone.utc).isoformat()
        rows = []
        for r in records:
            ckey = str(r.get("cluster_key") or "").strip()
            if not ckey:
                continue
            mkeys = [str(k).strip() for k in (r.get("member_keys") or []) if str(k).strip()]
            if ckey not in mkeys:
                mkeys.insert(0, ckey)
            rows.append(
                (
                    ckey,
                    str(r.get("label") or "").strip(),
                    int(r.get("independent_publishers") or 2),
                    1 if r.get("already_in_output1") else 0,
                    now_iso,
                    json.dumps(list(dict.fromkeys(mkeys))),
                    json.dumps(sorted({str(p) for p in (r.get("publishers") or [])})),
                )
            )
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO convergence_alert_history (
                    cluster_key, label, independent_publishers, already_in_output1,
                    last_surfaced_at_utc, surface_count, member_keys, publishers
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(cluster_key) DO UPDATE SET
                    label = excluded.label,
                    independent_publishers = MAX(convergence_alert_history.independent_publishers, excluded.independent_publishers),
                    already_in_output1 = MAX(convergence_alert_history.already_in_output1, excluded.already_in_output1),
                    last_surfaced_at_utc = excluded.last_surfaced_at_utc,
                    surface_count = convergence_alert_history.surface_count + 1,
                    member_keys = CASE WHEN excluded.member_keys != '' THEN excluded.member_keys ELSE convergence_alert_history.member_keys END,
                    publishers = excluded.publishers
                """,
                rows,
            )

    def list_similarity_calibrations(self) -> list[dict[str, Any]]:
        """Return all persisted `(model_id, dimensions)` dense background calibration rows."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT model_id, dimensions, bg_median, bg_sigma, sample_count, updated_at_utc
                FROM similarity_calibration
                ORDER BY updated_at_utc DESC
                """
            ).fetchall()
        return [
            {
                "model_id": str(r["model_id"]),
                "dimensions": int(r["dimensions"]),
                "bg_median": float(r["bg_median"]),
                "bg_sigma": float(r["bg_sigma"]),
                "sample_count": int(r["sample_count"] or 0),
                "updated_at_utc": str(r["updated_at_utc"]),
            }
            for r in rows
        ]

    def get_similarity_calibration(
        self,
        model_id: str,
        dimensions: int,
    ) -> dict[str, Any] | None:
        """Return persisted Track 2A dense cosine background calibration for `(model_id, dimensions)`."""
        clean_model = str(model_id or "").strip()
        dims = int(dimensions)
        if not clean_model or dims <= 0:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT model_id, dimensions, bg_median, bg_sigma, sample_count, updated_at_utc
                FROM similarity_calibration
                WHERE model_id = ? AND dimensions = ?
                """,
                (clean_model, dims),
            ).fetchone()
        if not row:
            return None
        return {
            "model_id": str(row["model_id"]),
            "dimensions": int(row["dimensions"]),
            "bg_median": float(row["bg_median"]),
            "bg_sigma": float(row["bg_sigma"]),
            "sample_count": int(row["sample_count"] or 0),
            "updated_at_utc": str(row["updated_at_utc"]),
        }

    def update_similarity_calibration(
        self,
        model_id: str,
        dimensions: int,
        observed_median: float,
        observed_sigma: float,
        sample_count: int,
        ema_alpha: float = 0.25,
        updated_at_utc: str | None = None,
    ) -> dict[str, Any]:
        """Atomically insert or EMA-update background cosine statistics keyed by `(model_id, dimensions)`."""
        clean_model = str(model_id or "").strip()
        dims = int(dimensions)
        obs_med = float(observed_median)
        obs_sig = float(observed_sigma)
        n_obs = int(sample_count)
        alpha = max(0.01, min(1.0, float(ema_alpha)))
        now_iso = updated_at_utc or datetime.now(timezone.utc).isoformat()

        if (
            not clean_model
            or dims <= 0
            or n_obs <= 0
            or not (math.isfinite(obs_med) and math.isfinite(obs_sig))
            or not (-1.0 <= obs_med <= 1.0)
            or obs_sig <= 0.0
        ):
            raise ValueError("Invalid calibration parameters for similarity_calibration.")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO similarity_calibration (
                    model_id, dimensions, bg_median, bg_sigma, sample_count, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id, dimensions) DO UPDATE SET
                    bg_median = (1.0 - ?) * similarity_calibration.bg_median + ? * excluded.bg_median,
                    bg_sigma = (1.0 - ?) * similarity_calibration.bg_sigma + ? * excluded.bg_sigma,
                    sample_count = similarity_calibration.sample_count + excluded.sample_count,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    clean_model,
                    dims,
                    obs_med,
                    obs_sig,
                    n_obs,
                    now_iso,
                    alpha,
                    alpha,
                    alpha,
                    alpha,
                ),
            )
            row = conn.execute(
                """
                SELECT model_id, dimensions, bg_median, bg_sigma, sample_count, updated_at_utc
                FROM similarity_calibration
                WHERE model_id = ? AND dimensions = ?
                """,
                (clean_model, dims),
            ).fetchone()

        assert row is not None
        return {
            "model_id": str(row["model_id"]),
            "dimensions": int(row["dimensions"]),
            "bg_median": float(row["bg_median"]),
            "bg_sigma": float(row["bg_sigma"]),
            "sample_count": int(row["sample_count"] or 0),
            "updated_at_utc": str(row["updated_at_utc"]),
        }

    def prune_old_snapshots(self, retain_days: int = 30) -> int:
        """Prune rolling telemetry/cache tables older than `retain_days`.

        Preserves `alert_feedback` and `similarity_calibration` permanently.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retain_days)).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM signal_snapshots WHERE observed_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM track2a_verdict_cache WHERE evaluated_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM previral_history WHERE last_surfaced_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM previral_evaluations WHERE evaluated_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM catalyst_alert_history WHERE last_surfaced_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM convergence_alert_history WHERE last_surfaced_at_utc < ?",
                (cutoff,),
            )
            conn.execute(
                "DELETE FROM embedding_cache WHERE created_at_utc < ?",
                (cutoff,),
            )
            return cur.rowcount

    def needs_embedding_compaction(self, freelist_mb_threshold: float = 100.0) -> bool:
        """Return True when legacy JSON `embedding_cache` rows remain or SQLite freelist exceeds threshold."""
        with self._connect() as conn:
            legacy = conn.execute(
                """
                SELECT 1
                FROM embedding_cache
                WHERE (vector_blob IS NULL OR length(vector_blob) = 0)
                  AND vector_json != ''
                LIMIT 1
                """
            ).fetchone()
            if legacy is not None:
                return True
            free_pages = int((conn.execute("PRAGMA freelist_count").fetchone() or [0])[0] or 0)
            page_size = int((conn.execute("PRAGMA page_size").fetchone() or [4096])[0] or 4096)
            return (free_pages * page_size) >= int(max(1.0, float(freelist_mb_threshold)) * 1024 * 1024)

    def compact_embedding_cache(
        self,
        retain_days: int = 30,
        batch_size: int = 500,
        vacuum: bool = True,
    ) -> dict[str, int]:
        """Convert legacy JSON `embedding_cache` rows into compact float32 BLOBs (~5x smaller),
        prune rows older than `retain_days`, and optionally run `VACUUM` to reclaim disk space.

        Each batch is committed on its own, so the write-ahead log stays small and an interrupted run goes on
        where it stopped. A failed `VACUUM` (no temp space, database in use) is logged, never raised: the data
        is intact and SQLite reuses the freed pages.
        """
        pruned = 0
        converted = 0
        vacuumed = 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(retain_days)))).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "DELETE FROM embedding_cache WHERE created_at_utc < ?",
                (cutoff,),
            )
            pruned = max(0, int(cur.rowcount or 0))
            conn.commit()
            while True:
                rows = conn.execute(
                    """
                    SELECT cache_key, vector_json
                    FROM embedding_cache
                    WHERE (vector_blob IS NULL OR length(vector_blob) = 0)
                      AND vector_json != ''
                    LIMIT ?
                    """,
                    (max(50, int(batch_size)),),
                ).fetchall()
                if not rows:
                    break
                updates: list[tuple[bytes, str]] = []
                bad_keys: list[tuple[str]] = []
                for r in rows:
                    key = str(r["cache_key"])
                    try:
                        vec = json.loads(str(r["vector_json"]))
                        blob = np.asarray(vec, dtype="<f4").tobytes()
                        updates.append((blob, key))
                    except Exception:
                        bad_keys.append((key,))
                if updates:
                    conn.executemany(
                        "UPDATE embedding_cache SET vector_blob = ?, vector_json = '' WHERE cache_key = ?",
                        updates,
                    )
                    converted += len(updates)
                if bad_keys:
                    conn.executemany("DELETE FROM embedding_cache WHERE cache_key = ?", bad_keys)
                conn.commit()
        if vacuum:
            with closing(sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)) as conn:
                try:
                    conn.execute("VACUUM")
                    vacuumed = 1
                except sqlite3.Error as exc:
                    log.warning("VACUUM of %s failed (%s); the file keeps its size, nothing is lost.", self.db_path, exc)
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {"pruned": pruned, "converted": converted, "vacuumed": vacuumed}

    @staticmethod
    def make_embedding_cache_key(model_name: str, dimensions: int, text: str) -> str:
        digest = hashlib.sha256(f"{model_name}:{dimensions}:{text}".encode("utf-8")).hexdigest()
        return digest

    def get_cached_embeddings(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        found: dict[str, list[float]] = {}
        with self._connect() as conn:
            for i in range(0, len(keys), 200):
                chunk = keys[i : i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT cache_key, vector_blob, vector_json FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    try:
                        blob = row["vector_blob"]
                        if blob:
                            found[str(row["cache_key"])] = np.frombuffer(blob, dtype="<f4").tolist()
                            continue
                        raw_json = str(row["vector_json"] or "")
                        if raw_json:
                            found[str(row["cache_key"])] = json.loads(raw_json)
                    except Exception:
                        continue
        return found

    def save_cached_embeddings(
        self,
        model_name: str,
        vectors_by_key: dict[str, list[float]],
    ) -> None:
        if not vectors_by_key:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (
                    cache_key, model_name, vector_json, vector_blob, created_at_utc
                )
                VALUES (?, ?, '', ?, ?)
                """,
                [
                    (k, model_name, np.asarray(vec, dtype="<f4").tobytes(), now_iso)
                    for k, vec in vectors_by_key.items()
                ],
            )
