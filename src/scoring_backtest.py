"""Offline scoring diagnostics, `signal_snapshots` breakout backtest, and ground-truth feedback CLI.

Runs completely offline (zero LLM or embedding API calls) inside the existing Docker image:

    # 1. Run full diagnostics + Track 2B backtest against 30-day `signal_snapshots` + `alert_feedback`
    python -m src.scoring_backtest

    # 2. Log personal ground-truth feedback on any surfaced alert (`gold` | `meh` | `junk`)
    python -m src.scoring_backtest --rate "https://arxiv.org/abs/2612.12345" gold --track 2b --notes "Great packaging find"

    # 3. Export or import CSV feedback for quick batch tagging
    python -m src.scoring_backtest --export-feedback /app/data/alert_feedback.csv
    python -m src.scoring_backtest --import-feedback /app/data/alert_feedback.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from dotenv import load_dotenv

from src.db_bridge import load_all_bot_databases, parse_source_db_specs
from src.external_collectors import canonicalize_url
from src.matcher import DEFAULT_MIN_DENSE_MATCH_FIT, _calibration_from_stats, _infer_db_origin_platform
from src.models import BotDBItem, SourceDBConfig
from src.previral_x import (
    DEFAULT_DENSE_CONVERGENCE_THRESHOLD,
    SPARSE_CONVERGENCE_THRESHOLD,
    _FreshCandidate,
    _compute_semantic_margin_scale,
    _compute_semantic_quality_scores,
    _compute_similarity_blocks,
    _median,
    _resolve_track2b_dense_thresholds,
    _score_all_candidates,
    _url_dedup_key,
)
from src.similarity import EmbeddingEngine
from src.state_store import StateStore
from src.time_utils import parse_timestamp_utc
from src.trend_detector import _extract_arxiv_id

# External platforms whose `signal_id` in `signal_snapshots` is `sha1(f"{platform}:{canonical_url}")[:16]`
EXTERNAL_SNAPSHOT_PLATFORMS: tuple[str, ...] = (
    "hacker_news",
    "github",
    "github_releases",
    "hf_daily_papers",
    "hf_trending_models",
    "hf_trending_spaces",
    "lobsters",
    "bluesky",
    "mastodon",
    "techmeme",
    "reddit",
    "x_twitter",
)


# Stars, likes and downloads are lifetime totals, not engagement with one story
LIFETIME_COUNTER_PLATFORMS = frozenset({"github", "github_releases", "hf_trending_models", "hf_trending_spaces"})

CONVERGENCE_WINDOW_SECONDS = 72 * 3600.0
MAX_ROWS_PER_BOT = 20_000


class _StoredEmbeddings:
    """Embedding engine for offline use: reads the vectors live runs already saved and never calls the API.

    A text without a saved vector gets a zero vector, which is similar to nothing.
    """

    enabled = True

    def __init__(self, engine: EmbeddingEngine) -> None:
        self._engine = engine

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray | None, str]:
        rows = self._engine.stored_vectors(texts)
        dims = max((r.size for r in rows if r is not None), default=0)
        if dims == 0:
            return None, "tfidf_bm25"
        matrix = np.zeros((len(rows), dims), dtype=np.float32)
        for i, row in enumerate(rows):
            if row is not None and row.size == dims:
                matrix[i] = row
        return matrix, self._engine.openrouter_model


def _score_like_a_live_run(
    candidates: list[_FreshCandidate], embeddings: _StoredEmbeddings, store: StateStore
) -> tuple[list[_FreshCandidate], int]:
    """Score each item (sorted by date) against everything published within 72 hours of it.

    Works in 72-hour blocks: one similarity matrix for a whole month would not fit on a small server.
    Returns the scored items and how many of them had a stored embedding.
    """
    times = [c.effective_dt.timestamp() for c in candidates]
    scored: list[_FreshCandidate] = []
    with_embedding = 0
    while len(scored) < len(candidates):
        start = len(scored)
        end = bisect_right(times, times[start] + CONVERGENCE_WINDOW_SECONDS)
        lo = bisect_left(times, times[start] - CONVERGENCE_WINDOW_SECONDS)
        hi = bisect_right(times, times[end - 1] + CONVERGENCE_WINDOW_SECONDS)
        pool = [replace(c) for c in candidates[lo:hi]]
        sims, _, _, _, is_dense, model_id, dims = _compute_similarity_blocks(
            fresh_texts=[c.item.match_text() or c.item.url or "untitled" for c in pool],
            archive_texts=[],
            surfaced_texts=[],
            external_trends=None,
            embedding_engine=embeddings,
        )
        block = slice(start - lo, end - lo)
        if is_dense:  # an item without a stored vector is not even similar to itself
            with_embedding += int(np.count_nonzero(sims.diagonal()[block]))
        for i, t in enumerate(times[lo:hi]):
            sims[i, : max(0, bisect_left(times, t - CONVERGENCE_WINDOW_SECONDS) - lo)] = 0.0
            sims[i, bisect_right(times, t + CONVERGENCE_WINDOW_SECONDS) - lo :] = 0.0
        thresholds = (
            _resolve_track2b_dense_thresholds(
                DEFAULT_DENSE_CONVERGENCE_THRESHOLD, store, model_id, dims, sims[block, block]
            )
            if is_dense
            else None
        )
        # Without a stored vector for the item or the prototypes, the lexical path applies (`None`).
        proto_rows = [r if any(r) else None for r in _compute_semantic_quality_scores(pool, embeddings) or []]
        _score_all_candidates(
            pool,
            sims,
            thresholds.convergence if thresholds is not None else SPARSE_CONVERGENCE_THRESHOLD,
            fresh_vs_arch=None,
            fresh_vs_ext=None,
            external_trends=None,
            is_dense=is_dense,
            proto_score_rows=proto_rows or None,
            margin_scale=_compute_semantic_margin_scale([r for r in proto_rows if r]),
            dense_thresholds=thresholds,
        )
        scored.extend(pool[block])
    return scored, with_embedding


def _engagement_won(snapshot: dict[str, Any], origin_platform: str | None) -> float:
    """Engagement a story won after the bot could have called it.

    On a platform it newly reaches, it starts at zero. On the platform the bot read it from, and for lifetime
    counters, only growth since we first saw it counts, and only when it at least doubled: a story that was
    already big when the bot found it is not a prediction.
    """
    total, first_seen = float(snapshot["max_engagement_total"]), float(snapshot["min_engagement_total"])
    if snapshot["platform"] != origin_platform and snapshot["platform"] not in LIFETIME_COUNTER_PLATFORMS:
        return total
    return total - first_seen if total >= 2.0 * first_seen else 0.0


def _make_snapshot_signal_id(platform: str, canonical_url: str) -> str:
    return hashlib.sha1(f"{platform}:{canonical_url}".encode("utf-8")).hexdigest()[:16]


def _candidate_snapshot_urls(url: str) -> list[str]:
    """Generate canonical URL variants (including arXiv <-> HF Daily Papers mirrors) for snapshot lookup."""
    canon = canonicalize_url(url)
    urls: list[str] = []
    if canon:
        urls.append(canon)
    aid = _extract_arxiv_id(url)
    if aid:
        for alt in (
            f"https://arxiv.org/abs/{aid}",
            f"https://huggingface.co/papers/{aid}",
        ):
            c_alt = canonicalize_url(alt)
            if c_alt and c_alt not in urls:
                urls.append(c_alt)
    return urls


def _candidate_snapshot_ids_for_url(url: str) -> list[tuple[str, str]]:
    """Return `(signal_id, platform)` pairs that could appear in `signal_snapshots` for `url`."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for c_url in _candidate_snapshot_urls(url):
        for plat in EXTERNAL_SNAPSHOT_PLATFORMS:
            sid = _make_snapshot_signal_id(plat, c_url)
            if sid not in seen:
                seen.add(sid)
                out.append((sid, plat))
    return out


def _resolve_item_timestamp(item: BotDBItem) -> datetime | None:
    return parse_timestamp_utc(item.published_at) or parse_timestamp_utc(item.created_at)


def _precision_at_fraction(
    scored_rows: list[tuple[float, bool]],
    fraction: float,
) -> tuple[float, int, int]:
    """Return `(precision, hits_in_top, top_k)` for the top `fraction` of items sorted by score desc."""
    if not scored_rows:
        return 0.0, 0, 0
    ordered = sorted(scored_rows, key=lambda r: r[0], reverse=True)
    top_k = max(1, int(round(len(ordered) * fraction)))
    top_slice = ordered[:top_k]
    hits = sum(1 for _, is_hit in top_slice if is_hit)
    return round(hits / top_k, 4), hits, top_k


def run_scoring_backtest(
    db_configs: list[SourceDBConfig],
    state_db_path: str,
    *,
    min_age_days: float = 2.0,
    max_age_days: float = 30.0,
    min_external_engagement: float = 15.0,
    min_quant_floor: float = 48.0,
    auto_detect_single_db: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Run offline calibration diagnostics, Track 2B `signal_snapshots` breakout backtest,
    and human `alert_feedback` evaluation with zero paid API calls."""
    now = now_utc or datetime.now(timezone.utc)
    store = StateStore(state_db_path)

    # 1. Dense calibration telemetry & derived Track 2A / Track 2B thresholds
    calibrations: list[dict[str, Any]] = []
    for row in store.list_similarity_calibrations():
        cal = _calibration_from_stats(
            bg_median=row["bg_median"],
            bg_sigma=row["bg_sigma"],
            source="persisted",
            sample_count=row["sample_count"],
        )
        fit_cos_equiv = cal.baseline + DEFAULT_MIN_DENSE_MATCH_FIT * (1.0 - cal.baseline)
        t2b_thresh = _resolve_track2b_dense_thresholds(
            DEFAULT_DENSE_CONVERGENCE_THRESHOLD,
            store,
            row["model_id"],
            row["dimensions"],
        )
        calibrations.append(
            {
                **row,
                "derived_baseline": round(cal.baseline, 4),
                "derived_entry_threshold": round(cal.entry_threshold, 4),
                "derived_drift_guard": round(cal.drift_guard, 4),
                "derived_min_fit_cosine_025": round(fit_cos_equiv, 4),
                "derived_track2b_convergence": round(t2b_thresh.convergence, 4),
                "derived_track2b_dedup": round(t2b_thresh.dedup, 4),
                "derived_track2b_topic_cooldown": round(t2b_thresh.topic_cooldown, 4),
                "derived_track2b_ext_sat_hard": round(t2b_thresh.ext_sat_hard, 4),
            }
        )

    # 2. Load historical bot DB items across the requested lookback window
    lookback_hours = max(24, int(round(max_age_days * 24.0)))
    all_items, db_health = load_all_bot_databases(
        configs=db_configs,
        lookback_hours=lookback_hours,
        min_relevance=0.0,
        auto_detect_single_db=auto_detect_single_db,
        max_rows_per_bot=MAX_ROWS_PER_BOT,
        now_utc=now,
    )

    # Per-bot & combined relevance_score distributions
    rel_by_bot: dict[str, Counter[float]] = defaultdict(Counter)
    rel_combined: Counter[float] = Counter()
    for it in all_items:
        bucket = round(float(it.relevance_score), 1)
        rel_by_bot[it.bot_name][bucket] += 1
        rel_combined[bucket] += 1

    # Deduplicate items by canonical artifact key and split into evaluation window (`min_age_days..max_age_days`)
    min_age_h = max(0.0, float(min_age_days) * 24.0)
    max_age_h = max(min_age_h + 1.0, float(max_age_days) * 24.0)

    eval_by_key: dict[str, tuple[BotDBItem, datetime, float]] = {}
    for it in all_items:
        if not it.url:
            continue
        eff_dt = _resolve_item_timestamp(it)
        if eff_dt is None:
            continue
        age_h = (now - eff_dt).total_seconds() / 3600.0
        if age_h < min_age_h or age_h > max_age_h:
            continue
        dk = _url_dedup_key(it.url)
        if not dk:
            continue
        prev = eval_by_key.get(dk)
        if prev is None or (it.relevance_score, -age_h) > (prev[0].relevance_score, -prev[2]):
            eval_by_key[dk] = (it, eff_dt, age_h)

    eval_entries = sorted(eval_by_key.values(), key=lambda tup: tup[1])

    # 3. Join evaluation items against `signal_snapshots` by exact `(platform, canonical_url)` hash
    item_candidate_sids: dict[str, list[str]] = {}
    all_sids: list[str] = []
    for it, _dt, _age in eval_entries:
        dk = _url_dedup_key(it.url)
        sids = [sid for sid, _plat in _candidate_snapshot_ids_for_url(it.url)]
        item_candidate_sids[dk] = sids
        all_sids.extend(sids)

    snap_stats = store.get_signal_snapshot_stats_by_ids(all_sids)

    # 4. Offline Track 2B scoring (evaluates each item at simulated age=6h to isolate content/signal merit)
    candidates: list[_FreshCandidate] = []
    for it, eff_dt, _age_h in eval_entries:
        candidates.append(
            _FreshCandidate(
                item=it,
                dedup_key=_url_dedup_key(it.url),
                effective_dt=eff_dt,
                age_hours=6.0,
            )
        )

    embeddings = _StoredEmbeddings(EmbeddingEngine(state_store=store, enable_embeddings=True))
    candidates, items_with_embedding = _score_like_a_live_run(candidates, embeddings, store)

    # 5. Match outcomes (external breakout proxy + human feedback)
    feedback_map = store.get_alert_feedback()
    scored_proxy: list[tuple[float, bool]] = []
    hit_cands: list[_FreshCandidate] = []
    miss_cands: list[_FreshCandidate] = []
    missed_breakouts: list[dict[str, Any]] = []
    human_eval_rows: list[dict[str, Any]] = []

    for cand in candidates:
        dk = cand.dedup_key
        matched_snaps = [
            snap_stats[sid]
            for sid in item_candidate_sids.get(dk, [])
            if sid in snap_stats
        ]
        # Qualify as a downstream external breakout when seen at or after bot ingestion
        # (allowing 2h clock/scrape slack) with meaningful engagement won since then.
        breakouts: dict[str, float] = {}
        origin_platform = _infer_db_origin_platform(cand.item)
        stored_dt = parse_timestamp_utc(cand.item.created_at) or cand.effective_dt
        for sp in matched_snaps:
            first_dt = parse_timestamp_utc(sp["first_seen_utc"])
            if first_dt is not None and first_dt < stored_dt - timedelta(hours=2):
                continue
            won = _engagement_won(sp, origin_platform)
            if won >= float(min_external_engagement):
                breakouts[sp["platform"]] = max(won, breakouts.get(sp["platform"], 0.0))

        is_hit = bool(breakouts)
        scored_proxy.append((cand.quant_score, is_hit))
        if is_hit:
            hit_cands.append(cand)
            if cand.quant_score < float(min_quant_floor):
                missed_breakouts.append(
                    {
                        "bot_name": cand.item.bot_name,
                        "title": cand.item.title[:100],
                        "url": cand.item.url,
                        "relevance_score": cand.item.relevance_score,
                        "quant_score": cand.quant_score,
                        "external_platforms": sorted(breakouts),
                        "max_external_engagement": round(max(breakouts.values()), 1),
                    }
                )
        else:
            miss_cands.append(cand)

        fb = feedback_map.get(dk) or feedback_map.get(cand.item.url)
        if fb is not None:
            human_eval_rows.append(
                {
                    "dedup_key": dk,
                    "url": cand.item.url,
                    "title": cand.item.title[:100],
                    "label": fb["label"],
                    "quant_score": cand.quant_score,
                    "relevance_score": cand.item.relevance_score,
                }
            )

    missed_breakouts.sort(key=lambda r: r["max_external_engagement"], reverse=True)

    # Per-component lift analysis (Hit mean vs Miss mean)
    component_lift: dict[str, dict[str, float]] = {}
    if hit_cands and miss_cands:
        all_keys = list(hit_cands[0].breakdown.keys())
        for k in all_keys:
            h_mean = sum(c.breakdown.get(k, 0.0) for c in hit_cands) / len(hit_cands)
            m_mean = sum(c.breakdown.get(k, 0.0) for c in miss_cands) / len(miss_cands)
            component_lift[k] = {
                "hit_mean": round(h_mean, 2),
                "miss_mean": round(m_mean, 2),
                "delta": round(h_mean - m_mean, 2),
            }

    n_eval = len(candidates)
    n_hits = len(hit_cands)
    base_rate = round(n_hits / n_eval, 4) if n_eval else 0.0
    p10, p10_hits, p10_k = _precision_at_fraction(scored_proxy, 0.10)
    p20, p20_hits, p20_k = _precision_at_fraction(scored_proxy, 0.20)

    gold_scores = [r["quant_score"] for r in human_eval_rows if r["label"] == "gold"]
    meh_scores = [r["quant_score"] for r in human_eval_rows if r["label"] == "meh"]
    junk_scores = [r["quant_score"] for r in human_eval_rows if r["label"] == "junk"]

    return {
        "generated_at_utc": now.isoformat(),
        "window_days": {"min_age_days": min_age_days, "max_age_days": max_age_days},
        "db_health": db_health,
        "calibrations": calibrations,
        "relevance_distributions": {
            "combined": {str(k): v for k, v in sorted(rel_combined.items())},
            "by_bot": {
                b: {str(k): v for k, v in sorted(cnt.items())}
                for b, cnt in sorted(rel_by_bot.items())
            },
        },
        "snapshot_proxy_backtest": {
            "evaluated_items": n_eval,
            "items_with_stored_embedding": items_with_embedding,
            "external_breakouts": n_hits,
            "base_rate": base_rate,
            "hit_mean_quant": round(sum(c.quant_score for c in hit_cands) / n_hits, 2) if n_hits else None,
            "hit_median_quant": round(_median([c.quant_score for c in hit_cands]), 2) if n_hits else None,
            "miss_mean_quant": round(sum(c.quant_score for c in miss_cands) / len(miss_cands), 2) if miss_cands else None,
            "miss_median_quant": round(_median([c.quant_score for c in miss_cands]), 2) if miss_cands else None,
            "precision_at_top_10pct": {"precision": p10, "hits": p10_hits, "k": p10_k},
            "precision_at_top_20pct": {"precision": p20, "hits": p20_hits, "k": p20_k},
            "component_lift": component_lift,
            "missed_breakouts_below_floor": missed_breakouts[:15],
        },
        "human_feedback_evaluation": {
            "total_feedback_records": len(feedback_map),
            "matched_in_window": len(human_eval_rows),
            "counts": {
                "gold": len(gold_scores),
                "meh": len(meh_scores),
                "junk": len(junk_scores),
            },
            "gold_mean_quant": round(sum(gold_scores) / len(gold_scores), 2) if gold_scores else None,
            "meh_mean_quant": round(sum(meh_scores) / len(meh_scores), 2) if meh_scores else None,
            "junk_mean_quant": round(sum(junk_scores) / len(junk_scores), 2) if junk_scores else None,
        },
    }


def format_backtest_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable CLI report from `run_scoring_backtest()`."""
    lines: list[str] = [
        "=== Tech Trend Researcher — Scoring Diagnostics & Offline Backtest ===",
        f"Generated: {report['generated_at_utc']}",
        "",
        "1. Dense Similarity Calibration (`similarity_calibration`):",
    ]
    cals = report.get("calibrations") or []
    if not cals:
        lines.append("  (none persisted yet)")
    else:
        for c in cals:
            lines.append(
                f"  - {c['model_id']} @ {c['dimensions']}d (n={c['sample_count']}): "
                f"mu={c['bg_median']:.4f}, sigma={c['bg_sigma']:.4f} -> "
                f"baseline={c['derived_baseline']:.4f}, entry={c['derived_entry_threshold']:.4f}, "
                f"drift={c['derived_drift_guard']:.4f}, min_fit(0.25)={c['derived_min_fit_cosine_025']:.4f}, "
                f"2B(conv={c['derived_track2b_convergence']:.4f}, dedup={c['derived_track2b_dedup']:.4f}, "
                f"cd={c['derived_track2b_topic_cooldown']:.4f}, ext_sat={c['derived_track2b_ext_sat_hard']:.4f})"
            )

    lines.append("")
    lines.append("2. Upstream `relevance_score` Distribution:")
    comb = report["relevance_distributions"]["combined"]
    total_rel = sum(comb.values()) or 1
    for score_k, cnt in comb.items():
        lines.append(f"  - {score_k}: {cnt} ({100.0 * cnt / total_rel:.1f}%)")

    px = report["snapshot_proxy_backtest"]
    lines.extend(
        [
            "",
            "3. Track 2B Offline Proxy Backtest (via `signal_snapshots`):",
            f"  - Evaluated items ({report['window_days']['min_age_days']}d..{report['window_days']['max_age_days']}d old): "
            f"{px['evaluated_items']} ({px['items_with_stored_embedding']} with a stored embedding; the rest use word overlap only)",
            f"  - Downstream external breakouts: {px['external_breakouts']} (base rate: {px['base_rate'] * 100:.2f}%)",
            f"  - Quant score — Hit mean/med: {px['hit_mean_quant']} / {px['hit_median_quant']} | "
            f"Miss mean/med: {px['miss_mean_quant']} / {px['miss_median_quant']}",
            f"  - Precision@Top10%: {px['precision_at_top_10pct']['precision'] * 100:.1f}% "
            f"({px['precision_at_top_10pct']['hits']}/{px['precision_at_top_10pct']['k']})",
            f"  - Precision@Top20%: {px['precision_at_top_20pct']['precision'] * 100:.1f}% "
            f"({px['precision_at_top_20pct']['hits']}/{px['precision_at_top_20pct']['k']})",
        ]
    )
    if px["component_lift"]:
        lines.append("  - Component Lift (Hit mean vs Miss mean):")
        for k, vals in sorted(px["component_lift"].items(), key=lambda kv: kv[1]["delta"], reverse=True):
            lines.append(
                f"      {k:30s}: hit={vals['hit_mean']:5.2f}  miss={vals['miss_mean']:5.2f}  delta={vals['delta']:+6.2f}"
            )
    if px["missed_breakouts_below_floor"]:
        lines.append("  - Top Missed Breakouts (scored below quant floor yet surged externally):")
        for mb in px["missed_breakouts_below_floor"][:5]:
            lines.append(
                f"      [quant={mb['quant_score']:.1f}, rel={mb['relevance_score']:.1f}, "
                f"ext_eng={mb['max_external_engagement']:.0f} on {','.join(mb['external_platforms'])}] {mb['title']}"
            )

    hf = report["human_feedback_evaluation"]
    lines.extend(
        [
            "",
            "4. Personal Ground-Truth Feedback (`alert_feedback`):",
            f"  - Total logged: {hf['total_feedback_records']} (matched in window: {hf['matched_in_window']})",
            f"  - Counts: gold={hf['counts']['gold']}, meh={hf['counts']['meh']}, junk={hf['counts']['junk']}",
            f"  - Mean Quant — gold={hf['gold_mean_quant']}, meh={hf['meh_mean_quant']}, junk={hf['junk_mean_quant']}",
        ]
    )
    return "\n".join(lines)


def export_feedback_csv(state_store: StateStore, csv_path: str) -> int:
    rows = list(state_store.get_alert_feedback().values())
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["dedup_key", "url", "track", "label", "title", "notes", "recorded_at_utc"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return len(rows)


def import_feedback_csv(state_store: StateStore, csv_path: str) -> int:
    count = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            url = str(row.get("url") or "").strip()
            label = str(row.get("label") or "").strip().lower()
            if not url or not label:
                continue
            dk = str(row.get("dedup_key") or "").strip() or _url_dedup_key(url)
            state_store.record_alert_feedback(
                url=url,
                label=label,
                dedup_key=dk,
                track=str(row.get("track") or ""),
                title=str(row.get("title") or ""),
                notes=str(row.get("notes") or ""),
                recorded_at_utc=str(row.get("recorded_at_utc") or "").strip() or None,
            )
            count += 1
    return count


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Offline scoring diagnostics, signal_snapshots backtest, and alert_feedback logger"
    )
    parser.add_argument("--state-db", default=os.getenv("STATE_DB_PATH", "./data/researcher_state.db"))
    parser.add_argument("--min-age-days", type=float, default=2.0)
    parser.add_argument("--max-age-days", type=float, default=30.0)
    parser.add_argument("--min-ext-eng", type=float, default=15.0)
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument(
        "--rate",
        nargs=2,
        metavar=("URL", "LABEL"),
        help="Log personal feedback (`gold` | `meh` | `junk`) for an alert URL",
    )
    parser.add_argument("--track", default="", help="Track label when using --rate (e.g. 2a, 2b, 2c, catalyst)")
    parser.add_argument("--title", default="", help="Optional alert title when using --rate")
    parser.add_argument("--notes", default="", help="Optional notes when using --rate")
    parser.add_argument("--export-feedback", default="", help="Export alert_feedback table to CSV")
    parser.add_argument("--import-feedback", default="", help="Import alert_feedback rows from CSV")
    args = parser.parse_args()

    store = StateStore(args.state_db)
    if args.rate:
        url, label = args.rate
        rec = store.record_alert_feedback(
            url=url,
            label=label,
            dedup_key=_url_dedup_key(url),
            track=args.track,
            title=args.title,
            notes=args.notes,
        )
        print(f"Recorded feedback: {rec['label'].upper()} -> {rec['url']} (key={rec['dedup_key']})")
        return

    if args.export_feedback:
        n = export_feedback_csv(store, args.export_feedback)
        print(f"Exported {n} feedback row(s) to {args.export_feedback}")
        return

    if args.import_feedback:
        n = import_feedback_csv(store, args.import_feedback)
        print(f"Imported {n} feedback row(s) from {args.import_feedback}")
        return

    db_configs = parse_source_db_specs(
        specs_raw=os.getenv("SOURCE_DB_SPECS"),
        legacy_single_path=os.getenv("AI_HARDWARE_DB_PATH"),
    )
    auto_detect = os.getenv("AUTO_DETECT_SINGLE_DB", "true").strip().lower() in ("1", "true", "yes", "on")
    report = run_scoring_backtest(
        db_configs=db_configs,
        state_db_path=args.state_db,
        min_age_days=args.min_age_days,
        max_age_days=args.max_age_days,
        min_external_engagement=args.min_ext_eng,
        auto_detect_single_db=auto_detect,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_backtest_report(report))


if __name__ == "__main__":
    main()
