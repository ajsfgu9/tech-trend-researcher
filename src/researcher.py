"""Main Tech Trend Researcher orchestrator (multi-DB + 3-layer trend discovery + catalyst & convergence + dual-cadence Telegram)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv

from src.autonomous_daemon import run_autonomous_daemon, touch_heartbeat
from src.db_bridge import MultiDBStateWatcher, load_all_bot_databases, parse_source_db_specs
from src.external_collectors import collect_all_external_signals
from src.llm_client import DualLLMClient
from src.market_catalysts import retrieve_catalyst_db_context
from src.matcher import match_db_items_to_external_trends, select_previral_standalone_picks
from src.models import (
    CollectorStatus,
    ExternalSignal,
    ExternalTrendCluster,
    MarketCatalyst,
    SourceDBConfig,
    get_platform_causal_layer,
)
from src.previral_x import _url_dedup_key
from src.security_utils import (
    atomic_write_text,
    check_dotenv_permissions,
    escape_markdown_cell,
    install_log_redaction,
    redact_secrets,
    sanitize_url_for_markdown,
)
from src.similarity import EmbeddingEngine
from src.specialist_convergence import detect_specialist_convergence
from src.state_store import StateStore
from src.telegram_notifier import (
    TELEGRAM_MAX_FAILURES,
    TELEGRAM_MAX_MATCHES,
    TELEGRAM_MAX_TRENDS,
    duplicate_output_to_telegram,
    format_telegram_delta_html,
    send_delta_update_to_telegram,
    telegram_target,
)
from src.time_utils import parse_timestamp_utc
from src.trend_detector import detect_external_trends

log = logging.getLogger("tech-trend-researcher")

DEFAULT_MAX_DISPLAY_HF_MODELS = 0  # no limit: no source is held back unless you ask for it
DEFAULT_MAX_TRACK2A_MATCHES_PER_CLUSTER = 0  # 0 = no cap
DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT = 0.85
DEFAULT_PREVIRAL_DAILY_PACING_TARGET = 0  # 0 = no pacing
DEFAULT_FULL_DIGEST_INTERVAL_HOURS = 3.0
TREND_SUMMARY_REUSE_HOURS = 24.0
TREND_SUMMARY_STATE_KEY = "trend_summaries"


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    install_log_redaction()


def _select_diverse_display_trends(
    all_external_trends: list[ExternalTrendCluster],
    top_n: int,
    max_single_platform_hf_models: int = DEFAULT_MAX_DISPLAY_HF_MODELS,
) -> list[ExternalTrendCluster]:
    """Select Output 1 display trends up to `top_n`, on request with a cap on single-platform
    Hugging Face model cards.

    - The full `all_external_trends` pool (e.g. top 60) remains untouched for Track 2A/2B/2C.
    - Any Hugging Face model cluster that breaks out onto a second platform (HN, GitHub,
      Techmeme, Bluesky, etc.) bypasses the single-platform cap automatically.
    - Setting `max_single_platform_hf_models <= 0` disables the display cap.
    """
    if top_n <= 0 or not all_external_trends:
        return []
    cap = int(max_single_platform_hf_models)
    if cap <= 0:
        return all_external_trends[:top_n]

    selected: list[ExternalTrendCluster] = []
    hf_single_count = 0
    for cluster in all_external_trends:
        plats = {(p or "").strip().lower() for p in (cluster.platforms or []) if p}
        if plats == {"hf_trending_models"}:
            if hf_single_count >= cap:
                continue
            hf_single_count += 1
        selected.append(cluster)
        if len(selected) >= top_n:
            break
    return selected


def _is_artifact(signal: ExternalSignal) -> bool:
    return get_platform_causal_layer(signal.platform) == "L1"


def _output1_trend_keys(trend: ExternalTrendCluster) -> list[str]:
    """Links that stand for a trend: its lead, which the message shows, and every thread or article about it.

    A repository, model or paper page further down is left out, because one trend can group unrelated ones."""
    reports = [s for s in trend.signals[1:] if not _is_artifact(s)]
    keys = [_url_dedup_key(s.url) for s in trend.signals[:1] + reports]
    return [k for k in dict.fromkeys(keys) if k] or [f"label:{' '.join(trend.label.lower().split())}"]


def _is_known_trend(trend: ExternalTrendCluster, reported: dict[str, str]) -> bool:
    """A story stays known when another of its sites takes the lead. A new repository, model or paper is news."""
    keys = _output1_trend_keys(trend)
    if trend.signals and _is_artifact(trend.signals[0]):
        keys = keys[:1]
    return any(k in reported for k in keys)


def _shown_or_known(keys: list[str], shown: int, reported: dict[str, str]) -> list[str]:
    """Keys a full digest marks as reported: the ones it lists and those listed before.

    The rest has never been in a message, so it stays new and follows in the next update."""
    return keys[:shown] + [k for k in keys[shown:] if k in reported]


def _summarize_trends(
    trends: list[ExternalTrendCluster],
    llm: DualLLMClient,
    state_store: StateStore,
    now: datetime,
) -> None:
    """Attach one LLM sentence per trend, reused while the trend keeps the same links.

    Otherwise every 10-minute scan would pay for the same sentences, even when it sends nothing."""
    cutoff = (now - timedelta(hours=TREND_SUMMARY_REUSE_HOURS)).isoformat()
    try:
        stored = json.loads(state_store.get_state(TREND_SUMMARY_STATE_KEY) or "{}")
    except json.JSONDecodeError:
        stored = {}
    summaries = {k: v for k, v in stored.items() if v["at"] >= cutoff}
    for trend in trends:
        key = " ".join(sorted(_output1_trend_keys(trend)))
        if key in summaries:
            trend.llm_analysis = {"mode": "llm", "summary": summaries[key]["summary"]}
            continue
        trend.llm_analysis = llm.analyze_external_trend(trend)
        if trend.llm_analysis.get("mode") == "llm" and trend.llm_analysis.get("summary"):
            summaries[key] = {"at": now.isoformat(), "summary": trend.llm_analysis["summary"]}
    if summaries != stored:
        state_store.set_state(TREND_SUMMARY_STATE_KEY, json.dumps(summaries))


def _llm_failure_key(fail: dict[str, Any]) -> str:
    track = str(fail.get("track") or "").strip().lower()
    url_k = _url_dedup_key(str(fail.get("url") or ""))
    return f"{track}||{url_k}" if url_k else ""


def _md_link(title: Any, url: Any, max_len: int) -> str:
    label = escape_markdown_cell(title, max_len=max_len) or "-"
    safe_url = sanitize_url_for_markdown(str(url or ""))
    if safe_url:
        return f"[{label}]({safe_url})"
    return label


def _render_dashboard_markdown(payload: dict[str, Any]) -> str:
    out1 = payload["output_1_external_trends"]
    out2 = payload["output_2_database_viral_matches"]
    health = payload["source_health"]

    lines = [
        "# Tech Trend Researcher — Technological Developments & Pre-Viral X Report",
        "",
        f"- **Generated (UTC)**: `{escape_markdown_cell(payload['generated_at_utc'])}`",
        f"- **Trigger**: `{escape_markdown_cell(payload['trigger_reason'])}`",
        f"- **LLM Chain**: `{escape_markdown_cell(payload['llm_chain'])}`",
        f"- **Embedding Chain**: `{escape_markdown_cell(payload.get('embedding_chain', 'n/a'))}`",
        "",
        "## Source Health",
        "",
        "| Layer | Source | Status | Items | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for st in health.get("external_collectors", []):
        lines.append(
            f"| External | `{escape_markdown_cell(st['collector'])}` | `{escape_markdown_cell(st['status'])}` | "
            f"{st['items_collected']} | {escape_markdown_cell(st.get('detail') or '-', max_len=140)} |"
        )
    for name, info in (health.get("bot_databases") or {}).items():
        lines.append(
            f"| Bot DB | `{escape_markdown_cell(name)}` | `{escape_markdown_cell(info['status'])}` | "
            f"{info['loaded_items']} | `{escape_markdown_cell(info['configured_path'])}` |"
        )

    lines.extend(["", "## Output 1: Live External Trends", ""])
    if not out1:
        lines.append("_No live external trends detected in this window._")
    else:
        lines.extend(
            [
                "| Rank | Trend Score | Conf | Layers | Rate (/hr) | Velocity z | Platforms | Signals | Topic |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rank, tr in enumerate(out1, start=1):
            z_str = f"{tr['avg_velocity_z']:+.2f}" if tr.get("avg_velocity_z") is not None else "n/a"
            conf_val = tr.get("evidence_confidence")
            conf_str = f"{conf_val:.2f}" if isinstance(conf_val, (int, float)) else "-"
            layers_str = escape_markdown_cell("+".join(tr.get("causal_layers") or []) or "-")
            plats = escape_markdown_cell(", ".join(tr.get("platforms", [])))
            topic = escape_markdown_cell(tr.get("label", ""), max_len=85)
            lines.append(
                f"| **{rank:02d}** | **{tr['trend_score']:.1f}** | `{conf_str}` | `{layers_str}` | {tr['max_engagement_rate_per_hour']:.1f} | "
                f"`{z_str}` | `{plats}` | {tr['signal_count']} | {topic} |"
            )

    lines.extend(
        [
            "",
            "## Output 2A: Live Trend × Bot DB Matches (Full-Corpus MMR)",
            "",
            f"- **Match Status**: **{escape_markdown_cell(out2['has_viral_db_matches'])}**",
            f"- **Similarity Backend**: `{escape_markdown_cell(out2['similarity_backend'])}`",
            f"- **Summary**: {escape_markdown_cell(out2['summary'])}",
            "",
        ]
    )

    if out2["has_viral_db_matches"] == "YES":
        lines.extend(
            [
                "| Bot DB | ID | Type | Origin | Title | Utility | Match % | LLM Verified | Matched External Trend |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for m in out2["matched_database_items"]:
            ver = (
                "YES" if m["llm_verified"] is True else ("NO" if m["llm_verified"] is False else "n/a")
            )
            mtype = escape_markdown_cell(str(m.get("match_type") or "direct").upper())
            corr = escape_markdown_cell(str(m.get("corroboration_type") or "cross_source"))
            util = float(m.get("match_utility_score") or 0.0)
            title_md = _md_link(m.get("title", ""), m.get("url", ""), max_len=48)
            trend_md = escape_markdown_cell(m.get("matched_trend_label", ""), max_len=44)
            lines.append(
                f"| `{escape_markdown_cell(m['bot_name'])}` | `{m['db_item_id']}` | `{mtype}` | `{corr}` | {title_md} | "
                f"**{util:.1f}** | {m['combined_match_score']:.1f}% | `{ver}` | {trend_md} |"
            )

    cat_matches = out2.get("catalyst_context_matches") or []
    if cat_matches:
        lines.extend(
            [
                "",
                "## Output 2A-Catalyst: Market & Polymarket Shock Context",
                "",
                "| Catalyst | Bot DB | ID | Age | Score | Title | Entities |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for cm in cat_matches:
            age_v = cm.get("published_age_hours")
            age_s = f"{age_v:.0f}h" if isinstance(age_v, (int, float)) else "-"
            ents = escape_markdown_cell(", ".join(cm.get("matched_entities") or []) or "-")
            title_md = _md_link(cm.get("title", ""), cm.get("url", ""), max_len=48)
            lines.append(
                f"| `{escape_markdown_cell(cm.get('catalyst_metric') or '-')}` | "
                f"`{escape_markdown_cell(cm['bot_name'])}` | `{cm['db_item_id']}` | `{age_s}` | "
                f"**{cm.get('context_score', 0):.1f}** | {title_md} | `{ents}` |"
            )

    llm_failures = out2.get("llm_verification_failures") or []
    if llm_failures:
        lines.extend(
            [
                "",
                "## LLM Verification Failures (Held — Not Auto-Published)",
                "",
                "| Track | Bot DB | ID | Title | Target | Retries | Error |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for fail in llm_failures:
            title_md = _md_link(fail.get("title", ""), fail.get("url", ""), max_len=48)
            err_md = escape_markdown_cell(redact_secrets(str(fail.get("error") or "-")), max_len=80)
            lines.append(
                f"| `{escape_markdown_cell(fail.get('track') or '-')}` | "
                f"`{escape_markdown_cell(fail.get('bot_name') or '-')}` | `{escape_markdown_cell(fail.get('db_item_id') or '-')}` | "
                f"{title_md} | {escape_markdown_cell(fail.get('target_label') or '-', max_len=44)} | "
                f"`{int(fail.get('attempts') or 0)}` | `{err_md}` |"
            )

    previral = out2.get("previral_standalone_picks") or []
    lines.extend(
        [
            "",
            "## Output 2B: Pre-Viral X Picks (Strict <=72h Tech Breakthroughs)",
            "",
        ]
    )
    if not previral:
        lines.append("_No fresh (<=72h) pre-viral X tech picks met the score threshold in this window._")
    else:
        lines.extend(
            [
                "| Bot DB | ID | Age | X Score | Quant | Title | Drivers |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for p in previral:
            age_val = p.get("published_age_hours")
            age_str = f"{age_val:.0f}h" if isinstance(age_val, (int, float)) else "-"
            q_val = p.get("quant_previral_score")
            q_str = f"{q_val:.1f}" if isinstance(q_val, (int, float)) else "-"
            drivers = escape_markdown_cell("; ".join(p.get("virality_drivers") or []), max_len=65)
            title_md = _md_link(p.get("title", ""), p.get("url", ""), max_len=48)
            lines.append(
                f"| `{escape_markdown_cell(p['bot_name'])}` | `{p['db_item_id']}` | `{age_str}` | **{p['x_virality_score']:.1f}** | "
                f"`{q_str}` | {title_md} | {drivers} |"
            )

    conv_clusters = out2.get("specialist_convergence") or []
    if conv_clusters:
        lines.extend(
            [
                "",
                "## Output 2C: Independent Specialist Convergence Radar (<=48h)",
                "",
                "| Score | Status | Venues | Bots | Age | Lead Story | Publishers |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for cc in conv_clusters:
            st_tag = "CONFIRMED" if cc.get("already_in_output1") else "EARLY"
            pubs_str = escape_markdown_cell(", ".join(cc.get("publishers") or []), max_len=48)
            bots_str = escape_markdown_cell(", ".join(cc.get("bots") or []))
            title_md = _md_link(cc.get("label", ""), cc.get("lead_url", ""), max_len=52)
            lines.append(
                f"| **{cc.get('convergence_score', 0):.1f}** | `{st_tag}` | "
                f"{cc.get('independent_publishers', 0)} | `{bots_str}` | `{cc.get('newest_age_hours', 0):.0f}h` | "
                f"{title_md} | `{pubs_str}` |"
            )

    return "\n".join(lines)


def run_pipeline(
    db_configs: list[SourceDBConfig],
    state_db_path: str,
    output_json_path: str,
    dashboard_md_path: str,
    external_lookback_hours: int = 48,
    db_lookback_hours: int = 336,
    top_n: int = 12,
    match_top_n: int = 60,
    max_display_hf_models: int | None = None,
    cluster_similarity_threshold: float = 0.28,
    db_match_threshold: float = 0.18,
    dense_match_threshold: float = 0.58,
    min_db_relevance: float = 7.0,
    min_match_utility: float = 32.0,
    min_dense_match_fit: float | None = None,
    match_mmr_lambda: float = 0.72,
    max_track2a_matches: int = 15,
    max_track2a_matches_per_cluster: int | None = None,
    track2a_verdict_cache_hours: float | None = None,
    llm_verify_max_retries: int | None = None,
    catalyst_lookback_hours: int = 168,
    catalyst_min_relevance: float = 7.5,
    max_catalyst_context_matches: int = 5,
    catalyst_cooldown_hours: int = 36,
    previral_lookback_hours: int = 72,
    previral_min_relevance: float = 7.0,
    max_previral_picks: int = 3,
    previral_cooldown_hours: int = 72,
    previral_min_quant_score: float = 48.0,
    previral_min_llm_score: float = 72.0,
    previral_llm_blend_weight: float = DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT,
    previral_min_blended_score: float = 65.0,
    previral_cohort_z_min: float = 1.0,
    previral_daily_pacing_target: int | None = None,
    previral_dense_convergence_threshold: float | None = None,
    convergence_lookback_hours: int = 48,
    convergence_min_relevance: float = 7.5,
    convergence_min_publishers: int = 2,
    max_specialist_convergence: int = 5,
    convergence_cooldown_hours: int = 48,
    max_llm_trend_analyses: int = 8,
    max_llm_match_verifications: int = 15,
    full_digest_interval_hours: float = DEFAULT_FULL_DIGEST_INTERVAL_HOURS,
    telegram_delta_updates: bool = True,
    llm_client: DualLLMClient | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    external_signals_override: list[ExternalSignal] | None = None,
    market_catalysts_override: list[MarketCatalyst] | None = None,
    auto_detect_single_db: bool = True,
    trigger_reason: str = "manual",
    telegram_session: Any | None = None,
    now_utc: datetime | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute one full, strictly separated trend discovery and multi-DB matching cycle."""
    run_now = now_utc or datetime.now(timezone.utc)
    state_store = StateStore(state_db_path)
    llm = llm_client or DualLLMClient()
    embedder = embedding_engine or EmbeddingEngine(state_store=state_store)

    if max_display_hf_models is None:
        try:
            eff_max_display_hf = int(
                os.getenv("MAX_DISPLAY_HF_MODELS", str(DEFAULT_MAX_DISPLAY_HF_MODELS))
            )
        except ValueError:
            eff_max_display_hf = DEFAULT_MAX_DISPLAY_HF_MODELS
    else:
        eff_max_display_hf = int(max_display_hf_models)

    # Step 1: Strictly external live trend collection (L1 + L2 + L3)
    live_catalysts: list[MarketCatalyst] = []
    if external_signals_override is not None:
        external_signals = list(external_signals_override)
        collector_statuses = [
            CollectorStatus("override", True, "ok", len(external_signals), "Injected test/override signals")
        ]
        if market_catalysts_override is not None:
            live_catalysts = list(market_catalysts_override)
    else:
        external_signals, collector_statuses = collect_all_external_signals(
            lookback_hours=external_lookback_hours,
            catalysts_out=live_catalysts,
        )
        if market_catalysts_override is not None:
            live_catalysts = list(market_catalysts_override)
    log.info(
        "External collection complete: %d live signals (%d active market/Polymarket catalyst(s)).",
        len(external_signals),
        len(live_catalysts),
    )

    # Step 2: Read-only multi-DB load from all upstream bots
    db_items, db_health = load_all_bot_databases(
        configs=db_configs,
        lookback_hours=db_lookback_hours,
        min_relevance=min_db_relevance,
        auto_detect_single_db=auto_detect_single_db,
        now_utc=run_now,
    )
    log.info(
        "Loaded %d classified DB items across %d bot database(s).",
        len(db_items),
        len(db_configs),
    )

    # Step 3: Output 1 — Strictly external UPGMA clustering & Empirical-Bayes causal-layer ranking.
    all_external_trends = detect_external_trends(
        signals=external_signals,
        state_store=state_store,
        embedding_engine=embedder,
        similarity_threshold=cluster_similarity_threshold,
        top_n=max(top_n, match_top_n),
    )
    display_trends = _select_diverse_display_trends(
        all_external_trends,
        top_n=top_n,
        max_single_platform_hf_models=eff_max_display_hf,
    )
    _summarize_trends(display_trends[:max_llm_trend_analyses], llm, state_store, run_now)

    alerts_started_utc = run_now.isoformat()

    # Step 4A: Track 2A — Discovery-first Utility, hard dense fit gate, TTL verdict cache & fail-closed MMR
    db_matches = match_db_items_to_external_trends(
        external_trends=all_external_trends,
        db_items=db_items,
        embedding_engine=embedder,
        llm_client=llm,
        state_store=state_store,
        match_threshold=db_match_threshold,
        dense_match_threshold=dense_match_threshold,
        max_llm_verifications=max_llm_match_verifications,
        max_matches=max_track2a_matches,
        max_matches_per_cluster=max_track2a_matches_per_cluster,
        min_match_utility=min_match_utility,
        min_dense_match_fit=min_dense_match_fit,
        mmr_lambda=match_mmr_lambda,
        verdict_cache_ttl_hours=track2a_verdict_cache_hours,
        verify_max_retries=llm_verify_max_retries,
        now_utc=run_now,
    )

    # Preserve pure Track 2A MMR utility rank order (no unseen-first re-shuffling)
    matches = db_matches["matched_database_items"]

    # Step 4A-Catalyst: Entity-Catalyst Reverse Retrieval for active L3 market/Polymarket shocks
    matched_urls = {str(m.get("url") or "") for m in matches}
    catalyst_verification_failures: list[dict[str, Any]] = []
    catalyst_matches = retrieve_catalyst_db_context(
        catalysts=live_catalysts,
        db_items=db_items,
        exclude_urls=matched_urls,
        embedding_engine=embedder,
        llm_client=llm,
        state_store=state_store,
        lookback_hours=catalyst_lookback_hours,
        min_relevance=catalyst_min_relevance,
        max_total_matches=max_catalyst_context_matches,
        cooldown_hours=catalyst_cooldown_hours,
        verify_max_retries=llm_verify_max_retries,
        verification_failures_out=catalyst_verification_failures,
        now_utc=run_now,
    )
    db_matches["catalyst_context_matches"] = catalyst_matches
    db_matches["catalyst_context_count"] = len(catalyst_matches)

    all_llm_verification_failures = (
        list(db_matches.get("llm_verification_failures") or [])
        + catalyst_verification_failures
    )
    db_matches["llm_verification_failures"] = all_llm_verification_failures
    db_matches["llm_verification_failure_count"] = len(all_llm_verification_failures)

    # Step 4B: Track 2B — Silence-by-default Dense-Semantic Tech Breakthrough × X Phoenix engine (<=72h)
    # Exclude only confirmed Track 2A and Catalyst matches; items whose Track 2A/Catalyst check
    # failed stay held out of Track 2A/Catalyst without blocking independent Track 2B evaluation.
    previral_exclude_urls = matched_urls | {
        str(cm.get("url") or "") for cm in catalyst_matches if cm.get("url")
    }
    previral_picks = select_previral_standalone_picks(
        db_items=db_items,
        exclude_urls=previral_exclude_urls,
        llm_client=llm,
        lookback_hours=previral_lookback_hours,
        min_relevance=previral_min_relevance,
        max_picks=max_previral_picks,
        external_trends=all_external_trends,
        embedding_engine=embedder,
        state_store=state_store,
        cooldown_hours=previral_cooldown_hours,
        min_quant_score=previral_min_quant_score,
        min_llm_score=previral_min_llm_score,
        min_blended_score=previral_min_blended_score,
        cohort_z_min=previral_cohort_z_min,
        dense_convergence_threshold=previral_dense_convergence_threshold,
        llm_blend_weight=previral_llm_blend_weight,
        daily_pacing_target=previral_daily_pacing_target,
        now_utc=run_now,
    )
    db_matches["previral_standalone_picks"] = previral_picks
    db_matches["previral_count"] = len(previral_picks)

    # Step 4C: Isolated Cross-Bot Specialist Convergence Radar (<=48h, >=2 independent venues)
    specialist_conv = detect_specialist_convergence(
        db_items=db_items,
        external_trends=all_external_trends,
        embedding_engine=embedder,
        state_store=state_store,
        lookback_hours=convergence_lookback_hours,
        min_relevance=convergence_min_relevance,
        min_independent_publishers=convergence_min_publishers,
        max_clusters=max_specialist_convergence,
        cooldown_hours=convergence_cooldown_hours,
        now_utc=run_now,
    )
    db_matches["specialist_convergence"] = specialist_conv
    db_matches["specialist_convergence_count"] = len(specialist_conv)

    display_trend_dicts = [t.to_dict() for t in display_trends]
    payload: dict[str, Any] = {
        "generated_at_utc": run_now.isoformat(),
        "trigger_reason": trigger_reason,
        "llm_chain": llm.active_label(),
        "embedding_chain": embedder.active_label(),
        "source_health": {
            "external_collectors": [st.to_dict() for st in collector_statuses],
            "bot_databases": db_health,
        },
        "active_market_catalysts": [c.to_dict() for c in live_catalysts],
        "output_1_external_trends": display_trend_dicts,
        "output_2_database_viral_matches": db_matches,
    }
    dashboard_md = _render_dashboard_markdown(payload)

    # Step 5: Dual-Cadence Telegram Notification
    # - Every FULL_DIGEST_INTERVAL_HOURS (default 3h): send the full ranked Output 1 + Track 2A leaderboard digest.
    # - On fast 10-minute scans in between: send a clean Delta update ONLY when something new was added (silent otherwise).
    uses_telegram = telegram_target() is not None
    digest_state = state_store.get_telegram_digest_state(now_utc=run_now)
    reported_o1 = digest_state["reported_output1"]
    reported_2a = digest_state["reported_track2a"]
    reported_fail = digest_state["reported_failures"]
    last_full_dt = parse_timestamp_utc(digest_state.get("last_full_digest_at_utc"))
    full_interval_h = float(full_digest_interval_hours)
    full_due = (
        full_interval_h <= 0.0
        or last_full_dt is None
        or (run_now - last_full_dt).total_seconds() >= full_interval_h * 3600.0
    )

    shown_trends = display_trends[:TELEGRAM_MAX_TRENDS]
    t2a_keys = [_url_dedup_key(str(m.get("url") or "")) for m in matches]
    fail_keys = [_llm_failure_key(f) for f in all_llm_verification_failures]

    if not uses_telegram:
        payload["telegram_notification_mode"] = "disabled"
    elif full_due:
        payload["telegram_notification_mode"] = "full_digest"
        # A match can stay among the best for days. So the digest lists those that were sent longest ago, or never,
        # instead of the same first places every time. The number next to a match is still its rank.
        turn = sorted(range(len(matches)), key=lambda i: reported_2a.get(t2a_keys[i], ""))
        shown_2a = sorted(turn[:TELEGRAM_MAX_MATCHES])
        db_matches["telegram_digest_ranks"] = [i + 1 for i in shown_2a]
        delivered = duplicate_output_to_telegram(
            payload=payload,
            dashboard_md=dashboard_md,
            trigger_reason=trigger_reason,
            session=telegram_session,
        )
        if not delivered:
            log.error("Telegram did not accept the full digest; its alerts stay eligible for the next run.")
            state_store.forget_alerts_since(alerts_started_utc)
        else:
            state_store.record_telegram_digest_state(
                output1_keys=[k for t in shown_trends for k in _output1_trend_keys(t)],
                track2a_keys=[t2a_keys[i] for i in shown_2a],
                failure_keys=_shown_or_known(fail_keys, TELEGRAM_MAX_FAILURES, reported_fail),
                mark_full_digest=True,
                now_utc=run_now,
            )
    elif not telegram_delta_updates:
        # Nothing is sent before the next full digest, so alerts found now must stay eligible for it.
        payload["telegram_notification_mode"] = "silent_until_full_digest"
        state_store.forget_alerts_since(alerts_started_utc)
    else:
        new_output1 = [(rank, t) for rank, t in enumerate(shown_trends, start=1) if not _is_known_trend(t, reported_o1)]
        new_track2a = [
            (rank, m)
            for rank, (m, key) in enumerate(zip(matches, t2a_keys), start=1)
            if key and key not in reported_2a
        ]
        new_failures = [
            f for f, key in zip(all_llm_verification_failures, fail_keys) if key and key not in reported_fail
        ]
        has_changes = bool(
            new_output1 or new_track2a or catalyst_matches or previral_picks or specialist_conv or new_failures
        )
        if not has_changes:
            payload["telegram_notification_mode"] = "silent_no_change"
            log.info("Fast scan (%s): no new signals since last notification; Telegram silent.", trigger_reason)
        else:
            payload["telegram_notification_mode"] = "delta_update"
            delta_html = format_telegram_delta_html(
                generated_at_utc=payload["generated_at_utc"],
                trigger_reason=trigger_reason,
                llm_chain=payload["llm_chain"],
                new_output1=[(rank, t.to_dict()) for rank, t in new_output1],
                new_track2a=new_track2a,
                new_catalysts=catalyst_matches,
                new_previral=previral_picks,
                new_convergence=specialist_conv,
                new_llm_failures=new_failures,
                full_digest_interval_hours=full_interval_h,
            )
            delivered = send_delta_update_to_telegram(delta_html, session=telegram_session)
            if not delivered:
                log.error("Telegram did not accept the delta update; its alerts stay eligible for the next run.")
                state_store.forget_alerts_since(alerts_started_utc)
            else:
                # Only what the update lists is reported. The rest follows in the next one.
                state_store.record_telegram_digest_state(
                    output1_keys=[k for _, t in new_output1 for k in _output1_trend_keys(t)],
                    track2a_keys=[t2a_keys[rank - 1] for rank, _ in new_track2a[:TELEGRAM_MAX_MATCHES]],
                    failure_keys=[_llm_failure_key(f) for f in new_failures[:TELEGRAM_MAX_FAILURES]],
                    mark_full_digest=False,
                    now_utc=run_now,
                )

    atomic_write_text(
        output_json_path,
        json.dumps(payload, indent=2, ensure_ascii=False),
        mode=0o600,
    )
    atomic_write_text(
        dashboard_md_path,
        dashboard_md + "\n",
        mode=0o600,
    )

    state_store.prune_old_snapshots(retain_days=30)

    log.info(
        "Run complete (%s | tg=%s): Output 1 = %d external trend(s) (matched against %d); "
        "Output 2A = %s (%d match(es), %d catalyst context, %d held LLM verification failure(s)); "
        "Output 2B = %d pre-viral X pick(s); Output 2C = %d specialist convergence cluster(s).",
        trigger_reason,
        payload.get("telegram_notification_mode", "disabled"),
        len(display_trends),
        len(all_external_trends),
        db_matches["has_viral_db_matches"],
        db_matches["matched_count"],
        len(catalyst_matches),
        len(all_llm_verification_failures),
        len(previral_picks),
        len(specialist_conv),
    )
    return payload, dashboard_md


def _compact_state_db(state_db: str, force: bool = False) -> bool:
    """Shrink a bloated state DB. Housekeeping only: a failure is logged and never keeps the bot from starting."""
    try:
        store = StateStore(state_db)
        if not force and not store.needs_embedding_compaction():
            return True
        log.info("Compacting the state DB; this can take a minute the first time.")
        before_mb = os.path.getsize(state_db) / (1024 * 1024)
        stats = store.compact_embedding_cache(retain_days=30, vacuum=True)
        log.info(
            "State DB compacted: converted=%d, pruned=%d, db_size=%.1f MB -> %.1f MB.",
            stats["converted"],
            stats["pruned"],
            before_mb,
            os.path.getsize(state_db) / (1024 * 1024),
        )
        return bool(stats["vacuumed"])
    except Exception:
        log.exception("State DB compaction failed; continuing without it.")
        return False


def main() -> None:
    load_dotenv()
    _configure_logging()

    dotenv_warn = check_dotenv_permissions(".env")
    if dotenv_warn:
        log.warning("%s", dotenv_warn)

    parser = argparse.ArgumentParser(
        description="Tech Trend Researcher — Technological Discovery & Pre-Viral X Qualification Engine"
    )
    parser.add_argument(
        "--external-hours",
        type=int,
        default=int(os.getenv("EXTERNAL_LOOKBACK_HOURS", "48")),
    )
    parser.add_argument(
        "--db-hours",
        type=int,
        default=int(os.getenv("DB_LOOKBACK_HOURS", "336")),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=int(os.getenv("TOP_N_TRENDS", "12")),
    )
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM calls for this run")
    parser.add_argument("--once", action="store_true", help="Run once and exit instead of daemon mode")
    parser.add_argument(
        "--compact-embeddings",
        action="store_true",
        help="Convert legacy JSON embedding_cache rows to compact float32 BLOBs, prune >30d rows, VACUUM, and exit",
    )
    args = parser.parse_args()

    state_db = os.getenv("STATE_DB_PATH", "./data/researcher_state.db")
    if args.compact_embeddings:
        raise SystemExit(0 if _compact_state_db(state_db, force=True) else 1)
    _compact_state_db(state_db)

    db_configs = parse_source_db_specs(
        specs_raw=os.getenv("SOURCE_DB_SPECS"),
        legacy_single_path=os.getenv("AI_HARDWARE_DB_PATH"),
    )
    out_json = os.getenv("OUTPUT_JSON_PATH", "./data/trend_report.json")
    dash_md = os.getenv("DASHBOARD_MD_PATH", "./data/dashboard.md")
    hb_file = os.getenv("HEALTHCHECK_FILE", "./data/heartbeat.txt")
    auto_detect = os.getenv("AUTO_DETECT_SINGLE_DB", "true").strip().lower() in ("1", "true", "yes", "on")

    llm_client = DualLLMClient(provider="none") if args.no_llm else DualLLMClient()
    embedder = EmbeddingEngine(state_store=StateStore(state_db))

    log.info("Configured LLM chain: %s", llm_client.active_label())
    log.info("Configured embedding chain: %s", embedder.active_label())
    log.info("Configured source DBs: %s", [(c.name, c.db_path) for c in db_configs])

    daemon_enabled = (
        not args.once
        and os.getenv("DAEMON_MODE", "true").strip().lower() in ("1", "true", "yes", "on")
    )

    def _execute(reason: str) -> None:
        raw_vr = os.getenv("LLM_VERIFY_MAX_RETRIES", "").strip()
        verify_retries = int(raw_vr) if raw_vr else None
        raw_fit = os.getenv("MIN_DENSE_MATCH_FIT", "").strip()
        min_dense_fit = float(raw_fit) if raw_fit else None
        raw_hf_cap = os.getenv("MAX_DISPLAY_HF_MODELS", "").strip()
        max_hf_disp = int(raw_hf_cap) if raw_hf_cap else None
        raw_pv_conv = os.getenv("PREVIRAL_DENSE_CONVERGENCE_THRESHOLD", "").strip()
        pv_conv_thresh = float(raw_pv_conv) if raw_pv_conv else None
        tg_delta = os.getenv("TELEGRAM_DELTA_UPDATES", "true").strip().lower() in ("1", "true", "yes", "on")
        run_pipeline(
            db_configs=db_configs,
            state_db_path=state_db,
            output_json_path=out_json,
            dashboard_md_path=dash_md,
            external_lookback_hours=args.external_hours,
            db_lookback_hours=args.db_hours,
            top_n=args.top,
            match_top_n=int(os.getenv("MATCH_TOP_N_TRENDS", "60")),
            max_display_hf_models=max_hf_disp,
            cluster_similarity_threshold=float(os.getenv("CLUSTER_SIMILARITY_THRESHOLD", "0.28")),
            db_match_threshold=float(os.getenv("DB_MATCH_THRESHOLD", "0.18")),
            dense_match_threshold=float(os.getenv("DENSE_MATCH_THRESHOLD", "0.58")),
            min_db_relevance=float(os.getenv("MIN_DB_RELEVANCE_SCORE", "7.0")),
            min_match_utility=float(os.getenv("MIN_MATCH_UTILITY", "32.0")),
            min_dense_match_fit=min_dense_fit,
            match_mmr_lambda=float(os.getenv("MATCH_MMR_LAMBDA", "0.72")),
            max_track2a_matches=int(os.getenv("MAX_TRACK2A_MATCHES", "15")),
            max_track2a_matches_per_cluster=int(
                os.getenv("MAX_TRACK2A_MATCHES_PER_CLUSTER", str(DEFAULT_MAX_TRACK2A_MATCHES_PER_CLUSTER))
            ),
            track2a_verdict_cache_hours=float(os.getenv("TRACK2A_VERDICT_CACHE_HOURS", "24")),
            llm_verify_max_retries=verify_retries,
            catalyst_lookback_hours=int(os.getenv("CATALYST_LOOKBACK_HOURS", "168")),
            catalyst_min_relevance=float(os.getenv("CATALYST_MIN_RELEVANCE", "7.5")),
            max_catalyst_context_matches=int(os.getenv("MAX_CATALYST_CONTEXT_MATCHES", "5")),
            catalyst_cooldown_hours=int(os.getenv("CATALYST_COOLDOWN_HOURS", "36")),
            previral_lookback_hours=int(os.getenv("PREVIRAL_LOOKBACK_HOURS", "72")),
            previral_min_relevance=float(os.getenv("PREVIRAL_MIN_RELEVANCE", "7.0")),
            max_previral_picks=int(os.getenv("MAX_PREVIRAL_PICKS", "3")),
            previral_cooldown_hours=int(os.getenv("PREVIRAL_COOLDOWN_HOURS", "72")),
            previral_min_quant_score=float(os.getenv("PREVIRAL_MIN_QUANT_SCORE", "48.0")),
            previral_min_llm_score=float(os.getenv("PREVIRAL_MIN_LLM_SCORE", "72.0")),
            previral_llm_blend_weight=float(
                os.getenv("PREVIRAL_LLM_BLEND_WEIGHT", str(DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT))
            ),
            previral_min_blended_score=float(os.getenv("PREVIRAL_MIN_BLENDED_SCORE", "65.0")),
            previral_cohort_z_min=float(os.getenv("PREVIRAL_COHORT_Z_MIN", "1.0")),
            previral_daily_pacing_target=int(
                os.getenv("PREVIRAL_DAILY_PACING_TARGET", str(DEFAULT_PREVIRAL_DAILY_PACING_TARGET))
            ),
            previral_dense_convergence_threshold=pv_conv_thresh,
            convergence_lookback_hours=int(os.getenv("CONVERGENCE_LOOKBACK_HOURS", "48")),
            convergence_min_relevance=float(os.getenv("CONVERGENCE_MIN_RELEVANCE", "7.5")),
            convergence_min_publishers=int(os.getenv("CONVERGENCE_MIN_PUBLISHERS", "2")),
            max_specialist_convergence=int(os.getenv("MAX_SPECIALIST_CONVERGENCE", "5")),
            convergence_cooldown_hours=int(os.getenv("CONVERGENCE_COOLDOWN_HOURS", "48")),
            max_llm_trend_analyses=int(os.getenv("MAX_LLM_TREND_ANALYSES", "8")),
            max_llm_match_verifications=int(os.getenv("MAX_LLM_MATCH_VERIFICATIONS", "15")),
            full_digest_interval_hours=float(
                os.getenv("FULL_DIGEST_INTERVAL_HOURS", str(DEFAULT_FULL_DIGEST_INTERVAL_HOURS))
            ),
            telegram_delta_updates=tg_delta,
            llm_client=llm_client,
            embedding_engine=embedder,
            auto_detect_single_db=auto_detect,
            trigger_reason=reason,
        )

    if not daemon_enabled:
        _execute("manual_once")
        touch_heartbeat(hb_file)
        return

    watcher = MultiDBStateWatcher(
        db_configs=db_configs,
        state_store=StateStore(state_db),
        auto_detect_single_db=auto_detect,
    )
    db_watch_enabled = os.getenv("DB_WATCH_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    run_autonomous_daemon(
        pipeline_callback=_execute,
        watcher=watcher,
        schedule_interval_minutes=int(os.getenv("SCHEDULE_INTERVAL_MINUTES", "10")),
        db_watch_poll_seconds=int(os.getenv("DB_WATCH_POLL_SECONDS", "15")),
        db_watch_enabled=db_watch_enabled,
        heartbeat_path=hb_file,
    )


if __name__ == "__main__":
    main()
