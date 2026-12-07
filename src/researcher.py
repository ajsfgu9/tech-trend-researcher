"""Main Tech Trend Researcher orchestrator (multi-DB + external trend discovery + Telegram delivery)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from src.autonomous_daemon import run_autonomous_daemon, touch_heartbeat
from src.db_bridge import MultiDBStateWatcher, load_all_bot_databases, parse_source_db_specs
from src.external_collectors import collect_all_external_signals
from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends, select_previral_standalone_picks
from src.models import CollectorStatus, ExternalSignal, SourceDBConfig
from src.similarity import EmbeddingEngine
from src.state_store import StateStore
from src.telegram_notifier import duplicate_output_to_telegram
from src.trend_detector import detect_external_trends

log = logging.getLogger("tech-trend-researcher")


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _render_dashboard_markdown(payload: dict[str, Any]) -> str:
    out1 = payload["output_1_external_trends"]
    out2 = payload["output_2_database_viral_matches"]
    health = payload["source_health"]

    lines = [
        "# Tech Trend Researcher — External Trends & Multi-DB Match Report",
        "",
        f"- **Generated (UTC)**: `{payload['generated_at_utc']}`",
        f"- **Trigger**: `{payload['trigger_reason']}`",
        f"- **LLM Chain**: `{payload['llm_chain']}`",
        f"- **Embedding Chain**: `{payload.get('embedding_chain', 'n/a')}`",
        "",
        "## Source Health",
        "",
        "| Layer | Source | Status | Items | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for st in health.get("external_collectors", []):
        lines.append(
            f"| External | `{st['collector']}` | `{st['status']}` | {st['items_collected']} | {st.get('detail') or '-'} |"
        )
    for name, info in (health.get("bot_databases") or {}).items():
        lines.append(
            f"| Bot DB | `{name}` | `{info['status']}` | {info['loaded_items']} | `{info['configured_path']}` |"
        )

    lines.extend(["", "## Output 1: Live External Trends", ""])
    if not out1:
        lines.append("_No live external trends detected in this window._")
    else:
        lines.extend(
            [
                "| Rank | Trend Score | Conf | Rate (/hr) | Velocity z | Platforms | Signals | Topic |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rank, tr in enumerate(out1, start=1):
            z_str = f"{tr['avg_velocity_z']:+.2f}" if tr.get("avg_velocity_z") is not None else "n/a"
            conf_val = tr.get("evidence_confidence")
            conf_str = f"{conf_val:.2f}" if isinstance(conf_val, (int, float)) else "-"
            plats = ", ".join(tr.get("platforms", []))
            lines.append(
                f"| **{rank:02d}** | **{tr['trend_score']:.1f}** | `{conf_str}` | {tr['max_engagement_rate_per_hour']:.1f} | "
                f"`{z_str}` | `{plats}` | {tr['signal_count']} | {tr['label'][:85]} |"
            )

    lines.extend(
        [
            "",
            "## Output 2A: Trend-Jacking Bot DB Matches (Utility + MMR Ranked)",
            "",
            f"- **Match Status**: **{out2['has_viral_db_matches']}**",
            f"- **Similarity Backend**: `{out2['similarity_backend']}`",
            f"- **Summary**: {out2['summary']}",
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
            mtype = str(m.get("match_type") or "direct").upper()
            corr = str(m.get("corroboration_type") or "cross_source")
            util = float(m.get("match_utility_score") or 0.0)
            lines.append(
                f"| `{m['bot_name']}` | `{m['db_item_id']}` | `{mtype}` | `{corr}` | [{m['title'][:48]}]({m['url']}) | "
                f"**{util:.1f}** | {m['combined_match_score']:.1f}% | `{ver}` | {m['matched_trend_label'][:44]} |"
            )

    previral = out2.get("previral_standalone_picks") or []
    lines.extend(
        [
            "",
            "## Output 2B: Pre-Viral Standalone X Picks (Strict <=72h First-Mover)",
            "",
        ]
    )
    if not previral:
        lines.append("_No fresh (<72h) standalone pre-viral DB picks met the score threshold in this window._")
    else:
        lines.extend(
            [
                "| Bot DB | ID | Age | X Score | Quant | Archetype | Cashtags | Title | Drivers |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for p in previral:
            age_val = p.get("published_age_hours")
            age_str = f"{age_val:.0f}h" if isinstance(age_val, (int, float)) else "-"
            q_val = p.get("quant_previral_score")
            q_str = f"{q_val:.1f}" if isinstance(q_val, (int, float)) else "-"
            arch = str(p.get("x_archetype") or "-")
            tags = " ".join(p.get("target_cashtags") or []) or "-"
            drivers = "; ".join(p.get("virality_drivers") or [])[:65]
            lines.append(
                f"| `{p['bot_name']}` | `{p['db_item_id']}` | `{age_str}` | **{p['x_virality_score']:.1f}** | "
                f"`{q_str}` | `{arch}` | `{tags}` | [{p['title'][:48]}]({p['url']}) | {drivers} |"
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
    cluster_similarity_threshold: float = 0.28,
    db_match_threshold: float = 0.18,
    dense_match_threshold: float = 0.58,
    min_db_relevance: float = 7.0,
    min_match_utility: float = 32.0,
    match_mmr_lambda: float = 0.72,
    max_track2a_matches: int = 15,
    previral_lookback_hours: int = 72,
    previral_min_relevance: float = 7.5,
    max_previral_picks: int = 3,
    previral_cooldown_hours: int = 24,
    max_llm_trend_analyses: int = 8,
    max_llm_match_verifications: int = 15,
    llm_client: DualLLMClient | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    external_signals_override: list[ExternalSignal] | None = None,
    auto_detect_single_db: bool = True,
    trigger_reason: str = "manual",
    telegram_session: Any | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute one full, strictly separated trend discovery and multi-DB matching cycle."""
    state_store = StateStore(state_db_path)
    llm = llm_client or DualLLMClient()
    embedder = embedding_engine or EmbeddingEngine(state_store=state_store)

    # Step 1: Strictly external live trend collection
    if external_signals_override is not None:
        external_signals = list(external_signals_override)
        collector_statuses = [
            CollectorStatus("override", True, "ok", len(external_signals), "Injected test/override signals")
        ]
    else:
        external_signals, collector_statuses = collect_all_external_signals(
            lookback_hours=external_lookback_hours
        )
    log.info("External collection complete: %d live signals.", len(external_signals))

    # Step 2: Read-only multi-DB load from all upstream bots
    db_items, db_health = load_all_bot_databases(
        configs=db_configs,
        lookback_hours=db_lookback_hours,
        min_relevance=min_db_relevance,
        auto_detect_single_db=auto_detect_single_db,
    )
    log.info(
        "Loaded %d classified DB items across %d bot database(s).",
        len(db_items),
        len(db_configs),
    )

    # Step 3: Output 1 — Strictly external UPGMA clustering & Empirical-Bayes platform-normalized ranking.
    # Retain a wider pool (match_top_n) for matching so domain-niche trends aren't truncated
    # by general HN frontpage stories before Track 2A runs.
    all_external_trends = detect_external_trends(
        signals=external_signals,
        state_store=state_store,
        embedding_engine=embedder,
        similarity_threshold=cluster_similarity_threshold,
        top_n=max(top_n, match_top_n),
    )
    display_trends = all_external_trends[:top_n]
    for cluster in display_trends[:max_llm_trend_analyses]:
        cluster.llm_analysis = llm.analyze_external_trend(cluster)

    # Step 4A: Track 2A — Utility-first, Information-Gain & incremental MMR cross-matching
    db_matches = match_db_items_to_external_trends(
        external_trends=all_external_trends,
        db_items=db_items,
        embedding_engine=embedder,
        llm_client=llm,
        match_threshold=db_match_threshold,
        dense_match_threshold=dense_match_threshold,
        max_llm_verifications=max_llm_match_verifications,
        max_matches=max_track2a_matches,
        min_match_utility=min_match_utility,
        mmr_lambda=match_mmr_lambda,
    )

    # Step 4B: Track 2B — X-native pre-viral engine on strictly fresh (<=72h) DB items
    matched_urls = {str(m.get("url") or "") for m in db_matches.get("matched_database_items", [])}
    previral_picks = select_previral_standalone_picks(
        db_items=db_items,
        exclude_urls=matched_urls,
        llm_client=llm,
        lookback_hours=previral_lookback_hours,
        min_relevance=previral_min_relevance,
        max_picks=max_previral_picks,
        external_trends=all_external_trends,
        embedding_engine=embedder,
        state_store=state_store,
        cooldown_hours=previral_cooldown_hours,
    )
    db_matches["previral_standalone_picks"] = previral_picks
    db_matches["previral_count"] = len(previral_picks)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trigger_reason": trigger_reason,
        "llm_chain": llm.active_label(),
        "embedding_chain": embedder.active_label(),
        "source_health": {
            "external_collectors": [st.to_dict() for st in collector_statuses],
            "bot_databases": db_health,
        },
        "output_1_external_trends": [t.to_dict() for t in display_trends],
        "output_2_database_viral_matches": db_matches,
    }
    dashboard_md = _render_dashboard_markdown(payload)

    for target_path in (output_json_path, dashboard_md_path):
        parent = os.path.dirname(os.path.abspath(target_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    with open(dashboard_md_path, "w", encoding="utf-8") as fh:
        fh.write(dashboard_md + "\n")

    duplicate_output_to_telegram(
        payload=payload,
        dashboard_md=dashboard_md,
        trigger_reason=trigger_reason,
        session=telegram_session,
    )

    state_store.prune_old_snapshots(retain_days=30)

    log.info(
        "Run complete (%s): Output 1 = %d external trend(s) (matched against %d); "
        "Output 2A = %s (%d match(es)); Output 2B = %d pre-viral pick(s).",
        trigger_reason,
        len(display_trends),
        len(all_external_trends),
        db_matches["has_viral_db_matches"],
        db_matches["matched_count"],
        len(previral_picks),
    )
    return payload, dashboard_md


def main() -> None:
    load_dotenv()
    _configure_logging()

    parser = argparse.ArgumentParser(
        description="Tech Trend Researcher — Multi-DB External Trend Matcher & Telegram Notifier"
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
    args = parser.parse_args()

    db_configs = parse_source_db_specs(
        specs_raw=os.getenv("SOURCE_DB_SPECS"),
        legacy_single_path=os.getenv("AI_HARDWARE_DB_PATH"),
    )
    state_db = os.getenv("STATE_DB_PATH", "./data/researcher_state.db")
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
        run_pipeline(
            db_configs=db_configs,
            state_db_path=state_db,
            output_json_path=out_json,
            dashboard_md_path=dash_md,
            external_lookback_hours=args.external_hours,
            db_lookback_hours=args.db_hours,
            top_n=args.top,
            match_top_n=int(os.getenv("MATCH_TOP_N_TRENDS", "60")),
            cluster_similarity_threshold=float(os.getenv("CLUSTER_SIMILARITY_THRESHOLD", "0.28")),
            db_match_threshold=float(os.getenv("DB_MATCH_THRESHOLD", "0.18")),
            dense_match_threshold=float(os.getenv("DENSE_MATCH_THRESHOLD", "0.58")),
            min_db_relevance=float(os.getenv("MIN_DB_RELEVANCE_SCORE", "7.0")),
            min_match_utility=float(os.getenv("MIN_MATCH_UTILITY", "32.0")),
            match_mmr_lambda=float(os.getenv("MATCH_MMR_LAMBDA", "0.72")),
            max_track2a_matches=int(os.getenv("MAX_TRACK2A_MATCHES", "15")),
            previral_lookback_hours=int(os.getenv("PREVIRAL_LOOKBACK_HOURS", "72")),
            previral_min_relevance=float(os.getenv("PREVIRAL_MIN_RELEVANCE", "7.5")),
            max_previral_picks=int(os.getenv("MAX_PREVIRAL_PICKS", "3")),
            previral_cooldown_hours=int(os.getenv("PREVIRAL_COOLDOWN_HOURS", "24")),
            max_llm_trend_analyses=int(os.getenv("MAX_LLM_TREND_ANALYSES", "8")),
            max_llm_match_verifications=int(os.getenv("MAX_LLM_MATCH_VERIFICATIONS", "15")),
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
    run_autonomous_daemon(
        pipeline_callback=_execute,
        watcher=watcher,
        schedule_interval_minutes=int(os.getenv("SCHEDULE_INTERVAL_MINUTES", "30")),
        db_watch_poll_seconds=int(os.getenv("DB_WATCH_POLL_SECONDS", "15")),
        heartbeat_path=hb_file,
    )


if __name__ == "__main__":
    main()
