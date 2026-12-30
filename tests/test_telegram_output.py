"""Unit tests for compact discovery & pre-viral X Telegram digest formatting."""

from __future__ import annotations

from src.telegram_notifier import format_telegram_report_html


def test_telegram_report_omits_bulky_x_copy_and_cashtags_and_keeps_brief_overview() -> None:
    payload = {
        "generated_at_utc": "2026-12-08T00:00:00+00:00",
        "source_health": {
            "external_collectors": [
                {"collector": "hacker_news", "enabled": True, "status": "ok", "items_collected": 25},
            ],
            "bot_databases": {
                "ai_hardware": {"status": "ok", "loaded_items": 10},
            },
        },
        "output_1_external_trends": [
            {
                "label": "TSMC CoWoS packaging capacity bottlenecks for 2027 AI accelerators",
                "trend_score": 82.5,
                "evidence_confidence": 0.91,
                "max_engagement_rate_per_hour": 45.2,
                "avg_velocity_z": 1.85,
                "platforms": ["hacker_news", "github"],
                "signal_count": 3,
                "sources": [{"url": "https://news.ycombinator.com/item?id=77701"}],
                "llm_analysis": {
                    "summary": "Foundry engineers and analysts are debating 3.5x reticle interposer warpage limits across 2027 AI GPU packaging lines and substrate yield ceilings."
                },
            }
        ],
        "output_2_database_viral_matches": {
            "has_viral_db_matches": "YES",
            "summary": "YES — 1 database item matched active external trends.",
            "matched_database_items": [
                {
                    "bot_name": "ai_hardware",
                    "db_item_id": 1,
                    "title": "Thermomechanical Warpage in 3.5x Reticle TSMC CoWoS-L Interposers",
                    "url": "https://semiengineering.com/cowos-warpage-2026",
                    "match_type": "direct",
                    "corroboration_type": "cross_source",
                    "match_utility_score": 68.4,
                    "combined_match_score": 74.2,
                    "db_relevance_score": 9.1,
                    "matched_trend_label": "TSMC CoWoS packaging capacity bottlenecks for 2027 AI accelerators",
                    "why_it_matters": "Interposer warpage limits AI accelerator packaging yields above 3.5x reticle.",
                    "bottleneck_addressed": "CoWoS-L interposer warpage and packaging yield ceiling",
                    "llm_rationale": "3.5x reticle warpage directly caps CoWoS-L yield.",
                    "llm_x_hook": "Everyone models 2027 GPU supply on wafer starts. Wrong bottleneck.",
                    "llm_sniper_reply": "FEA shows warpage above 3.5x reticle is the actual yield cliff.",
                    "llm_visual_idea": "Native 3-row spec table comparing warpage vs reticle size.",
                }
            ],
            "previral_standalone_picks": [
                {
                    "bot_name": "ai_hardware",
                    "db_item_id": 10,
                    "title": "ASML High-NA EUV Stochastic Mask Defects Cut 1.4nm Yield 22%",
                    "url": "https://semiengineering.com/asml-high-na-mask-defect-2026",
                    "x_virality_score": 90.0,
                    "quant_previral_score": 76.5,
                    "published_age_hours": 5.0,
                    "scoring_mode": "llm",
                    "x_archetype": "supply_chain_alpha",
                    "target_cashtags": ["$ASML", "$TSM"],
                    "recommended_format": "single_post_with_chart",
                    "bottleneck_addressed": "High-NA EUV stochastic defect ceiling at 1.4nm pitch",
                    "specific_tech": "ASML EXE:5000 High-NA EUV",
                    "virality_drivers": ["22% 1.4nm yield hit", "High-NA pellicle debate"],
                    "x_hook": "$ASML High-NA EUV stochastic mask defects just showed a 22% yield cliff.",
                    "sniper_reply_angle": "The real High-NA bottleneck is the 14% pellicle transmission hit.",
                    "visual_idea": "Crop defect-density vs NA curve + 3-row spec table.",
                    "first_30m_playbook": "Post cropped yield curve with zero root URL; put link in reply #1.",
                }
            ],
        },
    }

    rendered = format_telegram_report_html(payload, trigger_reason="test")

    # Section headers reflect discovery + pre-viral X qualification
    assert "PART 1: LIVE EXTERNAL TRENDS" in rendered
    assert "PART 2A: LIVE TREND × BOT DB MATCHES" in rendered
    assert "PART 2B: PRE-VIRAL X PICKS" in rendered

    # Bulky tweet-drafting / playbook fields and cashtags stripped
    for forbidden in (
        "• Link:",
        "• X Hook:",
        "• Sniper Reply:",
        "• Visual:",
        "• 30m Playbook:",
        "Archetype:",
        "Format:",
        "Mode:",
        "$ASML",
        "$TSM",
        "Everyone models 2027 GPU supply",
        "FEA shows warpage above 3.5x",
        "Native 3-row spec table",
        "Post cropped yield curve",
    ):
        assert forbidden not in rendered

    # Compact metrics and brief item overviews retained
    assert "Utility: <code>68.4</code>" in rendered
    assert "Match: <code>74.2%</code>" in rendered
    assert "Interposer warpage limits AI accelerator packaging yields above 3.5x reticle." in rendered
    assert "X Score: <code>90.0</code> (Quant: <code>76.5</code>) | <code>5h</code>" in rendered
    assert "High-NA EUV stochastic defect ceiling at 1.4nm pitch" in rendered
    assert "• Platforms:" not in rendered


def test_telegram_report_overview_fallback_and_html_escaping() -> None:
    payload = {
        "generated_at_utc": "2026-12-08T00:00:00+00:00",
        "source_health": {},
        "output_1_external_trends": [],
        "output_2_database_viral_matches": {
            "has_viral_db_matches": "NO",
            "summary": "NO",
            "matched_database_items": [],
            "previral_standalone_picks": [
                {
                    "bot_name": "ai_software_stack",
                    "db_item_id": 4,
                    "title": "FP4 <Kernel> & KV-Cache Engine",
                    "url": "https://example.com/fp4",
                    "x_virality_score": 84.0,
                    "virality_drivers": ["38% latency cut", "Disaggregated serving"],
                }
            ],
        },
    }

    rendered = format_telegram_report_html(payload, trigger_reason="manual")

    assert "FP4 &lt;Kernel&gt; &amp; KV-Cache Engine" in rendered
    assert "38% latency cut, Disaggregated serving" in rendered
