"""Unit tests for strict fail-closed 72h freshness enforcement and the X-native Track 2B pre-viral engine."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from src.db_bridge import load_bot_db_items
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, SourceDBConfig
from src.previral_x import select_previral_standalone_picks
from src.state_store import StateStore
from src.time_utils import parse_timestamp_utc, resolve_item_freshness_utc


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_item(
    item_id: int,
    *,
    bot_name: str = "ai_hardware",
    url: str = "",
    title: str = "",
    source: str = "Semiconductor Engineering",
    source_type: str = "specialist_rss",
    published_at: str = "",
    created_at: str = "",
    domain: str = "Advanced Packaging",
    bottleneck: str = "",
    specific_tech: str = "",
    relevance: float = 9.0,
    why: str = "",
    thesis: str = "",
) -> BotDBItem:
    return BotDBItem(
        bot_name=bot_name,
        item_id=item_id,
        composite_id=f"{bot_name}:{item_id}",
        url=url or f"https://example.com/item-{bot_name}-{item_id}",
        title=title,
        source=source,
        source_type=source_type,
        published_at=published_at,
        created_at=created_at,
        domain=domain,
        bottleneck_addressed=bottleneck,
        specific_tech=specific_tech,
        relevance_score=relevance,
        why_it_matters=why,
        thesis=thesis,
        raw_summary="",
    )


def test_timestamp_parser_and_strict_fail_closed_72h_freshness_gate() -> None:
    """RFC 2822 RSS dates, unparseable dates, and old URLs stamped with utc_now() must NEVER leak past 72h."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat()

    # 1. Parses RFC 2822 RSS pubDate, scraped human dates, and Unix timestamps
    rfc_old = parse_timestamp_utc("Mon, 14 Oct 2024 12:00:00 GMT")
    assert rfc_old is not None and rfc_old.year == 2024 and rfc_old.month == 10
    web_old = parse_timestamp_utc("October 14, 2024")
    assert web_old is not None and web_old.year == 2024
    unix_dt = parse_timestamp_utc(str(int((now - timedelta(hours=5)).timestamp())))
    assert unix_dt is not None and abs((now - unix_dt).total_seconds() - 18000) < 2

    # 2. Old RFC 2822 RSS published_at is REJECTED even when created_at is 1 hour ago
    ok, _, _, reason = resolve_item_freshness_utc(
        published_at="Mon, 14 Oct 2024 12:00:00 GMT",
        created_at=(now - timedelta(hours=1)).isoformat(),
        url="https://semiengineering.com/old-rss-story",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "published_older_than_window"

    # 3. Unparseable published_at FAILS CLOSED (previously slipped through as None!)
    ok, _, _, reason = resolve_item_freshness_utc(
        published_at="Last Spring (circa Q1)",
        created_at=now_iso,
        url="https://example.com/garbage-date",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "unparseable_published_at"

    # 4. Missing both published_at and created_at FAILS CLOSED
    ok, _, _, reason = resolve_item_freshness_utc(
        published_at="",
        created_at="",
        url="https://example.com/no-dates",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "missing_timestamp"

    # 5. Scraped webpage stamped with utc_now() whose URL encodes an old date is REJECTED
    ok, _, _, reason = resolve_item_freshness_utc(
        published_at=now_iso,
        created_at=now_iso,
        url="https://example.com/2024/03/15/legacy-packaging-post",
        source_type="scraped_web",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "url_date_stale"

    # 6. Old arXiv paper ID (2305.12345 = May 2023) stamped with today's timestamp is REJECTED
    ok, _, _, reason = resolve_item_freshness_utc(
        published_at=now_iso,
        created_at=now_iso,
        url="https://arxiv.org/abs/2305.12345",
        source_type="research",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "url_date_stale"

    # 7. Fresh RFC 2822 item (10h ago) PASSES with exact age
    fresh_rfc = (now - timedelta(hours=10)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    ok, dt, age_h, reason = resolve_item_freshness_utc(
        published_at=fresh_rfc,
        created_at=now_iso,
        url="https://semiengineering.com/2026/12/04/fresh-cowos-update",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is True
    assert reason == "ok"
    assert dt is not None and age_h is not None and 9.5 <= age_h <= 10.5


def test_db_bridge_filters_old_rfc2822_rows_and_preserves_created_at(tmp_path) -> None:
    """load_bot_db_items must drop old RFC 2822 RSS rows instead of letting them bypass lookback."""
    db_path = str(tmp_path / "rss_dates.db")
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT, title TEXT, source TEXT, source_type TEXT,
            published_at TEXT, category TEXT, hardware_domain TEXT,
            bottleneck_addressed TEXT, specific_tech TEXT, relevance_score REAL,
            why_it_matters TEXT, ai_revolution_thesis TEXT, raw_summary TEXT, created_at TEXT
        )
        """
    )
    now = datetime.now(timezone.utc)
    fresh_rfc = (now - timedelta(hours=4)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    conn.executemany(
        """
        INSERT INTO items (
            url, title, source, source_type, published_at, category, hardware_domain,
            bottleneck_addressed, specific_tech, relevance_score, why_it_matters,
            ai_revolution_thesis, raw_summary, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "https://semiengineering.com/old-rfc-2024",
                "Old 2024 RFC2822 Article",
                "Semiconductor Engineering",
                "rss",
                "Mon, 14 Oct 2024 12:00:00 GMT",
                "packaging",
                "Advanced Packaging",
                "Old bottleneck",
                "Old tech",
                9.5,
                "Old insight",
                "Old thesis",
                "",
                now.isoformat(),
            ),
            (
                "https://semiengineering.com/fresh-rfc-today",
                "Fresh 2026 RFC2822 Article",
                "Semiconductor Engineering",
                "rss",
                fresh_rfc,
                "packaging",
                "Advanced Packaging",
                "Fresh CoWoS-L warpage cliff",
                "TSMC CoWoS-L",
                9.2,
                "Fresh insight",
                "Fresh thesis",
                "",
                now.isoformat(),
            ),
        ],
    )
    conn.commit()
    conn.close()

    items, status = load_bot_db_items(
        SourceDBConfig("ai_hardware", db_path),
        lookback_hours=336,
        min_relevance=7.0,
    )
    assert status == "ok"
    assert len(items) == 1
    assert items[0].url == "https://semiengineering.com/fresh-rfc-today"
    assert items[0].created_at != ""


def test_x_previral_ranks_hard_metric_bottleneck_above_pr_fluff_and_rejects_stale() -> None:
    """X Heavy-Ranker model must favor high-polarity/metric/cashtag alpha over PR fluff and drop stale rows."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    h4 = (now - timedelta(hours=4)).isoformat()
    h6 = (now - timedelta(hours=6)).isoformat()

    items = [
        # Stale RFC 2822 item with very high DB relevance (must be dropped completely)
        _make_item(
            1,
            url="https://semiengineering.com/stale-2024",
            title="TSMC CoWoS-L Yield Drops 42% in Legacy 2024 Study",
            published_at="Tue, 01 Oct 2024 08:00:00 GMT",
            created_at=h4,
            bottleneck="CoWoS-L yield cliff",
            specific_tech="TSMC CoWoS-L",
            relevance=9.9,
            why="Massive 42% yield drop.",
        ),
        # Fresh corporate PR fluff (same high DB relevance, should score far lower)
        _make_item(
            2,
            url="https://techcrunch.com/2026/12/04/vendor-announces-partnership",
            title="Startup Announces Strategic Partnership and Upcoming Webinar at AI Summit",
            source="TechCrunch",
            source_type="rss",
            published_at=h4,
            created_at=h4,
            bottleneck="Ecosystem collaboration",
            specific_tech="Enterprise AI platform",
            relevance=9.1,
            why="Company joins board and sponsors fireside chat.",
        ),
        # Fresh primary research/trade breakthrough with hard numbers + polarity + cashtags
        _make_item(
            3,
            url="https://arxiv.org/abs/2612.01024",
            title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts NVIDIA Blackwell Yield by 18%",
            source="arXiv / cs.AR",
            source_type="research",
            published_at=h6,
            created_at=h4,
            bottleneck="3.5x reticle thermomechanical warpage yield ceiling on CoWoS-L interposers",
            specific_tech="TSMC CoWoS-L glass-core substrate vs silicon interposer",
            relevance=9.0,
            why="Benchmark ablation shows warpage cuts packaging yield 18% and shifts margin leverage.",
            thesis="Packaging yield, not wafer starts, caps $NVDA and $TSM 2027 accelerator shipments.",
        ),
    ]

    picks = select_previral_standalone_picks(
        db_items=items,
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=3,
        now_utc=now,
    )

    urls = [p["url"] for p in picks]
    assert "https://semiengineering.com/stale-2024" not in urls
    assert picks[0]["url"] == "https://arxiv.org/abs/2612.01024"
    assert "$TSM" in picks[0]["target_cashtags"]
    assert "$NVDA" in picks[0]["target_cashtags"]
    assert picks[0]["published_age_hours"] == 6.0
    assert picks[0]["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0
    # PR fluff should either be filtered out or rank well below the breakthrough
    if len(picks) > 1:
        assert picks[0]["quant_previral_score"] - picks[1]["quant_previral_score"] >= 25.0


def test_previral_convergence_novelty_and_cooldown_rotation(tmp_path) -> None:
    """Cross-bot convergence + novelty boost pre-viral score, and cooldown rotates surfaced picks."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    h3 = (now - timedelta(hours=3)).isoformat()
    h5 = (now - timedelta(hours=5)).isoformat()
    old_5d = (now - timedelta(days=5)).isoformat()

    # Older (>72h) archive item establishing prior coverage on Topic A
    archive_repeated = _make_item(
        100,
        bot_name="ai_hardware",
        url="https://semiengineering.com/old-hbm3e-thermal",
        title="HBM3e Thermal Dissipation Stacking Limit Study",
        published_at=old_5d,
        created_at=old_5d,
        bottleneck="HBM3e thermal dissipation limit",
        specific_tech="HBM3e 12-Hi DRAM stack",
        relevance=8.8,
    )

    # Fresh Topic B: Converged across TWO bots (<72h) and completely novel vs archive
    conv_hw = _make_item(
        10,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.02001",
        title="Optical Co-Packaged Silicon Photonics Switch Cuts Cluster Power 44% on NVIDIA NVLink",
        source="arXiv / physics.optics",
        source_type="research",
        published_at=h3,
        created_at=h3,
        bottleneck="Copper SerDes reach and optical interconnect power wall",
        specific_tech="Co-Packaged Optics silicon photonics switch",
        relevance=9.0,
        why="44% cluster power cut beats pluggable transceivers.",
    )
    conv_sw = _make_item(
        11,
        bot_name="ai_software_stack",
        url="https://github.com/org/cpo-nvlink-sim/releases/v1.0",
        title="Co-Packaged Optics Silicon Photonics Switch Benchmark on NVIDIA NVLink Clusters",
        source="GitHub Releases",
        source_type="github_release",
        published_at=h5,
        created_at=h5,
        bottleneck="Optical interconnect power wall and copper SerDes ceiling",
        specific_tech="Co-Packaged Optics silicon photonics switch",
        relevance=8.9,
        why="Open simulator reproduces 44% power drop on optical interconnects.",
    )

    # Fresh Topic C: Distinct fresh item (for testing cooldown rotation on run #2)
    second_fresh = _make_item(
        12,
        bot_name="frontier_deeptech",
        url="https://arxiv.org/abs/2612.02099",
        title="Solid-State Transformer Cuts 800V DC AI Datacenter Conversion Loss by 31%",
        source="arXiv / eess.SY",
        source_type="research",
        published_at=h5,
        created_at=h5,
        bottleneck="800V DC datacenter substation transformer copper loss ceiling",
        specific_tech="SiC Solid-State Transformer 800V DC",
        relevance=8.8,
        why="31% lower conversion loss replaces legacy iron-core transformers for $NVDA racks.",
    )

    store = StateStore(str(tmp_path / "previral_state.db"))
    all_items = [archive_repeated, conv_hw, conv_sw, second_fresh]

    # Run 1 (max_picks=1): converged optical CPO story wins with convergence_count >= 2
    picks_1 = select_previral_standalone_picks(
        db_items=all_items,
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=1,
        state_store=store,
        cooldown_hours=24,
        now_utc=now,
    )
    assert len(picks_1) == 1
    assert picks_1[0]["url"] == conv_hw.url
    assert picks_1[0]["convergence_count"] >= 2
    assert picks_1[0]["corpus_novelty"] >= 0.85

    # Run 2 (1 hour later, max_picks=1): conv_hw is now in 24h cooldown, so fresh unseen Topic C rotates in
    picks_2 = select_previral_standalone_picks(
        db_items=all_items,
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=1,
        state_store=store,
        cooldown_hours=24,
        now_utc=now + timedelta(hours=1),
    )
    assert len(picks_2) == 1
    assert picks_2[0]["url"] != conv_hw.url


def test_previral_llm_blending_and_x_native_fields() -> None:
    """LLM scoring receives quantitative context, blends 0.60*LLM + 0.40*Quant, and preserves X fields."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    h2 = (now - timedelta(hours=2)).isoformat()
    seen_prompt: list[str] = []

    class FakePreViralSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            seen_prompt.append(json["messages"][1]["content"])
            content = (
                '{"picks": [{"composite_id": "ai_software_stack:7", "x_virality_score": 90, '
                '"x_archetype": "benchmark_shock", "target_cashtags": ["$NVDA"], '
                '"recommended_format": "single_post_with_chart", '
                '"virality_drivers": ["38% FP4 latency cut", "Disaggregated KV-cache debate"], '
                '"x_hook": "FP4 FLOPS are not what caps MoE decode speed. SGLang disaggregated KV-cache just cut tail latency 38% on $NVDA.", '
                '"sniper_reply_angle": "SGLang disaggregated prefill-decode just benchmarked a 38% FP4 tail-latency cut.", '
                '"reply_prompt": "Does disaggregated serving obsolete monolithic GPU inference nodes?", '
                '"visual_idea": "Crop the p99 latency vs batch-size chart.", '
                '"first_30m_playbook": "Attach p99 chart with zero URL in root post; drop GitHub link in reply #1."}]}'
            )
            return _DummyResponse(200, {"choices": [{"message": {"content": content}}]})

    item = _make_item(
        7,
        bot_name="ai_software_stack",
        url="https://github.com/sgl-project/sglang/releases/v0.6",
        title="SGLang Disaggregated Prefill-Decode Cuts FP4 Latency 38% on NVIDIA Blackwell",
        source="GitHub Releases",
        source_type="github_release",
        published_at=h2,
        created_at=h2,
        domain="Inference Serving",
        bottleneck="Prefill-decode interference and KV-cache memory wall",
        specific_tech="SGLang FP4 disaggregated serving",
        relevance=9.3,
        why="38% lower FP4 tail latency on MoE inference.",
    )

    ext_trend = ExternalTrendCluster(
        cluster_id="ext_1",
        label="NVIDIA Blackwell inference cluster costs",
        signals=[
            ExternalSignal(
                signal_id="s1",
                platform="hacker_news",
                source_name="Hacker News",
                url="https://news.ycombinator.com/item?id=99",
                title="NVIDIA Blackwell inference cluster costs",
                summary="Debating GPU inference serving economics.",
                published_at_utc=h2,
                fetched_at_utc=now.isoformat(),
                score=200.0,
                comments=90.0,
                age_hours=2.0,
            )
        ],
        platforms=["hacker_news"],
        trend_score=82.0,
        top_terms=["nvidia", "blackwell", "inference", "cluster"],
    )

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=FakePreViralSession(),
        max_retries=1,
    )

    picks = select_previral_standalone_picks(
        db_items=[item],
        llm_client=llm,
        external_trends=[ext_trend],
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=3,
        now_utc=now,
    )
    assert len(picks) == 1
    p = picks[0]
    assert p["scoring_mode"] == "llm"
    assert p["x_virality_score"] == 90.0
    assert p["x_archetype"] == "benchmark_shock"
    assert "$NVDA" in p["target_cashtags"]
    assert p["recommended_format"] == "single_post_with_chart"
    assert "first_30m_playbook" in p and "reply #1" in p["first_30m_playbook"]
    assert abs(p["blended_previral_score"] - round(0.60 * 90.0 + 0.40 * p["quant_previral_score"], 1)) < 0.15
    assert "QuantX:" in seen_prompt[0] and "Age:" in seen_prompt[0]
