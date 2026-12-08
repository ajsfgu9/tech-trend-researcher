"""Unit tests for Track 2B strict fail-closed 72h freshness and Tech Breakthrough × X Phoenix engine."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from src.db_bridge import load_bot_db_items
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, SourceDBConfig
from src.previral_x import _extract_entities_and_cashtags, select_previral_standalone_picks
from src.state_store import StateStore
from src.time_utils import (
    extract_url_date_upper_bound_utc,
    parse_timestamp_utc,
    resolve_item_freshness_utc,
)


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_item(
    idx: int,
    *,
    bot_name: str = "ai_hardware",
    title: str = "TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Yield 18%",
    url: str | None = None,
    source: str = "Semiconductor Engineering",
    source_type: str = "specialist_rss",
    published_at: str = "",
    created_at: str = "",
    domain: str = "Advanced Packaging",
    bottleneck: str = "CoWoS-L interposer warpage and substrate yield ceiling",
    tech: str = "TSMC CoWoS-L 3.5x reticle interposer",
    rel: float = 9.0,
    why: str = "Interposer warpage caps 2027 NVIDIA Blackwell/Rubin GPU packaging yields by 18%.",
    thesis: str = "Packaging yield rather than lithography is the binding margin constraint.",
) -> BotDBItem:
    return BotDBItem(
        bot_name=bot_name,
        item_id=idx,
        composite_id=f"{bot_name}:{idx}",
        url=url or f"https://semiengineering.com/item-{idx}",
        title=title,
        source=source,
        source_type=source_type,
        published_at=published_at,
        created_at=created_at,
        domain=domain,
        bottleneck_addressed=bottleneck,
        specific_tech=tech,
        relevance_score=rel,
        why_it_matters=why,
        thesis=thesis,
        raw_summary=why,
    )


def test_parse_timestamp_utc_handles_rfc2822_iso_scraped_and_unix() -> None:
    """Heterogeneous RSS/web/arXiv timestamps must all parse accurately to UTC."""
    dt_rss = parse_timestamp_utc("Mon, 14 Oct 2024 12:00:00 GMT")
    assert dt_rss == datetime(2024, 10, 14, 12, 0, 0, tzinfo=timezone.utc)

    dt_rss_offset = parse_timestamp_utc("Wed, 02 Dec 2026 10:00:00 -0500")
    assert dt_rss_offset == datetime(2026, 12, 2, 15, 0, 0, tzinfo=timezone.utc)

    dt_iso = parse_timestamp_utc("2026-12-03T18:25:52Z")
    assert dt_iso == datetime(2026, 12, 3, 18, 25, 52, tzinfo=timezone.utc)

    dt_human = parse_timestamp_utc("November 3rd, 2025")
    assert dt_human == datetime(2025, 11, 3, 0, 0, 0, tzinfo=timezone.utc)

    dt_dmy = parse_timestamp_utc("14 Oct 2024")
    assert dt_dmy == datetime(2024, 10, 14, 0, 0, 0, tzinfo=timezone.utc)

    dt_epoch = parse_timestamp_utc("1733270400")
    assert dt_epoch == datetime(2024, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_timestamp_utc("1733270400000") == dt_epoch

    assert parse_timestamp_utc("") is None
    assert parse_timestamp_utc("N/A") is None
    assert parse_timestamp_utc("unknown") is None


def test_strict_72h_gate_rejects_old_rfc2822_unparseable_and_stale_url_dates() -> None:
    """Track 2B must fail CLOSED on old RSS dates, unparseable strings, and backfilled scraped URLs."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_iso = (now - timedelta(hours=8)).isoformat()
    old_rfc2822 = "Mon, 14 Oct 2024 12:00:00 GMT"
    old_iso_80h = (now - timedelta(hours=80)).isoformat()

    ok, _, _, reason = resolve_item_freshness_utc(
        published_at=old_rfc2822,
        created_at=fresh_iso,
        url="https://example.com/rss-story",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok is False
    assert reason == "published_older_than_window"

    ok2, _, _, reason2 = resolve_item_freshness_utc(
        published_at="3 weeks ago",
        created_at=fresh_iso,
        url="https://example.com/weird-date",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok2 is False
    assert reason2 == "unparseable_published_at"

    ok3, _, _, reason3 = resolve_item_freshness_utc(
        published_at="",
        created_at="",
        url="https://example.com/no-date",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok3 is False
    assert reason3 == "missing_timestamp"

    ok4, _, _, reason4 = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://semianalysis.com/2024/05/12/old-cowos-report/",
        source_type="scraped_web",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok4 is False
    assert reason4 == "url_date_stale"

    assert extract_url_date_upper_bound_utc("https://arxiv.org/abs/2403.09999") == datetime(
        2024, 3, 31, 23, 59, 59, tzinfo=timezone.utc
    )
    ok5, _, _, reason5 = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://arxiv.org/abs/2403.09999",
        source_type="research",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok5 is False
    assert reason5 == "url_date_stale"

    ok6, _, _, reason6 = resolve_item_freshness_utc(
        published_at=old_iso_80h,
        created_at=fresh_iso,
        url="https://example.com/80h-old",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok6 is False
    assert reason6 == "published_older_than_window"

    fresh_rfc2822 = "Fri, 04 Dec 2026 06:00:00 GMT"
    ok7, eff_dt, age_h, reason7 = resolve_item_freshness_utc(
        published_at=fresh_rfc2822,
        created_at=fresh_iso,
        url="https://arxiv.org/abs/2612.01234",
        source_type="research",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok7 is True
    assert reason7 == "ok"
    assert eff_dt == datetime(2026, 12, 4, 6, 0, 0, tzinfo=timezone.utc)
    assert age_h == 6.0


def test_db_bridge_filters_old_rfc2822_rows_and_preserves_created_at(tmp_path) -> None:
    """db_bridge must filter out stale RFC 2822 rows instead of letting them bypass DB lookback."""
    db_path = str(tmp_path / "rss_dates.db")
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT UNIQUE,
            title TEXT,
            source TEXT,
            source_type TEXT,
            published_at TEXT,
            category TEXT,
            hardware_domain TEXT,
            bottleneck_addressed TEXT,
            specific_tech TEXT,
            relevance_score REAL,
            why_it_matters TEXT,
            ai_revolution_thesis TEXT,
            raw_summary TEXT,
            created_at TEXT
        )
        """
    )
    now = datetime.now(timezone.utc)
    fresh_rss = (now - timedelta(hours=5)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    old_rss = "Mon, 14 Oct 2024 12:00:00 GMT"
    now_iso = now.isoformat()
    conn.executemany(
        """
        INSERT INTO items (
            url, title, source, source_type, published_at, category,
            hardware_domain, bottleneck_addressed, specific_tech,
            relevance_score, why_it_matters, ai_revolution_thesis, raw_summary, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "https://example.com/old-rss",
                "Old 2024 RSS Article With Fresh Created_At",
                "RSS Feed",
                "rss",
                old_rss,
                "packaging",
                "Advanced Packaging",
                "Old bottleneck",
                "Old tech",
                9.5,
                "Stale story.",
                "Stale thesis.",
                "Summary.",
                now_iso,
            ),
            (
                "https://example.com/fresh-rss",
                "Fresh 2026 RSS Article",
                "RSS Feed",
                "rss",
                fresh_rss,
                "packaging",
                "Advanced Packaging",
                "CoWoS warpage",
                "TSMC CoWoS-L",
                9.1,
                "Fresh story.",
                "Fresh thesis.",
                "Summary.",
                now_iso,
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
    assert [it.url for it in items] == ["https://example.com/fresh-rss"]
    assert items[0].created_at == now_iso


def test_previral_x_ranks_high_polarity_metrics_and_convergence_over_pr_fluff() -> None:
    """Tech × X Phoenix scorer promotes primary technical bottlenecks with convergence and rejects PR fluff."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_4h = (now - timedelta(hours=4)).isoformat()
    fresh_6h = (now - timedelta(hours=6)).isoformat()
    old_10d = (now - timedelta(days=10)).isoformat()

    conv_hw = _make_item(
        1,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.00101",
        title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Blackwell Yield by 18%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_4h,
        created_at=fresh_4h,
        rel=9.2,
    )
    conv_sw = _make_item(
        2,
        bot_name="ai_software_stack",
        url="https://semiengineering.com/tsmc-cowos-l-warpage-yield-2026",
        title="Packaging Yield Cliff: TSMC CoWoS-L Interposer Warpage Limits 3.5x Reticle Supply",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=fresh_6h,
        created_at=fresh_6h,
        rel=8.9,
    )
    pr_fluff = _make_item(
        3,
        bot_name="frontier_deeptech",
        url="https://techcrunch.com/nvidia-announces-partnership-webinar",
        title="NVIDIA Announces Strategic Partnership and Webinar Series for Enterprise Ecosystem",
        source="TechCrunch",
        source_type="rss",
        published_at=fresh_4h,
        created_at=fresh_4h,
        domain="Enterprise Partnerships",
        bottleneck="",
        tech="Enterprise Webinar",
        rel=8.5,
        why="Companies will host a fireside chat and panel discussion next quarter.",
        thesis="Ecosystem collaboration.",
    )
    stale_rss = _make_item(
        4,
        bot_name="ai_hardware",
        url="https://semiengineering.com/stale-2024-hbm",
        title="NVIDIA HBM4 Memory Bandwidth 2.4 TB/s Cuts Latency 40% vs HBM3e",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at="Mon, 14 Oct 2024 12:00:00 GMT",
        created_at=fresh_4h,
        rel=9.8,
    )
    archive_old = _make_item(
        5,
        bot_name="frontier_deeptech",
        url="https://example.com/old-smr-10d",
        title="Molten Salt Reactor Thermal Loop Stability Report",
        published_at=old_10d,
        created_at=old_10d,
        rel=8.8,
    )

    picks = select_previral_standalone_picks(
        db_items=[conv_hw, conv_sw, pr_fluff, stale_rss, archive_old],
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=3,
        now_utc=now,
    )

    picked_urls = [p["url"] for p in picks]
    assert "https://semiengineering.com/stale-2024-hbm" not in picked_urls
    assert "https://example.com/old-smr-10d" not in picked_urls
    assert "https://techcrunch.com/nvidia-announces-partnership-webinar" not in picked_urls
    assert len(picks) == 1
    top = picks[0]
    assert top["convergence_count"] == 2
    assert "$TSM" in top["target_cashtags"]
    assert "$NVDA" in top["target_cashtags"]
    assert top["published_age_hours"] == 4.0
    assert top["quant_previral_score"] >= 65.0
    assert top["x_signal_breakdown"]["convergence"] >= 5.0
    assert top["x_signal_breakdown"]["x_liquidity_bridge"] >= 7.0
    assert "Interposer warpage caps" in top["why_it_matters"]


def test_substance_gated_bridge_ranks_lab_breakthrough_above_ticker_corporate_fluff() -> None:
    """A foundational lab breakthrough with zero stock tickers must decisively outrank
    ticker-stuffed corporate commentary without hard technical evidence, while substantive
    tech tied to major X entities gets full X liquidity credit."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_24h = (now - timedelta(hours=24)).isoformat()
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    lab_breakthrough = _make_item(
        1,
        bot_name="frontier_deeptech",
        url="https://arxiv.org/abs/2612.04444",
        title="Fault-Tolerant Neutral Atom Logical Qubit Surface Code Reaches 0.08% Error Rate",
        source="arXiv / quant-ph",
        source_type="research",
        published_at=fresh_24h,
        created_at=fresh_24h,
        domain="Quantum Computing",
        bottleneck="Physical-to-logical qubit error correction threshold ceiling",
        tech="Transversal neutral-atom surface code decoder",
        rel=9.5,
        why="Experimental verification achieves 0.08% logical error per cycle across 48 qubits.",
        thesis="Breaks below the fault-tolerant error correction threshold.",
    )
    ticker_corporate = _make_item(
        2,
        bot_name="ai_hardware",
        url="https://techcrunch.com/nvidia-tsmc-amd-roadmap-recap",
        title="NVIDIA, TSMC, and AMD Discuss Annual Data Center Ecosystem Outlook",
        source="TechCrunch",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Industry News",
        bottleneck="",
        tech="Annual roadmap",
        rel=8.0,
        why="Executives shared commentary on enterprise AI adoption trends.",
        thesis="Hyperscaler infrastructure continues expanding.",
    )

    picks = select_previral_standalone_picks(
        db_items=[lab_breakthrough, ticker_corporate],
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=2,
        now_utc=now,
    )

    assert len(picks) >= 1
    assert picks[0]["url"] == "https://arxiv.org/abs/2612.04444"
    assert picks[0]["quant_previral_score"] >= 65.0
    assert "https://techcrunch.com/nvidia-tsmc-amd-roadmap-recap" not in [p["url"] for p in picks]


def test_previral_substance_gate_blocks_pr_fluff_dollars_and_allows_non_numeric_tech_releases() -> None:
    """PR fluff using generic verbs or dollar deals ('$50M strategic partnership', '$2B bond offering')
    must stay capped, while non-numeric technical releases with concrete empirical artifacts unlock
    full X bridge credit, and Track 2A exclusions match across arXiv URL variants."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    pr_dollar_fluff = _make_item(
        1,
        bot_name="ai_hardware",
        url="https://techcrunch.com/nvidia-tsmc-partnership-accelerate",
        title="NVIDIA and TSMC Announce $50M Strategic Partnership to Accelerate Enterprise AI for Record 10k Attendees",
        source="TechCrunch",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Industry News",
        bottleneck="",
        tech="Enterprise initiative",
        rel=8.2,
        why="Executives unveiled a novel first-ever collaboration that reduces friction and eliminates silos.",
        thesis="Ecosystem expansion.",
    )
    pure_finance_dollar = _make_item(
        2,
        bot_name="ai_hardware",
        url="https://reuters.com/nvidia-corporate-bond-offering",
        title="NVIDIA Raises $2B in Annual Corporate Bond Offering for Working Capital",
        source="Reuters",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Corporate Finance",
        bottleneck="",
        tech="Debt issuance",
        rel=8.0,
        why="Treasury team completed routine refinancing.",
        thesis="Balance sheet management.",
    )
    already_matched_pdf = _make_item(
        3,
        bot_name="ai_hardware",
        url="https://arxiv.org/pdf/2612.55555",
        title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Blackwell Yield 18%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.5,
    )
    non_numeric_release = _make_item(
        4,
        bot_name="ai_software_stack",
        url="https://github.com/org/blackwell-fp4-compiler/releases/v1.0",
        title="Open-Weight FP4 Quantization Kernel and Compiler Architecture for NVIDIA Blackwell",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Compilers & Kernels",
        bottleneck="Low-precision matrix instruction scheduling on tensor cores",
        tech="Open-source FP4 kernel compiler",
        rel=9.1,
        why="Publishes verified open-source codebase and roofline ablation for Blackwell tensor kernels.",
        thesis="Open compiler toolchains unlock custom FP4 serving stacks.",
    )

    picks = select_previral_standalone_picks(
        db_items=[pr_dollar_fluff, pure_finance_dollar, already_matched_pdf, non_numeric_release],
        exclude_urls={"https://arxiv.org/abs/2612.55555"},
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=3,
        now_utc=now,
    )

    assert len(picks) == 1
    p = picks[0]
    assert p["url"] == non_numeric_release.url
    assert p["x_signal_breakdown"]["x_liquidity_bridge"] >= 7.0
    assert p["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0
    assert p["quant_previral_score"] >= 55.0


def test_entity_cashtags_avoid_robotics_arm_amperage_and_meta_learning_false_positives() -> None:
    """Robotics 'arm', electrical '18A', 'meta-learning', and satellite 'constellation' must NOT
    emit false $ARM/$INTC/$META/$CEG cashtags, while true semiconductor/company mentions still match."""
    _, tags_humanoid = _extract_entities_and_cashtags(
        "learning natural humanoid locomotion and bimanual robotic arm manipulation with 18a peak actuator current"
    )
    assert "$ARM" not in tags_humanoid
    assert "$INTC" not in tags_humanoid

    _, tags_meta_sci = _extract_entities_and_cashtags(
        "meta-learning meta-analysis of optical metasurface satellite constellation routing"
    )
    assert "$META" not in tags_meta_sci
    assert "$CEG" not in tags_meta_sci

    _, tags_real_silicon = _extract_entities_and_cashtags(
        "arm neoverse server cpu cores challenge intel 18a and tsmc a16 nodes while meta trains llama on nvidia"
    )
    assert "$ARM" in tags_real_silicon
    assert "$INTC" in tags_real_silicon
    assert "$TSM" in tags_real_silicon
    assert "$META" in tags_real_silicon
    assert "$NVDA" in tags_real_silicon

    _, tags_arm_ctx = _extract_entities_and_cashtags(
        "custom arm cpu architecture cuts hyperscaler server power by 28%"
    )
    assert "$ARM" in tags_arm_ctx


def test_previral_cooldown_rotates_to_unseen_fresh_items_across_runs(tmp_path) -> None:
    """StateStore cooldown must rotate Track 2B to unseen fresh items on subsequent daemon runs."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()
    store = StateStore(str(tmp_path / "cooldown_state.db"))

    item_a = _make_item(
        1,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.00201",
        title="TSMC CoWoS-L 3.5x Reticle Warpage Cuts Blackwell Yield 18%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.4,
    )
    item_b = _make_item(
        2,
        bot_name="ai_software_stack",
        url="https://github.com/sgl-project/sglang/releases/v0.7",
        title="SGLang FP4 Disaggregated KV-Cache Engine Slashes MoE Latency 42% vs vLLM",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Inference Serving",
        bottleneck="KV-cache HBM bandwidth saturation and prefill-decode interference",
        tech="SGLang FP4 disaggregated serving",
        rel=9.1,
        why="Separating prefill and decode raises tokens/s per NVIDIA GPU by 42%.",
    )

    picks_run1 = select_previral_standalone_picks(
        db_items=[item_a, item_b],
        max_picks=1,
        state_store=store,
        cooldown_hours=24,
        now_utc=now,
    )
    assert len(picks_run1) == 1
    first_url = picks_run1[0]["url"]

    picks_run2 = select_previral_standalone_picks(
        db_items=[item_a, item_b],
        max_picks=1,
        state_store=store,
        cooldown_hours=24,
        now_utc=now + timedelta(minutes=30),
    )
    assert len(picks_run2) == 1
    assert picks_run2[0]["url"] != first_url


def test_previral_llm_receives_quant_telemetry_and_blends_score() -> None:
    """LLM Track 2B prompt receives full context + Tech × X Phoenix rubric, blends 60/40, and omits tweet copy."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_5h = (now - timedelta(hours=5)).isoformat()
    captured_prompts: list[str] = []

    item = _make_item(
        10,
        bot_name="ai_hardware",
        url="https://semiengineering.com/asml-high-na-mask-defect-2026",
        title="ASML High-NA EUV Stochastic Mask Defects Cut 1.4nm Yield 22%",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=fresh_5h,
        created_at=fresh_5h,
        bottleneck="High-NA EUV stochastic defect ceiling at 1.4nm pitch",
        tech="ASML EXE:5000 High-NA EUV",
        rel=9.3,
        why="Mask pellicle transmission drops 14% under 0.55 NA optics, forcing $ASML/$TSM capex trade-offs.",
    )

    ext_cluster = ExternalTrendCluster(
        cluster_id="ext_euv",
        label="ASML EUV lithography supply constraints for 2027 foundry ramp",
        signals=[
            ExternalSignal(
                signal_id="hn_1",
                platform="hacker_news",
                source_name="Hacker News",
                url="https://news.ycombinator.com/item?id=999",
                title="ASML EUV lithography supply constraints for 2027 foundry ramp",
                summary="Foundry capex debate on lithography equipment.",
                published_at_utc=fresh_5h,
                fetched_at_utc=now.isoformat(),
                score=220.0,
                comments=90.0,
                age_hours=5.0,
            )
        ],
        platforms=["hacker_news"],
        trend_score=82.0,
        top_terms=["asml", "euv", "lithography", "foundry"],
    )

    class FakeSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            captured_prompts.append(json["messages"][0]["content"] + "\n" + json["messages"][1]["content"])
            content = json_dumps_pick()
            return _DummyResponse(200, {"choices": [{"message": {"content": content}}]})

    def json_dumps_pick() -> str:
        return json.dumps(
            {
                "picks": [
                    {
                        "composite_id": "ai_hardware:10",
                        "x_virality_score": 90,
                        "target_cashtags": ["$ASML", "$TSM"],
                        "virality_drivers": ["22% 1.4nm yield hit", "High-NA pellicle limit"],
                    }
                ]
            }
        )

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=FakeSession(),
        max_retries=1,
    )

    picks = select_previral_standalone_picks(
        db_items=[item],
        llm_client=llm,
        external_trends=[ext_cluster],
        lookback_hours=72,
        min_relevance=7.5,
        max_picks=3,
        now_utc=now,
    )

    assert len(picks) == 1
    p = picks[0]
    assert p["scoring_mode"] == "llm"
    assert "$ASML" in p["target_cashtags"]
    assert "Mask pellicle transmission drops 14%" in p["why_it_matters"]
    assert p["blended_previral_score"] == round(0.60 * 90.0 + 0.40 * p["quant_previral_score"], 1)
    assert captured_prompts and "Age: 5.0h" in captured_prompts[0] and "$ASML" in captured_prompts[0]
    assert "Domain:" in captured_prompts[0] and "Thesis:" in captured_prompts[0]
    assert "Technological Breakthrough & Physical Impact" in captured_prompts[0]
    assert "Phoenix" in captured_prompts[0]
    for removed in ("x_hook", "sniper_reply_angle", "visual_idea", "first_30m_playbook", "x_archetype", "recommended_format"):
        assert removed not in captured_prompts[0]
        assert removed not in p
