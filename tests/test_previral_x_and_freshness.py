"""Unit tests for Track 2B strict fail-closed 72h freshness and Silence-by-Default Dense-Semantic Tech Breakthrough × X Phoenix engine."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from json import dumps  # the stubs' `json` argument hides the module
from typing import Any

import numpy as np

from src.db_bridge import load_bot_db_items
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, SourceDBConfig
from src.previral_x import (
    SEMANTIC_PROTOTYPE_INSTRUCT,
    _build_semantic_eval_text,
    _compute_semantic_margin_scale,
    _extract_entities_and_cashtags,
    _is_already_on_x_url,
    _is_automated_release_tag_url,
    _score_source_asymmetry,
    _url_dedup_key,
    select_previral_standalone_picks,
)
from src.similarity import EmbeddingEngine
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
    """Track 2B must fail CLOSED on old RSS dates, unparseable strings, and stale publisher URLs."""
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


def test_url_date_guards_catch_old_nature_doi_and_stale_digitimes_techmeme() -> None:
    """Nature DOI year (`s41586-024-...`), DIGITIMES `aYYYYMMDD`, and Techmeme `/YYMMDD/`
    URL dates must be extracted and enforced even when RSS/DB `published_at` is fresh."""
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    fresh_iso = (now - timedelta(hours=4)).isoformat()

    assert extract_url_date_upper_bound_utc(
        "https://www.nature.com/articles/s41586-024-07338-8"
    ) == datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    ok_nat, _, _, reason_nat = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://www.nature.com/articles/s41586-024-07338-8",
        source_type="rss",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_nat is False
    assert reason_nat == "url_date_stale"

    assert extract_url_date_upper_bound_utc(
        "https://www.digitimes.com/news/a20261202VL230/cpo-2027-manufacturing-optics-production.html"
    ) == datetime(2026, 12, 2, 23, 59, 59, tzinfo=timezone.utc)
    ok_dt, _, _, reason_dt = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://www.digitimes.com/news/a20261202VL230/cpo-2027-manufacturing-optics-production.html",
        source_type="specialist_rss",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_dt is False
    assert reason_dt == "url_date_stale"

    ok_dt_fresh, _, _, _ = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://www.digitimes.com/news/a20261207VL228/sk-hynix-hbm-tsmc-development-technology.html",
        source_type="specialist_rss",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_dt_fresh is True

    assert extract_url_date_upper_bound_utc("https://www.techmeme.com/261202/p13") == datetime(
        2026, 12, 2, 23, 59, 59, tzinfo=timezone.utc
    )
    ok_tm, _, _, reason_tm = resolve_item_freshness_utc(
        published_at=fresh_iso,
        created_at=fresh_iso,
        url="https://www.techmeme.com/261202/p13",
        source_type="rss",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_tm is False
    assert reason_tm == "url_date_stale"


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


def test_track2b_filters_automated_github_ci_tags_live_tweets_index_html_dups_and_partners_pr() -> None:
    """Automated GitHub CI/nightly/RC tags and live X/Twitter status URLs must be excluded,
    Techmeme must calibrate as an aggregator, `/index.html` variants must collapse,
    and `partners with` PR must be penalized."""
    assert _is_automated_release_tag_url("https://github.com/pytorch/pytorch/releases/tag/ciflow%2Fxpu%2F207464") is True
    assert _is_automated_release_tag_url("https://github.com/pytorch/pytorch/releases/tag/viable%2Fstrict%2F1796633409") is True
    assert _is_automated_release_tag_url("https://github.com/pytorch/pytorch/releases/tag/trunk%2F5956ee9f0ec") is True
    assert _is_automated_release_tag_url("https://github.com/ggml-org/llama.cpp/releases/tag/b13030") is True
    assert _is_automated_release_tag_url("https://github.com/vllm-project/vllm/releases/tag/v0.35.0rc2") is True
    assert _is_automated_release_tag_url("https://github.com/vllm-project/vllm/releases/tag/v0.35.0") is False
    assert _is_automated_release_tag_url("https://github.com/sgl-project/sglang/releases/tag/v0.7") is False

    assert _is_already_on_x_url("https://twitter.com/ethereumfndn/status/2129579712187949567") is True
    assert _is_already_on_x_url("https://x.com/redp314/status/2130027338125721705") is True
    assert _is_already_on_x_url("https://semiengineering.com/cowos-l") is False

    techmeme_item = _make_item(1, url="https://www.techmeme.com/261208/p17", source="Techmeme")
    assert _score_source_asymmetry(techmeme_item)[0] == 2.5

    assert _url_dedup_key("https://www.math.ias.edu/~bhatt/resolutions/") == _url_dedup_key(
        "https://www.math.ias.edu/~bhatt/resolutions/index.html"
    )

    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    ci_tag = _make_item(
        10,
        bot_name="ai_software_stack",
        url="https://github.com/pytorch/pytorch/releases/tag/viable%2Fstrict%2F1796806232",
        title="PyTorch Viable Strict CI Snapshot Cuts Kernel Overhead 25%",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.5,
    )
    llama_build = _make_item(
        11,
        bot_name="ai_software_stack",
        url="https://github.com/ggml-org/llama.cpp/releases/tag/b13077",
        title="llama.cpp b13077 Improves FP4 Quantization Throughput 30%",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.4,
    )
    live_tweet = _make_item(
        12,
        bot_name="ai_hardware",
        url="https://twitter.com/redp314/status/2130027338125721705",
        title="NVIDIA Blackwell NVLink Benchmark Thread Shows 40% Gain",
        source="Twitter",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.5,
    )
    partners_pr = _make_item(
        13,
        bot_name="ai_hardware",
        url="https://www.datacenterdynamics.com/en/news/terraflow-partners-with-nvidia-pilot/",
        title="TerraFlow Energy Partners With Dell and NVIDIA to Pilot Modular Flow Battery Power",
        source="Data Center Dynamics",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Data Center Power",
        bottleneck="",
        tech="Modular pilot",
        rel=8.2,
        why="Companies plan a commercial pilot for enterprise AI infrastructure.",
        thesis="Partner ecosystem expansion.",
    )
    real_milestone = _make_item(
        14,
        bot_name="ai_software_stack",
        url="https://github.com/vllm-project/vllm/releases/tag/v0.35.0",
        title="vLLM v0.35.0 Disaggregated FP4 KV-Cache Engine Cuts MoE Latency 38% on NVIDIA Blackwell",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Inference Serving",
        bottleneck="Prefill-decode HBM bandwidth saturation and KV-cache tail latency",
        tech="vLLM v0.35.0 disaggregated FP4 engine",
        rel=9.5,
        why="Verified benchmarks show 38% lower MoE latency and 2.1x tok/s on Blackwell.",
    )

    picks = select_previral_standalone_picks(
        db_items=[ci_tag, llama_build, live_tweet, partners_pr, real_milestone],
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.0,
        max_picks=3,
        now_utc=now,
    )
    assert [p["url"] for p in picks] == [real_milestone.url]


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
        "custom arm-based cpu architecture cuts hyperscaler server power by 28%"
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


def test_llm_empty_picks_never_falls_back_to_deterministic() -> None:
    """When the LLM succeeds and deliberately returns `{"picks": []}`, Track 2B MUST stay silent
    instead of falling back to deterministic scoring and forcing items out."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    item = _make_item(
        21,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.02101",
        title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Blackwell Yield 18%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        rel=9.3,
    )

    class SilentLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            return _DummyResponse(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=SilentLLMSession(),
        max_retries=1,
    )

    picks = select_previral_standalone_picks(
        db_items=[item],
        llm_client=llm,
        lookback_hours=72,
        max_picks=3,
        now_utc=now,
    )
    assert picks == []


def test_cooldown_never_backfills_already_surfaced_items_and_suppresses_topic_duplicates(tmp_path) -> None:
    """Once fresh items have been surfaced, recurring daemon cycles must return [] (NEVER backfill
    from cooldown_pool) and suppress near-duplicate follow-up articles on the same topic."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_2h = (now - timedelta(hours=2)).isoformat()
    store = StateStore(str(tmp_path / "no_backfill_state.db"))

    item_1 = _make_item(
        31,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.03101",
        title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Blackwell Yield 18%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_2h,
        created_at=fresh_2h,
        rel=9.4,
    )

    picks_1 = select_previral_standalone_picks(
        db_items=[item_1],
        llm_client=None,
        max_picks=3,
        state_store=store,
        cooldown_hours=72,
        now_utc=now,
    )
    assert len(picks_1) == 1
    assert picks_1[0]["url"] == item_1.url

    picks_2 = select_previral_standalone_picks(
        db_items=[item_1],
        llm_client=None,
        max_picks=3,
        state_store=store,
        cooldown_hours=72,
        now_utc=now + timedelta(minutes=30),
    )
    assert picks_2 == []

    topic_dup = _make_item(
        32,
        bot_name="ai_hardware",
        url="https://semiengineering.com/tsmc-cowos-l-warpage-followup",
        title="TSMC CoWoS-L 3.5x Reticle Interposer Warpage Cuts Blackwell Yield by 18%",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=(now + timedelta(minutes=45)).isoformat(),
        created_at=(now + timedelta(minutes=45)).isoformat(),
        rel=9.2,
    )
    picks_3 = select_previral_standalone_picks(
        db_items=[topic_dup],
        llm_client=None,
        max_picks=3,
        state_store=store,
        cooldown_hours=72,
        now_utc=now + timedelta(hours=1),
    )
    assert picks_3 == []


def test_evaluated_rejected_items_not_resubmitted_until_convergence_increases(tmp_path) -> None:
    """Items evaluated and rejected by the LLM must not be re-submitted on the next cycle
    unless new independent cross-source convergence arrives."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()
    store = StateStore(str(tmp_path / "eval_mem_state.db"))

    item_a = _make_item(
        41,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.04101",
        title="Glass Core Substrate Micro-Via Warpage Cuts 2.5D Interposer Loss 28%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        bottleneck="Glass core substrate micro-via thermomechanical cracking ceiling",
        tech="TGV glass-core substrate",
        rel=9.2,
        why="Experimental silicon test vehicles show 28% lower signal loss on NVIDIA/TSMC substrates.",
    )

    llm_calls = 0

    class RejectThenAcceptSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal llm_calls
            llm_calls += 1
            if llm_calls == 1:
                return _DummyResponse(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})
            payload = {
                "picks": [
                    {
                        "composite_id": "ai_hardware:41",
                        "x_virality_score": 88,
                        "target_cashtags": ["$TSM", "$NVDA"],
                        "virality_drivers": ["2-source convergence", "28% lower glass-core loss"],
                    }
                ]
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=RejectThenAcceptSession(),
        max_retries=1,
    )

    picks_1 = select_previral_standalone_picks(
        db_items=[item_a],
        llm_client=llm,
        max_picks=3,
        state_store=store,
        now_utc=now,
    )
    assert picks_1 == []
    assert llm_calls == 1

    picks_2 = select_previral_standalone_picks(
        db_items=[item_a],
        llm_client=llm,
        max_picks=3,
        state_store=store,
        now_utc=now + timedelta(minutes=30),
    )
    assert picks_2 == []
    assert llm_calls == 1

    corroborating = _make_item(
        42,
        bot_name="ai_software_stack",
        url="https://semiengineering.com/tgv-glass-core-warpage-loss-2026",
        title="Glass Core Substrate Micro-Via Warpage Cuts 2.5D Interposer Loss 28% in Foundry Tests",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=(now + timedelta(minutes=45)).isoformat(),
        created_at=(now + timedelta(minutes=45)).isoformat(),
        bottleneck="Glass core substrate micro-via thermomechanical cracking ceiling",
        tech="TGV glass-core substrate",
        rel=9.0,
        why="Foundry reliability data confirms 28% loss cut on TGV glass core substrates.",
    )
    picks_3 = select_previral_standalone_picks(
        db_items=[item_a, corroborating],
        llm_client=llm,
        max_picks=3,
        state_store=store,
        now_utc=now + timedelta(hours=1),
    )
    assert llm_calls == 2
    assert len(picks_3) == 1
    assert picks_3[0]["convergence_count"] == 2


def test_cohort_outlier_gate_and_routine_survey_dampener_stop_queue_draining() -> None:
    """In a cohort of >=8 distinct fresh items, routine academic surveys and mediocre baseline papers
    must fail the fixed-reference median+MAD outlier gate while a genuine outlier passes."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_10h = (now - timedelta(hours=10)).isoformat()

    distinct_routine_specs = [
        ("A Survey of Acoustic Phoneme Alignment in Speech Recognition", "Audio ASR", "Phoneme boundary labeling", "Hidden Markov alignment"),
        ("Literature Review of Collaborative Filtering for Retail Catalogs", "Recommender Systems", "Cold-start item ranking", "Matrix factorization review"),
        ("Position Paper on Static Type Checking in Spreadsheet Macros", "Programming Languages", "Formula lint diagnostics", "Spreadsheet macro types"),
        ("A Case Study of Pedestrian Crosswalk Signage Detection", "Traffic Vision", "Rainy crosswalk annotation", "Road sign detector"),
        ("Preliminary Study of Tabular Missing Value Imputation", "Tabular ML", "Imputation column bias", "Nearest neighbor imputer"),
        ("An Empirical Study of Markdown Document Layout Parsing", "Document OCR", "Nested bullet indentation", "Rule-based parser"),
        ("Comparative Study of Municipal Bus Timetable Forecasting", "Urban Transit", "Peak hour schedule drift", "Seasonal ARIMA model"),
        ("Tutorial on Federated Averaging Communication Logs", "Distributed Logs", "Client heartbeat logging", "Federated telemetry format"),
        ("Taxonomy of Pull Request Code Style Linting Policies", "Developer Tooling", "Whitespace formatting rules", "AST style checker"),
    ]
    routine_items = [
        _make_item(
            100 + i,
            bot_name="ai_software_stack",
            url=f"https://arxiv.org/abs/2612.09{i:03d}",
            title=title,
            source="arXiv / cs.CL",
            source_type="research",
            published_at=fresh_10h,
            created_at=fresh_10h,
            domain=domain,
            bottleneck=bottleneck,
            tech=tech,
            rel=8.1,
            why=f"Summarizes prior literature with 2% average variance on {domain.lower()}.",
            thesis=f"Documents standard taxonomy for {domain.lower()}.",
        )
        for i, (title, domain, bottleneck, tech) in enumerate(distinct_routine_specs)
    ]

    true_breakthrough = _make_item(
        200,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.09999",
        title="Co-Packaged Silicon Photonics Switch Cuts NVIDIA NVLink Power Wall 46% at 3.2 Tbps",
        source="arXiv / physics.optics",
        source_type="research",
        published_at=(now - timedelta(hours=2)).isoformat(),
        created_at=(now - timedelta(hours=2)).isoformat(),
        domain="Optical Interconnects",
        bottleneck="Copper SerDes reach and AI cluster optical interconnect power wall",
        tech="Monolithic silicon photonics co-packaged optics switch",
        rel=9.6,
        why="Tape-out silicon measurements verify 46% lower energy (1.1 pJ/bit) at 3.2 Tbps for $NVDA/$TSM.",
        thesis="Co-packaged optics breaks the multi-rack bandwidth and thermal wall.",
    )

    picks = select_previral_standalone_picks(
        db_items=routine_items + [true_breakthrough],
        llm_client=None,
        lookback_hours=72,
        min_relevance=7.0,
        max_picks=3,
        cohort_z_min=1.0,
        now_utc=now,
    )

    assert len(picks) == 1
    assert picks[0]["url"] == true_breakthrough.url
    assert picks[0]["cohort_z_score"] is not None and picks[0]["cohort_z_score"] >= 1.5
    assert picks[0]["x_signal_breakdown"]["routine_academic_penalty"] == 0.0


def test_no_daily_pacing_inflation_merit_only_qualification(tmp_path) -> None:
    """With Stage 8 daily pacing removed, prior 24h picks must NEVER artificially raise the
    LLM/blended conviction bars — every genuine breakthrough is judged purely on merit."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()
    store = StateStore(str(tmp_path / "merit_only_state.db"))

    store.record_previral_picks(
        [
            {
                "url": f"https://example.com/prior-pick-{i}",
                "composite_id": f"ai_hardware:{i}",
                "title": f"Unrelated historical breakthrough zeta{i}",
                "match_text": f"Unrelated historical breakthrough zeta{i}",
                "dedup_key": f"url:example.com/prior-pick-{i}",
                "convergence_count": 1,
            }
            for i in range(1, 6)
        ],
        surfaced_at_utc=(now - timedelta(hours=6)).isoformat(),
    )

    solid_kernel = _make_item(
        51,
        bot_name="ai_software_stack",
        url="https://github.com/org/triton-fp8-kernel/releases/v1.0",
        title="Triton FP8 Attention Kernel Cuts Latency 24% on NVIDIA H200",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Inference Kernels",
        bottleneck="Attention memory bandwidth latency on H200 GPUs",
        tech="Triton FP8 fused kernel",
        rel=8.9,
        why="Benchmarks verify 24% lower latency on long-context inference.",
    )
    mega_shockwave = _make_item(
        52,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.05200",
        title="TSMC CoWoS-L 3.5x Reticle Warpage Halves 2027 NVIDIA Rubin Packaging Yield by 50%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Advanced Packaging",
        bottleneck="3.5x reticle CoWoS-L thermomechanical warpage packaging yield cliff",
        tech="TSMC CoWoS-L 3.5x reticle silicon interposer",
        rel=9.8,
        why="Finite-element and wafer-lot ablation show a 50% yield cliff capping $NVDA/$TSM shipments.",
    )

    class MeritSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            payload = {
                "picks": [
                    {
                        "composite_id": "ai_software_stack:51",
                        "x_virality_score": 76,
                        "target_cashtags": ["$NVDA"],
                        "virality_drivers": ["24% latency cut"],
                    },
                    {
                        "composite_id": "ai_hardware:52",
                        "x_virality_score": 94,
                        "target_cashtags": ["$TSM", "$NVDA"],
                        "virality_drivers": ["50% Rubin packaging yield cliff"],
                    },
                ]
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=MeritSession(),
        max_retries=1,
    )

    picks = select_previral_standalone_picks(
        db_items=[solid_kernel, mega_shockwave],
        llm_client=llm,
        state_store=store,
        min_llm_score=72.0,
        min_blended_score=65.0,
        now_utc=now,
    )

    assert len(picks) == 2
    assert [p["composite_id"] for p in picks] == ["ai_hardware:52", "ai_software_stack:51"]
    assert all(p["selection_threshold_used"] == 65.0 for p in picks)


def test_dense_semantic_scoring_promotes_paraphrased_breakthrough_and_suppresses_semantic_pr_and_surveys(
    monkeypatch,
) -> None:
    """Dense contrastive semantic prototype scoring must:
    1) Admit & promote a rel=7.2 genuine breakthrough with zero regex mechanism words & zero tickers.
    2) Suppress paraphrased PR announcements and routine overviews that dodge lexical regexes.
    3) Shield a true breakthrough titled 'Revisiting ...' from false regex survey penalization.
    4) Default EmbeddingEngine to OpenRouter `qwen/qwen3-embedding-8b` at 1536 dimensions (env-isolated).
    5) Store `semantic_breakthrough_margin` as a top-level field outside `x_signal_breakdown`."""
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.delenv("OPENROUTER_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    default_eng = EmbeddingEngine(enable_embeddings=False)
    assert default_eng.dimensions == 1536
    assert default_eng.openrouter_model == "qwen/qwen3-embedding-8b"
    assert default_eng.primary == "openrouter"

    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    paraphrased_breakthrough = _make_item(
        71,
        bot_name="frontier_deeptech",
        url="https://arxiv.org/abs/2612.07101",
        title="Niobium-Titanium Resonant Cavity Extends Acoustic Phonon Storage 3.5x",
        source="arXiv / physics.app-ph",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Acoustic Transducers",
        bottleneck="Acoustic phonon energy dissipation inside superconducting resonators",
        tech="Niobium-titanium acoustic cavity",
        rel=7.2,
        why="Measured cavity lifetimes climb 3.5x in dilution fridge lab runs.",
        thesis="Long-lived acoustic resonators enable compact microwave quantum memory.",
    )
    paraphrased_pr = _make_item(
        72,
        bot_name="ai_hardware",
        url="https://techblog.example.com/acme-ecosystem-initiative",
        title="Acme Corp Unveils Multi-Year Enterprise Ecosystem Initiative With Global Leaders",
        source="Enterprise Tech Wire",
        source_type="rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Enterprise Strategy",
        bottleneck="",
        tech="Ecosystem program",
        rel=8.5,
        why="Executives discussed shared customer alignment for NVIDIA cloud deployments.",
        thesis="Broader enterprise outreach.",
    )
    paraphrased_survey = _make_item(
        73,
        bot_name="ai_software_stack",
        url="https://arxiv.org/abs/2612.07103",
        title="Mapping Five Years of Prior Methods in Graph Coloring Heuristics",
        source="arXiv / cs.DS",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Graph Algorithms",
        bottleneck="Cataloging historical heuristic families",
        tech="Historical graph catalog",
        rel=8.3,
        why="Organizes previously published papers into four conceptual buckets.",
        thesis="Reference summary for students.",
    )
    revisiting_breakthrough = _make_item(
        74,
        bot_name="ai_software_stack",
        url="https://arxiv.org/abs/2612.07104",
        title="Revisiting Attention: Hardware-Native Linear Recurrence Cuts Memory 4x",
        source="arXiv / cs.LG",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Model Architectures",
        bottleneck="Quadratic KV-cache memory growth at million-token context",
        tech="Hardware-native linear recurrence kernel",
        rel=8.6,
        why="End-to-end GPU runs show 4x lower activation memory with identical perplexity.",
        thesis="Linear recurrence unlocks single-node million-token serving.",
    )

    def _unit(vals: list[float]) -> np.ndarray:
        v = np.asarray(vals, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    # 6D orthogonal prototype axes: [bt_physics, bt_ai, proof_1, proof_2, pr_fluff, survey]
    class FakeContrastiveEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            rows: list[np.ndarray] = []
            for txt in texts:
                low = txt.lower()
                if "niobium-titanium" in low or "acoustic phonon" in low:
                    rows.append(_unit([0.74, 0.0, 0.65, 0.0, 0.15, 0.10]))
                elif "revisiting attention" in low or "linear recurrence" in low:
                    rows.append(_unit([0.0, 0.75, 0.0, 0.64, 0.10, 0.15]))
                elif "acme corp" in low or "ecosystem initiative" in low:
                    rows.append(_unit([0.22, 0.10, 0.10, 0.05, 0.85, 0.20]))
                elif "five years of prior methods" in low or "graph coloring" in low:
                    rows.append(_unit([0.10, 0.22, 0.10, 0.10, 0.15, 0.85]))
                elif "quantum error correction" in low or "silicon fabrication" in low or "clinical trial" in low or "fusion plasma" in low:
                    rows.append(_unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                elif "novel ai model architecture" in low or "verifiable open-weight" in low:
                    rows.append(_unit([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
                elif "experimental silicon tape-out" in low:
                    rows.append(_unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
                elif "reproducible open-source codebase" in low:
                    rows.append(_unit([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
                elif "press release" in low or "marketing event" in low or "debt bond" in low:
                    rows.append(_unit([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
                elif "literature survey" in low or "position paper" in low:
                    rows.append(_unit([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
                else:
                    rows.append(_unit([0.3, 0.3, 0.3, 0.3, 0.3, 0.3]))
            return np.asarray(rows, dtype=np.float32), "fake-contrastive-1536"

    picks = select_previral_standalone_picks(
        db_items=[
            paraphrased_breakthrough,
            paraphrased_pr,
            paraphrased_survey,
            revisiting_breakthrough,
        ],
        llm_client=None,
        embedding_engine=FakeContrastiveEmbedder(),  # type: ignore[arg-type]
        lookback_hours=72,
        max_picks=3,
        now_utc=now,
    )

    picked_urls = {p["url"] for p in picks}
    assert paraphrased_breakthrough.url in picked_urls
    assert revisiting_breakthrough.url in picked_urls
    assert paraphrased_pr.url not in picked_urls
    assert paraphrased_survey.url not in picked_urls

    by_url = {p["url"]: p for p in picks}
    p_low_rel = by_url[paraphrased_breakthrough.url]
    assert p_low_rel["db_relevance_score"] == 7.2
    assert p_low_rel["quant_previral_score"] >= 55.0
    assert p_low_rel["semantic_breakthrough_margin"] is not None
    assert p_low_rel["semantic_breakthrough_margin"] >= 0.4
    assert "semantic_breakthrough_margin" not in p_low_rel["x_signal_breakdown"]

    p_revisit = by_url[revisiting_breakthrough.url]
    assert p_revisit["x_signal_breakdown"]["routine_academic_penalty"] == 0.0


def test_contrastive_proof_blocks_anisotropy_leak_preserves_lexical_rigor_and_guards_empty_or_degenerate_embeddings() -> None:
    """Regression checks for Fixes 1, 3, 4, and 5:
    1) High raw `proof_sim` due to anisotropy on a PR or survey item must NOT award semantic proof points.
    2) Verified lexical proof on a non-PR/non-survey item must NEVER be downgraded by moderate `proof_sim`.
    3) Negative-margin PR/survey items get 0.0 breakthrough depth (no free `abs_norm` or depth padding).
    4) Routine surveys mentioning `$NVDA` + trivial metrics (e.g. `2%`) keep X liquidity bridge capped at 2.0.
    5) Blank/None metadata fields never raise TypeError or emit empty strings to `embed_texts()`,
       and degenerate `(N, 0)` matrices safely fall back to sparse/lexical scoring."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_2h = (now - timedelta(hours=2)).isoformat()

    blank_item = BotDBItem(
        bot_name="ai_hardware",
        item_id=90,
        composite_id="ai_hardware:90",
        url="https://example.com/blank-item",
        title="",
        source="RSS",
        source_type="rss",
        published_at=fresh_2h,
        created_at=fresh_2h,
        domain="",
        bottleneck_addressed="",
        specific_tech="",
        relevance_score=7.5,
        why_it_matters=None,  # type: ignore[arg-type]
        thesis=None,  # type: ignore[arg-type]
        raw_summary="",
    )
    assert _build_semantic_eval_text(blank_item) == "https://example.com/blank-item"

    anisotropic_survey = _make_item(
        91,
        bot_name="ai_software_stack",
        url="https://arxiv.org/abs/2612.09101",
        title="Broad Overview of Historical Graph Indexing Schemes on NVIDIA GPUs",
        source="arXiv / cs.DB",
        source_type="research",
        published_at=fresh_2h,
        created_at=fresh_2h,
        domain="Databases",
        bottleneck="Cataloging historical indexing papers across multiple decades of databases",
        tech="Graph indexing overview",
        rel=8.2,
        why="Summarizes prior work from past workshops noting 2% accuracy variance on NVIDIA GPUs.",
        thesis="Educational reading list.",
    )
    lexical_proof_release = _make_item(
        92,
        bot_name="ai_software_stack",
        url="https://github.com/org/open-fp4-kernel/releases/v1.0",
        title="Open-Weight FP4 Compiler Architecture for Blackwell Kernels",
        source="GitHub Releases",
        source_type="github_release",
        published_at=fresh_2h,
        created_at=fresh_2h,
        domain="Compilers",
        bottleneck="Low-precision matrix instruction scheduling on tensor cores",
        tech="Open-source FP4 kernel compiler",
        rel=9.2,
        why="Verified open-source codebase with benchmark ablation and roofline compiler comparison.",
        thesis="Open toolchains accelerate custom inference serving.",
    )

    seen_embed_inputs: list[str] = []

    def _unit(vals: list[float]) -> np.ndarray:
        v = np.asarray(vals, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    # 7D basis: [pos, proof, pr, survey, id_blank, id_survey, id_release]
    # Orthogonal item axes keep pairwise item dot products < 0.78 while testing exact prototype scores.
    class AnisotropyEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            seen_embed_inputs.extend(texts)
            rows: list[np.ndarray] = []
            for txt in texts:
                low = txt.lower()
                if "historical graph indexing" in low:
                    rows.append(_unit([0.35, 0.58, 0.05, 0.68, 0.0, 0.27, 0.0]))
                elif "open-weight fp4 compiler" in low:
                    rows.append(_unit([0.52, 0.42, 0.20, 0.25, 0.0, 0.0, 0.67]))
                elif "blank-item" in low:
                    rows.append(_unit([0.10, 0.10, 0.10, 0.10, 0.98, 0.0, 0.0]))
                elif "experimental silicon tape-out" in low or "reproducible open-source codebase" in low:
                    rows.append(_unit([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                elif "press release" in low or "marketing event" in low or "debt bond" in low:
                    rows.append(_unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
                elif "literature survey" in low or "position paper" in low:
                    rows.append(_unit([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
                elif (
                    "silicon fabrication" in low
                    or "novel ai model" in low
                    or "quantum error" in low
                    or "clinical trial" in low
                    or "fusion plasma" in low
                    or "verifiable open-weight" in low
                ):
                    rows.append(_unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                else:
                    rows.append(_unit([0.10, 0.10, 0.10, 0.10, 0.98, 0.0, 0.0]))
            return np.asarray(rows, dtype=np.float32), "qwen/qwen3-embedding-8b"

    picks = select_previral_standalone_picks(
        db_items=[blank_item, anisotropic_survey, lexical_proof_release],
        llm_client=None,
        embedding_engine=AnisotropyEmbedder(),  # type: ignore[arg-type]
        lookback_hours=72,
        min_quant_score=0.0,
        max_picks=3,
        now_utc=now,
    )
    assert all(bool(t and t.strip()) for t in seen_embed_inputs)
    by_url = {p["url"]: p for p in picks}
    # Fix 1, 3, 4 on anisotropic_survey: 0 breakthrough depth, no semantic proof bonus, capped $NVDA bridge
    survey_bd = by_url[anisotropic_survey.url]["x_signal_breakdown"]
    assert survey_bd["semantic_breakthrough_depth"] == 0.0
    assert survey_bd["copy_link_empirical_density"] == 5.5  # Only bare `2%` metric; 0 semantic proof leakage
    assert survey_bd["x_liquidity_bridge"] == 2.0  # Capped despite NVIDIA + 2% mention
    # Fix 1 & Qwen-scale margin on lexical_proof_release: full proof + full X liquidity bridge
    release_bd = by_url[lexical_proof_release.url]["x_signal_breakdown"]
    assert release_bd["copy_link_empirical_density"] >= 8.0
    assert release_bd["x_liquidity_bridge"] >= 7.0

    class ZeroColEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.zeros((len(texts), 0), dtype=np.float32), "broken-0d"

    fallback_picks = select_previral_standalone_picks(
        db_items=[lexical_proof_release],
        llm_client=None,
        embedding_engine=ZeroColEmbedder(),  # type: ignore[arg-type]
        lookback_hours=72,
        max_picks=3,
        now_utc=now,
    )
    assert len(fallback_picks) == 1
    assert fallback_picks[0]["semantic_breakthrough_margin"] is None
    assert fallback_picks[0]["x_signal_breakdown"]["copy_link_empirical_density"] >= 8.0


def test_already_saturated_external_trend_excluded_from_track2b() -> None:
    """A story already trending heavily in Output 1 (exact topic saturation) must NOT double-fire
    as a 'pre-viral' pick in Track 2B."""
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    saturated_item = _make_item(
        61,
        bot_name="ai_software_stack",
        url="https://semiengineering.com/sglang-fp4-disaggregated-kv-cache-serving",
        title="SGLang FP4 Disaggregated KV-Cache Engine Slashes MoE Latency 42%",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=fresh_3h,
        created_at=fresh_3h,
        domain="Inference Serving",
        bottleneck="KV-cache HBM bandwidth saturation and prefill-decode latency",
        tech="SGLang FP4 disaggregated serving",
        rel=9.4,
        why="Benchmarks show 42% lower MoE tail latency on NVIDIA Blackwell.",
    )
    active_cluster = ExternalTrendCluster(
        cluster_id="ext_sglang_sat",
        label="SGLang FP4 Disaggregated KV-Cache Engine Slashes MoE Latency 42%",
        signals=[
            ExternalSignal(
                signal_id="hn_sat_1",
                platform="hacker_news",
                source_name="Hacker News",
                url="https://news.ycombinator.com/item?id=77777",
                title="SGLang FP4 Disaggregated KV-Cache Engine Slashes MoE Latency 42%",
                summary="KV-cache HBM bandwidth saturation and prefill-decode latency benchmark.",
                published_at_utc=fresh_3h,
                fetched_at_utc=now.isoformat(),
                score=420.0,
                comments=180.0,
                age_hours=3.0,
            )
        ],
        platforms=["hacker_news", "github"],
        trend_score=88.0,
        top_terms=["sglang", "fp4", "disaggregated", "kv-cache", "moe", "latency"],
    )

    picks = select_previral_standalone_picks(
        db_items=[saturated_item],
        external_trends=[active_cluster],
        llm_client=None,
        lookback_hours=72,
        max_picks=3,
        now_utc=now,
    )
    assert picks == []


def test_smooth_semantic_transitions_instruct_prefix_and_adaptive_margin_scale() -> None:
    """Verify:
    1) Static prototypes use Qwen3-Embedding's asymmetric `Instruct:/Query:` prefix while articles stay raw.
    2) Crossing `margin = 0.00` (+0.01 -> -0.01) tapers smoothly instead of zeroing verified lexical depth.
    3) Crossing `margin = -0.06` (-0.059 -> -0.060) changes smoothly (< 1.5 pts, no -13 pt cliff).
    4) Cohort-adaptive `_compute_semantic_margin_scale` stays bounded in [0.10, 0.22] and defaults to 0.15."""
    # 1. Adaptive margin scale bounds
    assert _compute_semantic_margin_scale(None) == 0.15
    assert _compute_semantic_margin_scale([(0.55, 0.50, 0.40, 0.45)] * 4) == 0.15
    # Flat noise pool (>= 8 items with MAD = 0) floors at 0.10
    assert _compute_semantic_margin_scale([(0.55, 0.50, 0.50, 0.50)] * 10) == 0.10
    # Tight realistic Qwen pool (margins spread across [-0.06 .. +0.10], MAD ~ 0.04) adapts cleanly inside (0.10, 0.15)
    tight_rows = [
        (0.55, 0.50, 0.20, 0.55 - m)
        for m in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
    ]
    tight_scale = _compute_semantic_margin_scale(tight_rows)
    assert 0.10 <= tight_scale <= 0.15
    # Wide spread pool caps at 0.22
    wide_rows = [
        (0.55, 0.50, 0.10, max(0.0, 0.55 - m))
        for m in (-0.40, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40)
    ]
    assert _compute_semantic_margin_scale(wide_rows) == 0.22

    # 2. Smooth transitions + asymmetric Instruct prefix check
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    fresh_3h = (now - timedelta(hours=3)).isoformat()

    dry_breakthrough = _make_item(
        801,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.02101",
        title="CoWoS-L Interposer Warpage Cuts NVIDIA Blackwell Packaging Yield 24%",
        source="arXiv / cs.AR",
        source_type="research",
        published_at=fresh_3h,
        created_at=fresh_3h,
        bottleneck="3.5x reticle CoWoS-L thermomechanical warpage packaging yield ceiling",
        tech="TSMC CoWoS-L interposer",
        rel=9.0,
        why="Measured silicon test vehicles show 24% yield impact on NVIDIA packaging lines.",
    )

    def _run_with_survey_sim(survey_sim: float) -> tuple[dict[str, Any], list[str]]:
        captured_inputs: list[str] = []

        class ControlledEmbedder:
            enabled = True

            def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
                captured_inputs.extend(texts)
                rows: list[np.ndarray] = []
                # 5D basis: [pos, proof, pr, survey, residual]
                # Construct exact dot products: pos_sim=0.55, proof_sim=0.45, pr_sim=0.20, survey_sim=survey_sim
                rem_sq = max(0.0, 1.0 - (0.55 ** 2 + 0.45 ** 2 + 0.20 ** 2 + survey_sim ** 2))
                item_vec = np.asarray(
                    [0.55, 0.45, 0.20, survey_sim, float(np.sqrt(rem_sq))],
                    dtype=np.float32,
                )
                for txt in texts:
                    low = txt.lower()
                    if txt.startswith(SEMANTIC_PROTOTYPE_INSTRUCT):
                        if "experimental silicon tape-out" in low or "reproducible open-source codebase" in low:
                            rows.append(np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                        elif "press release" in low or "marketing event" in low or "debt bond" in low:
                            rows.append(np.asarray([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32))
                        elif "literature survey" in low or "position paper" in low:
                            rows.append(np.asarray([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32))
                        else:
                            rows.append(np.asarray([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
                    else:
                        rows.append(item_vec)
                return np.asarray(rows, dtype=np.float32), "qwen/qwen3-embedding-8b"

        picks = select_previral_standalone_picks(
            db_items=[dry_breakthrough],
            llm_client=None,
            embedding_engine=ControlledEmbedder(),  # type: ignore[arg-type]
            lookback_hours=72,
            min_quant_score=0.0,
            max_picks=3,
            now_utc=now,
        )
        assert len(picks) == 1
        return picks[0], captured_inputs

    p_pos01, seen_inputs = _run_with_survey_sim(0.54)   # margin = +0.01
    p_neg01, _ = _run_with_survey_sim(0.56)             # margin = -0.01
    p_neg059, _ = _run_with_survey_sim(0.609)           # margin = -0.059
    p_neg060, _ = _run_with_survey_sim(0.610)           # margin = -0.060

    # Verify asymmetric Instruct prefix: 13 prototypes prefixed, candidate articles raw
    prefixed = [t for t in seen_inputs if t.startswith(SEMANTIC_PROTOTYPE_INSTRUCT)]
    raw_articles = [t for t in seen_inputs if "cowos-l interposer warpage" in t.lower()]
    assert len(prefixed) == 13
    assert raw_articles and all(not t.startswith(SEMANTIC_PROTOTYPE_INSTRUCT) for t in raw_articles)

    # Crossing margin = 0.00 (+0.01 -> -0.01): dry breakthrough retains lexical/depth credit smoothly
    assert p_neg01["x_signal_breakdown"]["semantic_breakthrough_depth"] > 3.0
    assert abs(p_pos01["quant_previral_score"] - p_neg01["quant_previral_score"]) < 3.0

    # Crossing margin = -0.06 (-0.059 -> -0.060): smooth delta (< 1.5 pts), NOT the old -13.1 pt cliff
    assert abs(p_neg059["quant_previral_score"] - p_neg060["quant_previral_score"]) < 1.5
    assert p_pos01["quant_previral_score"] > p_neg01["quant_previral_score"] > p_neg059["quant_previral_score"] >= p_neg060["quant_previral_score"]
