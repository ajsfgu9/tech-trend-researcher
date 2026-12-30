"""Regression tests for zero-trade-off scoring fixes, fail-closed retry-then-Telegram LLM
verification (Track 2A & Catalyst), TTL-based Track 2A verdict caching, Track 2A hard dense
fit gating, Output 1 HF model display diversity cap, and calibrated Track 2B convergence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

import src.llm_client as llm_client_mod
from src.llm_client import DualLLMClient
from src.market_catalysts import _match_catalyst_entities_in_item, retrieve_catalyst_db_context
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, MarketCatalyst, SourceDBConfig
from src.previral_x import (
    _extract_entities_and_cashtags,
    _score_source_asymmetry,
    select_previral_standalone_picks,
)
from src.researcher import _select_diverse_display_trends, run_pipeline
from src.similarity import EmbeddingEngine, tokenize_technical
from src.specialist_convergence import detect_specialist_convergence
from src.state_store import StateStore
from src.telegram_notifier import format_telegram_report_html
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import detect_external_trends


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
    url: str = "",
    title: str = "",
    source: str = "Semiconductor Engineering",
    source_type: str = "specialist_rss",
    published_at: str = "",
    tech: str = "TSMC CoWoS-L",
    bottleneck: str = "Interposer warpage yield cliff",
    rel: float = 9.0,
    why: str = "Measured 35% yield improvement in silicon packaging.",
) -> BotDBItem:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    pub = published_at or now_iso
    return BotDBItem(
        bot_name=bot_name,
        item_id=idx,
        composite_id=f"{bot_name}:{idx}",
        url=url or f"https://semiengineering.com/item-{idx}",
        title=title or f"Technical Breakthrough #{idx}",
        source=source,
        source_type=source_type,
        published_at=pub,
        created_at=pub,
        domain="Semiconductors",
        bottleneck_addressed=bottleneck,
        specific_tech=tech,
        relevance_score=rel,
        why_it_matters=why,
        thesis="Hardware bottleneck shift.",
        raw_summary=title or f"Technical Breakthrough #{idx}",
    )


def _make_cluster(
    cid: str,
    title: str,
    url: str,
    *,
    platforms: list[str] | None = None,
    trend_score: float = 78.0,
    evidence_confidence: float = 0.70,
    centroid: list[float] | None = None,
    backend: str = "",
) -> ExternalTrendCluster:
    now_iso = datetime.now(timezone.utc).isoformat()
    plats = platforms or ["hacker_news"]
    sig = ExternalSignal(
        signal_id=f"{cid}_sig",
        platform=plats[0],
        source_name=plats[0],
        url=url,
        title=title,
        summary=title,
        published_at_utc=now_iso,
        fetched_at_utc=now_iso,
        score=120.0,
        comments=40.0,
        age_hours=2.0,
    )
    return ExternalTrendCluster(
        cluster_id=cid,
        label=title,
        signals=[sig],
        platforms=plats,
        trend_score=trend_score,
        evidence_confidence=evidence_confidence,
        top_terms=tokenize_technical(title)[:8],
        centroid_embedding=centroid,
        centroid_backend=backend,
    )


def test_tokenize_technical_splits_hyphenated_compounds_and_short_plurals() -> None:
    """CoWoS-L matches CoWoS, KV-cache matches KV cache, GPUs matches GPU without breaking SaaS/Gbps."""
    toks_cowos = set(tokenize_technical("TSMC CoWoS-L 3.5x reticle interposer"))
    assert "cowos-l" in toks_cowos
    assert "cowos" in toks_cowos

    toks_kv = set(tokenize_technical("Disaggregated KV-cache serving on GPUs and CPUs"))
    assert {"kv-cache", "kv", "cache", "gpu", "cpu"} <= toks_kv

    toks_safe = set(tokenize_technical("SaaS cloud 800 Gbps optical BLAS TOPS"))
    assert {"saas", "gbps", "blas", "tops"} <= toks_safe


def test_future_dates_rejected_by_freshness_gate_and_excluded_from_archive() -> None:
    """Future dates beyond clock-skew tolerance fail closed instead of clamping to 0h old."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    ok_fut, _, _, reason_fut = resolve_item_freshness_utc(
        published_at="March 2027",
        created_at=now.isoformat(),
        url="https://example.com/future-conference",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_fut is False
    assert reason_fut == "future_published_at"

    ok_fut_created, _, _, reason_fc = resolve_item_freshness_utc(
        published_at="",
        created_at=(now + timedelta(days=5)).isoformat(),
        url="https://example.com/future-created",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_fut_created is False
    assert reason_fc == "future_created_at"

    # Mild clock skew (+30 minutes) remains accepted
    ok_skew, _, age_skew, reason_skew = resolve_item_freshness_utc(
        published_at=(now + timedelta(minutes=30)).isoformat(),
        created_at=now.isoformat(),
        url="https://example.com/clock-skew",
        now_utc=now,
        lookback_hours=72,
    )
    assert ok_skew is True
    assert reason_skew == "ok"
    assert age_skew == 0.0


def test_source_asymmetry_matches_url_host_not_path_substrings() -> None:
    """A Verge link with 'signature' in the URL must score 1.5 (not 9.0 for 'nature')."""
    verge_sig = _make_item(
        1,
        url="https://www.theverge.com/2026/12/29/apple-digital-signature-patch",
        source="The Verge",
        source_type="rss",
    )
    pts_verge, _ = _score_source_asymmetry(verge_sig)
    assert pts_verge == 1.5

    nature_item = _make_item(
        2,
        url="https://www.nature.com/articles/s41586-026-01234-5",
        source="RSS",
        source_type="rss",
    )
    pts_nature, _ = _score_source_asymmetry(nature_item)
    assert pts_nature == 9.0

    semi_item = _make_item(
        3,
        url="https://semiengineering.com/glass-core-warpage",
        source="RSS",
        source_type="rss",
    )
    pts_semi, _ = _score_source_asymmetry(semi_item)
    assert pts_semi == 7.5


def test_amd_and_rubin_context_guards_block_eye_disease_and_observatory() -> None:
    """Wet AMD (eye disease) must not map to $AMD, and Rubin Observatory must not map to $NVDA."""
    _, tags_eye = _extract_entities_and_cashtags(
        "phase 3 clinical trial shows anti-vegf gene therapy slows wet amd macular degeneration progression 42%"
    )
    assert "$AMD" not in tags_eye

    _, tags_astro = _extract_entities_and_cashtags(
        "vera c. rubin observatory telescope sky survey discovers 1,200 new asteroids and supernovae"
    )
    assert "$NVDA" not in tags_astro

    _, tags_real = _extract_entities_and_cashtags(
        "amd instinct mi350x gpu and nvidia rubin nvlink rack architecture double inference throughput"
    )
    assert "$AMD" in tags_real
    assert "$NVDA" in tags_real

    now_iso = datetime.now(timezone.utc).isoformat()
    amd_cat = MarketCatalyst(
        catalyst_id="cat_amd",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$AMD drops -5.0%",
        url="https://finance.yahoo.com/quote/AMD",
        observed_at_utc=now_iso,
        ticker="AMD",
        company_name="AMD",
        entity_aliases=["amd", "mi350"],
    )
    nvda_cat = MarketCatalyst(
        catalyst_id="cat_nvda",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$NVDA surges +6.0%",
        url="https://finance.yahoo.com/quote/NVDA",
        observed_at_utc=now_iso,
        ticker="NVDA",
        company_name="NVIDIA",
        entity_aliases=["nvidia", "rubin"],
    )
    eye_item = _make_item(
        10,
        title="Novel Anti-VEGF Therapy Halts Wet AMD Retinal Progression",
        tech="Intravitreal anti-VEGF",
        bottleneck="Age-related macular degeneration",
        why="Improves vision stability in wet AMD patients.",
    )
    astro_item = _make_item(
        11,
        title="Vera C. Rubin Observatory Captures First Deep-Field Supernova Survey",
        tech="LSST optical telescope",
        bottleneck="Wide-field astronomy cadence",
        why="Maps billions of galaxies.",
    )
    assert _match_catalyst_entities_in_item(amd_cat, eye_item)[0] == []
    assert _match_catalyst_entities_in_item(nvda_cat, astro_item)[0] == []


def test_exact_link_self_echo_does_not_lose_to_cross_platform_lookalike() -> None:
    """An HN DB item whose exact URL is trending on HN must pair with its exact HN cluster
    rather than being hijacked by a weaker cross-platform lookalike."""
    exact_url = "https://blog.example.com/rust-arena-allocator-2026"
    hn_exact_cluster = _make_cluster(
        cid="ext_hn_exact",
        title="Show HN: Zero-overhead Rust arena allocator for low-latency kernels",
        url=exact_url,
        platforms=["hacker_news"],
        trend_score=65.0,
        evidence_confidence=0.80,
        centroid=[1.0, 0.0, 0.0],
        backend="fake-3d",
    )
    gh_lookalike_cluster = _make_cluster(
        cid="ext_gh_lookalike",
        title="Rust arena memory toolkit for distributed web apps",
        url="https://github.com/other/rust-web-arena",
        platforms=["github"],
        trend_score=65.0,
        evidence_confidence=0.80,
        centroid=[0.74, float(np.sqrt(1.0 - 0.74**2)), 0.0],
        backend="fake-3d",
    )
    hn_db_item = _make_item(
        1,
        url=exact_url,
        title="Show HN: Zero-overhead Rust arena allocator for low-latency kernels",
        source="Hacker News",
        source_type="hn",
        tech="Rust arena allocator",
        bottleneck="Low-latency memory allocation",
        rel=9.2,
    )

    class ExactVecEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32), "fake-3d"

    res = match_db_items_to_external_trends(
        external_trends=[hn_exact_cluster, gh_lookalike_cluster],
        db_items=[hn_db_item],
        embedding_engine=ExactVecEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        min_match_utility=32.0,
    )
    assert res["has_viral_db_matches"] == "YES"
    assert res["matched_database_items"][0]["matched_cluster_id"] == "ext_hn_exact"


def test_hf_trending_models_do_not_collapse_across_distinct_repos(tmp_path) -> None:
    """Distinct `hf_trending_models` repos must stay isolated even with identical dense vectors,
    unless they share an exact arXiv ID, while still merging with cross-platform HN links."""
    now_iso = datetime.now(timezone.utc).isoformat()
    pub_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    signals = [
        ExternalSignal(
            signal_id="hf_llama",
            platform="hf_trending_models",
            source_name="Hugging Face Trending Models",
            url="https://huggingface.co/meta-llama/Llama-4-8B",
            title="HF Model meta-llama/Llama-4-8B (text-generation)",
            summary="meta-llama/Llama-4-8B | text-generation | transformers",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=80.0,
            shares=50.0,
            tags=["text-generation", "transformers"],
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_qwen",
            platform="hf_trending_models",
            source_name="Hugging Face Trending Models",
            url="https://huggingface.co/Qwen/Qwen3-Coder-32B",
            title="HF Model Qwen/Qwen3-Coder-32B (text-generation)",
            summary="Qwen/Qwen3-Coder-32B | text-generation | transformers",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=75.0,
            shares=48.0,
            tags=["text-generation", "transformers"],
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_mistral",
            platform="hf_trending_models",
            source_name="Hugging Face Trending Models",
            url="https://huggingface.co/mistralai/Mistral-Small-4",
            title="HF Model mistralai/Mistral-Small-4 (text-generation)",
            summary="mistralai/Mistral-Small-4 | text-generation | transformers",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=70.0,
            shares=45.0,
            tags=["text-generation", "transformers"],
            age_hours=2.0,
        ),
        # Cross-platform HN discussion pointing to Qwen's exact HF URL -> MUST merge with hf_qwen only
        ExternalSignal(
            signal_id="hn_qwen",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://huggingface.co/Qwen/Qwen3-Coder-32B",
            title="Qwen3-Coder-32B open weights released on Hugging Face",
            summary="Developers testing Qwen3-Coder-32B coding benchmarks.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=210.0,
            comments=85.0,
            age_hours=2.0,
        ),
    ]

    class IdenticalTemplateEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            # Extreme worst case: every HF model embeds to the exact same vector (cosine = 1.0)
            return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32), "fake-qwen3"

    clusters = detect_external_trends(
        signals=signals,
        state_store=StateStore(str(tmp_path / "hf_iso.db")),
        embedding_engine=IdenticalTemplateEmbedder(),  # type: ignore[arg-type]
        top_n=12,
    )
    # Three distinct HF models must produce 3 separate clusters (with hn_qwen merged into Qwen's cluster)
    assert len(clusters) == 3
    qwen_cluster = next(c for c in clusters if "Qwen3-Coder" in c.label)
    assert set(qwen_cluster.platforms) == {"hacker_news", "hf_trending_models"}
    assert len(qwen_cluster.signals) == 2


def test_previral_archive_novelty_balances_across_bots_past_600_rows() -> None:
    """With 700 older items in bot #1, repeats in bot #2 and bot #3 must still be seen by novelty."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=5)).isoformat()
    fresh_ts = (now - timedelta(hours=3)).isoformat()

    db_items: list[BotDBItem] = []
    # 700 unrelated historical items in bot #1
    for i in range(700):
        db_items.append(
            _make_item(
                i + 1,
                bot_name="ai_hardware",
                url=f"https://example.com/hw-old-{i}",
                title=f"Historical Wafer Metrology Note Alpha{i}",
                published_at=old_ts,
                tech=f"Metrology tool {i}",
                bottleneck=f"Wafer step {i}",
                rel=8.2,
            )
        )
    # Historical item in bot #3
    db_items.append(
        _make_item(
            900,
            bot_name="ai_software_stack",
            url="https://arxiv.org/abs/2612.00001",
            title="Sparse FlashAttention-4 Triton Kernel Cuts HBM Bandwidth 45% on Blackwell",
            published_at=old_ts,
            tech="Sparse FlashAttention-4 Triton FP4 kernel",
            bottleneck="HBM memory bandwidth saturation on Blackwell",
            rel=9.5,
        )
    )
    # Fresh near-verbatim repeat in bot #3 (different URL so not URL-deduped)
    repeat_fresh = _make_item(
        901,
        bot_name="ai_software_stack",
        url="https://semiengineering.com/sparse-flashattention-4-triton-blackwell-repeat",
        title="Sparse FlashAttention-4 Triton Kernel Cuts HBM Bandwidth 45% on Blackwell",
        published_at=fresh_ts,
        tech="Sparse FlashAttention-4 Triton FP4 kernel",
        bottleneck="HBM memory bandwidth saturation on Blackwell",
        rel=9.5,
    )
    db_items.append(repeat_fresh)

    picks = select_previral_standalone_picks(
        db_items=db_items,
        llm_client=None,
        min_quant_score=10.0,
        now_utc=now,
    )
    assert len(picks) == 1
    # Previously, 600-row truncation hid bot #3's archive and gave ~95% novelty; now it must detect the repeat.
    assert picks[0]["corpus_novelty"] < 0.25


def test_platform_rate_baseline_spans_full_14_days_without_1000_row_cap(tmp_path) -> None:
    """StateStore baseline must aggregate all snapshots in the 14-day window, not stop at 1,000 rows."""
    store = StateStore(str(tmp_path / "baseline.db"))
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    # Insert 1,200 snapshots spanning 10 days (600 older at rate=10.0, 600 recent at rate=30.0)
    with store._connect() as conn:
        rows = []
        for i in range(600):
            ts_old = (now - timedelta(days=10) + timedelta(minutes=i)).isoformat()
            rows.append((f"old_{i}", "hacker_news", ts_old, 10.0, 0.0, 0.0, 10.0, 10.0))
        for i in range(600):
            ts_new = (now - timedelta(hours=10) + timedelta(minutes=i)).isoformat()
            rows.append((f"new_{i}", "hacker_news", ts_new, 30.0, 0.0, 0.0, 30.0, 30.0))
        conn.executemany(
            """
            INSERT INTO signal_snapshots (
                signal_id, platform, observed_at_utc,
                score, comments, shares, engagement_total, engagement_rate_per_hour
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    baseline = store.get_platform_rate_baseline("hacker_news", lookback_days=14, now_utc=now)
    assert baseline is not None
    mean, std, count = baseline
    assert count == 1200
    assert abs(mean - 20.0) < 1e-6
    assert abs(std - 10.0) < 0.05


def test_track2c_suppresses_realert_when_same_publisher_posts_stronger_followup(tmp_path) -> None:
    """When Publisher A posts a higher-relevance follow-up rotating the lead story (still 2 venues),
    Track 2C must NOT re-alert until a 3rd independent publisher joins."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    t1 = (now - timedelta(hours=4)).isoformat()
    t2 = (now - timedelta(hours=1)).isoformat()
    store = StateStore(str(tmp_path / "conv_followup.db"))

    pub_a_v1 = _make_item(
        1,
        bot_name="ai_hardware",
        url="https://semiengineering.com/hbm4-hybrid-bonding-yield-part1",
        title="HBM4 16-Hi Hybrid Bonding Micro-Bump Warpage Cuts Yield 22%",
        source="Semiconductor Engineering",
        published_at=t1,
        tech="HBM4 16-Hi hybrid bonding",
        bottleneck="HBM4 16-Hi hybrid bonding warpage",
        rel=9.0,
    )
    pub_b = _make_item(
        2,
        bot_name="ai_software_stack",
        url="https://trendforce.com/hbm4-hybrid-bonding-warpage-report",
        title="HBM4 16-Hi Hybrid Bonding Warpage Yield Constraints Delay Accelerator Memory",
        source="TrendForce",
        published_at=t1,
        tech="HBM4 16-Hi hybrid bonding",
        bottleneck="HBM4 16-Hi hybrid bonding warpage",
        rel=8.8,
    )
    # Cycle 1 surfaces the 2-venue convergence wave
    c1 = detect_specialist_convergence(
        db_items=[pub_a_v1, pub_b],
        external_trends=[],
        state_store=store,
        now_utc=now,
    )
    assert len(c1) == 1

    # Cycle 2: Publisher A posts a stronger follow-up (rel=9.7 > 9.0), rotating lead URL, still 2 venues
    pub_a_v2 = _make_item(
        3,
        bot_name="ai_hardware",
        url="https://semiengineering.com/hbm4-hybrid-bonding-yield-followup",
        title="HBM4 16-Hi Hybrid Bonding Micro-Bump Warpage Cuts Yield 25% in Wafer Update",
        source="Semiconductor Engineering",
        published_at=t2,
        tech="HBM4 16-Hi hybrid bonding",
        bottleneck="HBM4 16-Hi hybrid bonding warpage",
        rel=9.7,
    )
    c2 = detect_specialist_convergence(
        db_items=[pub_a_v1, pub_a_v2, pub_b],
        external_trends=[],
        state_store=store,
        now_utc=now + timedelta(minutes=30),
    )
    assert c2 == []

    # Cycle 3: A genuinely new 3rd independent publisher joins -> MUST re-alert!
    pub_c = _make_item(
        4,
        bot_name="frontier_deeptech",
        url="https://eetimes.com/hbm4-hybrid-bonding-warpage-foundry-impact",
        title="HBM4 16-Hi Hybrid Bonding Warpage Forces Foundry Redesign Across 2027 Stacks",
        source="EE Times",
        published_at=t2,
        tech="HBM4 16-Hi hybrid bonding",
        bottleneck="HBM4 16-Hi hybrid bonding warpage",
        rel=9.1,
    )
    c3 = detect_specialist_convergence(
        db_items=[pub_a_v1, pub_a_v2, pub_b, pub_c],
        external_trends=[],
        state_store=store,
        now_utc=now + timedelta(hours=1),
    )
    assert len(c3) == 1
    assert c3[0]["independent_publishers"] == 3


def test_track2a_verdict_cache_ttl_and_cluster_id_stability(tmp_path) -> None:
    """Track 2A caches verified verdicts by (article URL, lead trend URL) across cluster_id shifts,
    skips repeat LLM calls inside TTL, and re-evaluates automatically after TTL expires."""
    store = StateStore(str(tmp_path / "t2a_cache.db"))
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    trend_url = "https://news.ycombinator.com/item?id=88801"
    trend_v1 = _make_cluster(
        cid="ext_old_cid",
        title="TSMC CoWoS-L interposer warpage packaging limits",
        url=trend_url,
    )
    # Same lead URL, different cluster_id (simulating cluster label/platform shift)
    trend_v2 = _make_cluster(
        cid="ext_rotated_cid",
        title="TSMC CoWoS-L interposer warpage packaging limits update",
        url=trend_url,
    )

    good_item = _make_item(
        1,
        url="https://semiengineering.com/cowos-l-real",
        title="TSMC CoWoS-L Interposer Warpage Yield Study",
        tech="TSMC CoWoS-L",
        bottleneck="CoWoS-L interposer warpage",
        rel=9.4,
    )
    bad_item = _make_item(
        2,
        url="https://semiengineering.com/cowos-l-false-pos",
        title="TSMC CoWoS-L Unrelated Packaging Commentary",
        tech="TSMC CoWoS-L",
        bottleneck="CoWoS-L interposer warpage",
        rel=9.1,
    )

    calls = 0

    class CountingVerifySession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal calls
            calls += 1
            prompt = json["messages"][1]["content"].lower()
            is_real = "yield study" in prompt
            payload = {
                "is_true_match": is_real,
                "match_type": "direct" if is_real else "none",
                "rationale": "Match." if is_real else "Not a match.",
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": __import__("json").dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=CountingVerifySession(),
        max_retries=1,
    )

    # Cycle 1 (t=0): calls LLM twice (1 accept, 1 reject)
    r1 = match_db_items_to_external_trends(
        external_trends=[trend_v1],
        db_items=[good_item, bad_item],
        llm_client=llm,
        state_store=store,
        verdict_cache_ttl_hours=6.0,
        now_utc=now,
    )
    assert calls == 2
    assert [m["db_item_id"] for m in r1["matched_database_items"]] == [1]

    # Cycle 2 (t=+1h, cluster_id rotated): 0 new LLM calls, cached verdicts reused!
    r2 = match_db_items_to_external_trends(
        external_trends=[trend_v2],
        db_items=[good_item, bad_item],
        llm_client=llm,
        state_store=store,
        verdict_cache_ttl_hours=6.0,
        now_utc=now + timedelta(hours=1),
    )
    assert calls == 2
    assert r2["verdict_cache_hits"] == 2
    assert [m["db_item_id"] for m in r2["matched_database_items"]] == [1]

    # Cycle 3 (t=+7h, past 6h TTL): cache expired -> both pairs re-evaluated!
    r3 = match_db_items_to_external_trends(
        external_trends=[trend_v2],
        db_items=[good_item, bad_item],
        llm_client=llm,
        state_store=store,
        verdict_cache_ttl_hours=6.0,
        now_utc=now + timedelta(hours=7),
    )
    assert calls == 4
    assert r3["verdict_cache_hits"] == 0
    assert [m["db_item_id"] for m in r3["matched_database_items"]] == [1]


def test_track2a_retries_then_fails_closed_and_reports_via_telegram(monkeypatch, tmp_path) -> None:
    """Transient failures retry and recover; persistent failures hold fail-closed (never auto-published,
    never cached as rejected) and render explicitly in Telegram HTML."""
    monkeypatch.setattr(llm_client_mod.time, "sleep", lambda _s: None)
    store = StateStore(str(tmp_path / "fail_closed.db"))
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    trend = _make_cluster(
        cid="ext_cowos",
        title="TSMC CoWoS-L interposer warpage packaging limits",
        url="https://news.ycombinator.com/item?id=90001",
    )
    item = _make_item(
        1,
        url="https://semiengineering.com/cowos-l-retry",
        title="TSMC CoWoS-L Interposer Warpage Yield Study",
        tech="TSMC CoWoS-L",
        bottleneck="CoWoS-L interposer warpage",
        rel=9.4,
    )

    # Case A: Fails twice with 503, succeeds on 3rd retry -> published cleanly
    flaky_calls = 0

    class FlakyThenOkSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal flaky_calls
            flaky_calls += 1
            if flaky_calls < 3:
                return _DummyResponse(503, text="Service Unavailable")
            return _DummyResponse(
                200,
                {"choices": [{"message": {"content": '{"is_true_match": true, "match_type": "direct", "rationale": "ok"}'}}]},
            )

    llm_ok = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=FlakyThenOkSession(),
        max_retries=3,
    )
    res_ok = match_db_items_to_external_trends(
        external_trends=[trend],
        db_items=[item],
        llm_client=llm_ok,
        state_store=store,
        verdict_cache_ttl_hours=0.0,
        now_utc=now,
    )
    assert flaky_calls == 3
    assert res_ok["has_viral_db_matches"] == "YES"
    assert res_ok["llm_verification_failure_count"] == 0

    # Case B: Fails all 3 retries -> held fail-closed, NOT cached, and rendered in Telegram HTML
    always_fail_calls = 0

    class Always503Session:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal always_fail_calls
            always_fail_calls += 1
            return _DummyResponse(503, text="Upstream Gateway Timeout")

    llm_fail = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=Always503Session(),
        max_retries=3,
    )
    res_fail = match_db_items_to_external_trends(
        external_trends=[trend],
        db_items=[item],
        llm_client=llm_fail,
        state_store=store,
        verdict_cache_ttl_hours=6.0,
        now_utc=now,
    )
    assert always_fail_calls == 3
    assert res_fail["has_viral_db_matches"] == "NO"
    assert res_fail["matched_database_items"] == []
    assert res_fail["llm_verification_failure_count"] == 1
    assert res_fail["llm_verification_failures"][0]["attempts"] == 3
    assert "HTTP 503" in res_fail["llm_verification_failures"][0]["error"]
    # Failed LLM attempt must NOT be cached
    assert store.get_track2a_verdict_cache(ttl_hours=6.0, now_utc=now) == {}

    html_msg = format_telegram_report_html(
        {
            "generated_at_utc": now.isoformat(),
            "source_health": {},
            "output_1_external_trends": [],
            "output_2_database_viral_matches": res_fail,
        },
        trigger_reason="test",
    )
    assert "LLM VERIFICATION FAILURES (HELD — NOT AUTO-PUBLISHED)" in html_msg
    assert "TSMC CoWoS-L Interposer Warpage Yield Study" in html_msg
    assert "HTTP 503" in html_msg


def test_catalyst_stops_on_budget_exhaustion_and_fails_closed_with_telegram_report(monkeypatch, tmp_path) -> None:
    """Catalyst reverse retrieval must stop at max_llm_checks (never publish unchecked pairs),
    retry transient errors, and report persistent LLM verification failures."""
    monkeypatch.setattr(llm_client_mod.time, "sleep", lambda _s: None)
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()

    cat = MarketCatalyst(
        catalyst_id="cat_asml_budget",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$ASML (ASML) drops -7.2% (-6.5% vs SMH, z=-3.2σ, 2.9x vol)",
        url="https://finance.yahoo.com/quote/ASML?anomaly=20261229",
        observed_at_utc=now.isoformat(),
        ticker="ASML",
        company_name="ASML",
        entity_aliases=["asml", "high-na", "euv"],
        domain_keywords=["lithography", "pellicle"],
        pct_change=-7.2,
        return_z_score=-3.2,
        rel_volume=2.9,
        catalyst_strength=90.0,
        summary="ASML EUV shipments delayed — $ASML drops -7.2%.",
    )
    # 15 candidates; max_total_matches=5 -> max_llm_checks=10
    db_items = [
        _make_item(
            i,
            url=f"https://semiengineering.com/asml-item-{i}",
            title=f"ASML High-NA EUV Lithography Note #{i}",
            published_at=fresh,
            tech="ASML High-NA EUV",
            bottleneck="EUV pellicle yield",
            rel=9.2,
        )
        for i in range(1, 16)
    ]

    # 1. LLM rejects every pair -> after 10 checks, remaining 5 MUST NOT pass unchecked
    reject_calls = 0

    class RejectAllSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal reject_calls
            reject_calls += 1
            return _DummyResponse(
                200,
                {"choices": [{"message": {"content": '{"is_true_catalyst_context": false, "match_type": "none", "rationale": "no"}'}}]},
            )

    llm_rej = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=RejectAllSession(),
        max_retries=1,
    )
    rej_matches = retrieve_catalyst_db_context(
        catalysts=[cat],
        db_items=db_items,
        llm_client=llm_rej,
        max_per_catalyst=15,
        max_total_matches=5,
        now_utc=now,
    )
    assert reject_calls == 10
    assert rej_matches == []

    # 2. Persistent LLM failure -> retries exhausted, 0 auto-published, failure reported for Telegram
    fail_calls = 0

    class AlwaysFailSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal fail_calls
            fail_calls += 1
            return _DummyResponse(502, text="Bad Gateway")

    llm_err = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=AlwaysFailSession(),
        max_retries=2,
    )
    failures: list[dict[str, Any]] = []
    err_matches = retrieve_catalyst_db_context(
        catalysts=[cat],
        db_items=[db_items[0]],
        llm_client=llm_err,
        max_total_matches=5,
        verification_failures_out=failures,
        now_utc=now,
    )
    assert fail_calls == 2
    assert err_matches == []
    assert len(failures) == 1
    assert failures[0]["track"] == "Track 2A-Catalyst"
    assert failures[0]["attempts"] == 2
    assert "HTTP 502" in failures[0]["error"]


def test_telegram_displays_all_5_catalysts_and_5_convergences_matching_cooldown() -> None:
    """Telegram must render all 5 catalyst and 5 convergence alerts so nothing enters cooldown unseen."""
    payload = {
        "generated_at_utc": "2026-12-29T12:00:00+00:00",
        "source_health": {},
        "output_1_external_trends": [],
        "output_2_database_viral_matches": {
            "has_viral_db_matches": "NO",
            "summary": "NO",
            "matched_database_items": [],
            "catalyst_context_matches": [
                {
                    "catalyst_metric": f"$SYM{i} +8.0%",
                    "title": f"Catalyst Story Number {i}",
                    "url": f"https://example.com/cat-{i}",
                    "context_score": 80.0 - i,
                    "bot_name": "ai_hardware",
                    "db_item_id": i,
                    "published_age_hours": 2.0,
                }
                for i in range(1, 6)
            ],
            "specialist_convergence": [
                {
                    "label": f"Convergence Wave Number {i}",
                    "lead_url": f"https://example.com/conv-{i}",
                    "already_in_output1": False,
                    "independent_publishers": 2,
                    "convergence_score": 75.0 - i,
                    "newest_age_hours": 3.0,
                    "publishers": ["semiengineering.com", "trendforce.com"],
                }
                for i in range(1, 6)
            ],
            "previral_standalone_picks": [],
        },
    }
    html_msg = format_telegram_report_html(payload, trigger_reason="test")
    assert "Catalyst Story Number 5" in html_msg
    assert "Convergence Wave Number 5" in html_msg


def test_track2a_hard_dense_fit_gate_blocks_near_zero_fit_but_keeps_strong_and_exact(tmp_path) -> None:
    """Hard dense fit gate (`s_fit_eff >= 0.25`) must block barely-above-entry noise pairs that
    would otherwise clear `MIN_MATCH_UTILITY=32.0` via high trend_score + relevance, while keeping
    genuine matches and exact URL/arXiv links."""
    store = StateStore(str(tmp_path / "fit_gate.db"))
    model_id = "qwen/qwen3-embedding-8b"
    # Persist calibration: mu=0.50, sigma=0.04 -> baseline=0.54, entry=0.58, drift=0.62
    store.update_similarity_calibration(
        model_id=model_id,
        dimensions=4,
        observed_median=0.50,
        observed_sigma=0.04,
        sample_count=500,
    )

    trend = _make_cluster(
        cid="ext_hot_trend",
        title="TSMC CoWoS-L interposer warpage yield study",
        url="https://news.ycombinator.com/item?id=50100",
        platforms=["hacker_news"],
        trend_score=85.0,
        centroid=[1.0, 0.0, 0.0, 0.0],
        backend=model_id,
    )
    # 1. Barely-above-entry weak pair: sem_sim=0.58 -> s_fit ~ 0.10 (< 0.25)
    #    Without fit gate, utility ~ 46.4 >= 32.0; fit gate must block it.
    weak_noise = _make_item(
        1,
        url="https://example.com/weak-noise",
        title="TSMC quarterly dividend update",
        tech="TSMC",
        bottleneck="Corporate finance",
        rel=9.5,
    )
    # 2. Genuine strong match: sem_sim=0.74 -> s_fit >= 0.435 (>= 0.25) -> MUST pass
    strong_match = _make_item(
        2,
        url="https://semiengineering.com/cowos-l-strong",
        title="TSMC CoWoS-L Interposer Warpage Yield Breakdown",
        tech="TSMC CoWoS-L",
        bottleneck="CoWoS-L interposer warpage",
        rel=8.8,
    )
    # 3. Exact URL artifact with low dense cosine (0.20) -> exact link MUST bypass dense fit gate
    exact_match = _make_item(
        3,
        url="https://news.ycombinator.com/item?id=50100",
        title="Short paraphrased title",
        source="Specialist RSS",
        source_type="specialist_rss",
        tech="Packaging",
        bottleneck="Yield",
        rel=8.5,
    )

    vec_map = {
        weak_noise.match_text(): [0.58, float(np.sqrt(1.0 - 0.58**2)), 0.0, 0.0],
        strong_match.match_text(): [0.74, 0.0, float(np.sqrt(1.0 - 0.74**2)), 0.0],
        exact_match.match_text(): [0.20, 0.0, 0.0, float(np.sqrt(1.0 - 0.20**2))],
    }

    class FitGateEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.asarray([vec_map[t] for t in texts], dtype=np.float32), model_id

    res = match_db_items_to_external_trends(
        external_trends=[trend],
        db_items=[weak_noise, strong_match, exact_match],
        embedding_engine=FitGateEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        state_store=store,
        min_match_utility=32.0,
        min_dense_match_fit=0.25,
    )
    matched_ids = {m["db_item_id"] for m in res["matched_database_items"]}
    assert 1 not in matched_ids
    assert 2 in matched_ids
    assert 3 in matched_ids
    assert res["filtered_low_fit_count"] == 1


def test_output1_display_diversity_cap_limits_single_platform_hf_models_only() -> None:
    """Output 1 display cap must limit single-platform `hf_trending_models` clusters to 2,
    while allowing multi-platform viral HF models and non-HF verticals through."""
    clusters = [
        _make_cluster("hf_1", "HF Model org/ModelA", "https://huggingface.co/org/ModelA", platforms=["hf_trending_models"], trend_score=90.0),
        _make_cluster("hf_2", "HF Model org/ModelB", "https://huggingface.co/org/ModelB", platforms=["hf_trending_models"], trend_score=88.0),
        _make_cluster("hf_3", "HF Model org/ModelC", "https://huggingface.co/org/ModelC", platforms=["hf_trending_models"], trend_score=86.0),
        _make_cluster("hf_4", "HF Model org/ModelD", "https://huggingface.co/org/ModelD", platforms=["hf_trending_models"], trend_score=84.0),
        _make_cluster("hf_viral", "HF Model Qwen/Qwen3-Breakout", "https://huggingface.co/Qwen/Qwen3-Breakout", platforms=["hacker_news", "hf_trending_models"], trend_score=82.0),
        _make_cluster("hn_semi", "TSMC CoWoS-L packaging limits", "https://news.ycombinator.com/item?id=1", platforms=["hacker_news"], trend_score=75.0),
        _make_cluster("gh_quantum", "Fault-tolerant qLDPC decoder", "https://github.com/org/qldpc", platforms=["github"], trend_score=70.0),
    ]

    display = _select_diverse_display_trends(clusters, top_n=5, max_single_platform_hf_models=2)
    ids = [c.cluster_id for c in display]
    assert ids == ["hf_1", "hf_2", "hf_viral", "hn_semi", "gh_quantum"]
    assert "hf_3" not in ids and "hf_4" not in ids


def test_track2b_convergence_raised_to_078_and_inverted_wave_bonus_removed(tmp_path) -> None:
    """Track 2B must reject false dense convergence at 0.72, count true convergence at 0.80,
    adapt upward from persisted Track 2A calibration, and award 0 wave_adjacency at 0.45."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=2)).isoformat()
    model_id = "qwen/qwen3-embedding-8b"

    item_a = _make_item(
        1,
        bot_name="ai_hardware",
        url="https://arxiv.org/abs/2612.11111",
        title="Monolithic Silicon Photonics Switch Cuts NVLink Energy 46% at 3.2 Tbps",
        source="arXiv / physics.optics",
        source_type="research",
        published_at=fresh,
        tech="Silicon photonics switch",
        bottleneck="Optical interconnect power wall on NVIDIA clusters",
        rel=9.5,
        why="Measured 46% lower energy per bit (1.1 pJ/bit) in tape-out silicon.",
    )
    # Unrelated item at 0.72 cosine to item_a (above old 0.68, below new 0.78)
    item_unrelated = _make_item(
        2,
        bot_name="frontier_deeptech",
        url="https://www.nature.com/articles/s41586-026-99999-1",
        title="CRISPR Prime Editing Restores Retinal Enzyme Activity 38% in Phase 2 Trial",
        source="Nature",
        source_type="research",
        published_at=fresh,
        tech="CRISPR prime editing",
        bottleneck="In vivo retinal gene delivery efficacy",
        rel=9.4,
        why="Phase 2 clinical trial verified 38% enzyme restoration.",
    )
    # Genuine corroborating report at 0.80 cosine to item_a (above 0.78)
    item_corrob = _make_item(
        3,
        bot_name="ai_software_stack",
        url="https://semiengineering.com/silicon-photonics-nvlink-46pct",
        title="Foundry Teardown Confirms 46% Lower NVLink Optical Power at 3.2 Tbps",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=fresh,
        tech="Silicon photonics switch",
        bottleneck="Optical interconnect power wall on NVIDIA clusters",
        rel=8.9,
        why="Independent teardown confirms 1.1 pJ/bit at 3.2 Tbps.",
    )

    ext_llm_trend = _make_cluster(
        cid="ext_llm_wave",
        title="New open-weight LLM inference benchmark",
        url="https://news.ycombinator.com/item?id=60001",
        platforms=["hacker_news"],
        trend_score=85.0,
        centroid=[0.0, 0.0, 1.0, 0.0],
        backend=model_id,
    )

    # Exact unit vectors:
    # dot(v_a, v_unr) = 0.72; dot(v_unr, ext) = 0.45 (old 0.34-0.58 band); dot(v_a, v_cor) = 0.80
    v_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_unr = np.array([0.72, 0.0, 0.45, float(np.sqrt(1.0 - 0.72**2 - 0.45**2))], dtype=np.float32)
    v_cor = np.array([0.80, float(np.sqrt(1.0 - 0.80**2)), 0.0, 0.0], dtype=np.float32)

    class GeometryEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            out = []
            for t in texts:
                low = t.lower()
                if "instruct:" in low:
                    # Static prototype queries stay orthogonal to article vectors
                    out.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
                elif "crispr" in low:
                    out.append(v_unr)
                elif "teardown" in low:
                    out.append(v_cor)
                elif "photonics" in low:
                    out.append(v_a)
                else:
                    out.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            return np.asarray(out, dtype=np.float32), model_id

    # 1. Default 0.78 threshold: item_a gets convergence=2 (with item_corrob at 0.80, NOT item_unrelated at 0.72),
    #    item_unrelated gets convergence=1 and wave_adjacency=0.0 (no free +4 at 0.45 cosine!)
    picks = select_previral_standalone_picks(
        db_items=[item_a, item_unrelated, item_corrob],
        external_trends=[ext_llm_trend],
        embedding_engine=GeometryEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        min_quant_score=10.0,
        now_utc=now,
    )
    by_id = {p["db_item_id"]: p for p in picks}
    assert by_id[1]["convergence_count"] == 2
    assert by_id[2]["convergence_count"] == 1
    assert by_id[2]["x_signal_breakdown"]["wave_adjacency"] == 0.0
    assert by_id[2]["adjacent_external_trend"] == ""

    # 2. Persisted hyper-anisotropic calibration (mu=0.72, sigma=0.04 -> mu+3*sigma=0.84 > 0.78)
    #    auto-raises convergence floor to 0.84 so 0.80 pair no longer counts as convergence.
    cal_store = StateStore(str(tmp_path / "hyper_cal.db"))
    cal_store.update_similarity_calibration(
        model_id=model_id,
        dimensions=4,
        observed_median=0.72,
        observed_sigma=0.04,
        sample_count=500,
    )
    picks_cal = select_previral_standalone_picks(
        db_items=[item_a, item_corrob],
        external_trends=[ext_llm_trend],
        embedding_engine=GeometryEmbedder(),  # type: ignore[arg-type]
        state_store=cal_store,
        llm_client=None,
        min_quant_score=10.0,
        now_utc=now,
    )
    assert picks_cal[0]["convergence_count"] == 1


class _ScriptedLLMSession:
    """Answers 2A checks with `verify_answer` and approves every item listed in a 2B prompt."""

    def __init__(self, verify_answer: dict[str, Any]) -> None:
        self.verify_answer = verify_answer

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
        prompt = json["messages"][1]["content"]
        if "ARCHIVED BOT DATABASE ITEM" in prompt:
            answer = self.verify_answer
        else:
            ids = [line.split("|")[0].removeprefix("- ID:").strip() for line in prompt.splitlines() if line.startswith("- ID:")]
            answer = {"summary": "ok", "picks": [{"composite_id": cid, "x_virality_score": 95} for cid in ids]}
        content = __import__("json").dumps(answer)
        return _DummyResponse(200, {"choices": [{"message": {"content": content}}]})


def _scripted_llm(verify_answer: dict[str, Any]) -> DualLLMClient:
    return DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=_ScriptedLLMSession(verify_answer),
        max_retries=1,
    )


@pytest.mark.parametrize(
    "unclear_answer",
    [
        {"match_type": "direct", "rationale": "forgot the verdict"},
        {"is_true_match": None},
        {"is_true_match": "unsure"},
        {"error": "model overloaded"},
    ],
)
def test_unclear_llm_verdict_is_held_and_asked_again_instead_of_cached_as_rejection(unclear_answer, tmp_path) -> None:
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    store = StateStore(str(tmp_path / "unclear.db"))
    trend = _make_cluster(
        cid="ext_cowos",
        title="TSMC CoWoS-L interposer warpage packaging limits",
        url="https://news.ycombinator.com/item?id=90002",
    )
    item = _make_item(1, title="TSMC CoWoS-L Interposer Warpage Yield Study", rel=9.4)

    def cycle(answer: dict[str, Any], at: datetime) -> dict[str, Any]:
        return match_db_items_to_external_trends(
            external_trends=[trend],
            db_items=[item],
            llm_client=_scripted_llm(answer),
            state_store=store,
            verdict_cache_ttl_hours=6.0,
            now_utc=at,
        )

    first = cycle(unclear_answer, now)
    assert first["matched_database_items"] == []
    assert first["llm_verification_failure_count"] == 1

    second = cycle({"is_true_match": True, "match_type": "direct"}, now + timedelta(minutes=30))
    assert [m["db_item_id"] for m in second["matched_database_items"]] == [1]


def test_item_held_by_track_2a_remains_eligible_for_independent_track_2b_evaluation(tmp_path) -> None:
    """An item whose Track 2A LLM check fails stays held out of Track 2A (fail-closed)
    without being blocked from independent Track 2B pre-viral evaluation."""
    now_iso = datetime.now(timezone.utc).isoformat()
    held = _make_item(
        1,
        url="https://semiengineering.com/glass-core-cowos-warpage-35pct",
        title="Glass Core Interposer Cuts TSMC CoWoS-L Warpage 35% in Wafer Tests",
        tech="Glass core interposer",
        bottleneck="Thermomechanical warpage cliff in reticle-scale panels",
        rel=9.4,
        why="Experimental silicon test vehicles verify 35% lower warpage on glass core interposers.",
    )
    unrelated = _make_item(
        2,
        url="https://www.nature.com/articles/cryo-qubit-readout",
        title="Cryogenic Qubit Readout Reaches 99.9% Fidelity at 4x Lower Power",
        source="Nature",
        tech="Cryogenic qubit readout",
        bottleneck="Quantum error correction readout latency",
        why="Measured 99.9% readout fidelity.",
    )
    columns = {
        "url": "url",
        "title": "title",
        "source": "source",
        "source_type": "source_type",
        "published_at": "published_at",
        "hardware_domain": "domain",
        "bottleneck_addressed": "bottleneck_addressed",
        "specific_tech": "specific_tech",
        "relevance_score": "relevance_score",
        "why_it_matters": "why_it_matters",
        "ai_revolution_thesis": "thesis",
        "raw_summary": "raw_summary",
        "created_at": "created_at",
    }
    db_file = tmp_path / "hw.db"
    conn = sqlite3.connect(db_file)
    conn.execute(f"CREATE TABLE items (id INTEGER PRIMARY KEY, {', '.join(columns)})")
    conn.executemany(
        f"INSERT INTO items ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
        [tuple(getattr(it, attr) for attr in columns.values()) for it in (held, unrelated)],
    )
    conn.commit()
    conn.close()

    payload, _md = run_pipeline(
        db_configs=[SourceDBConfig("ai_hardware", str(db_file))],
        state_db_path=str(tmp_path / "state.db"),
        output_json_path=str(tmp_path / "out.json"),
        dashboard_md_path=str(tmp_path / "dash.md"),
        llm_client=_scripted_llm({"error": "model overloaded"}),
        external_signals_override=[
            ExternalSignal(
                signal_id="hn_cowos",
                platform="hacker_news",
                source_name="Hacker News",
                url="https://news.ycombinator.com/item?id=90003",
                title="TSMC CoWoS-L interposer warpage outlook for 2027 packaging capacity",
                summary="Foundry supply chain debate over CoWoS-L interposer warpage, capacity expansion, and substrate demand.",
                published_at_utc=now_iso,
                fetched_at_utc=now_iso,
                score=300.0,
                comments=120.0,
                age_hours=2.0,
            )
        ],
        trigger_reason="test_held_items",
    )
    matches = payload["output_2_database_viral_matches"]
    assert matches["matched_database_items"] == []
    assert [f["url"] for f in matches["llm_verification_failures"]] == [held.url]
    assert {p["url"] for p in matches["previral_standalone_picks"]} == {held.url, unrelated.url}


def test_hf_models_sharing_a_paper_tag_merge_only_within_one_release(tmp_path) -> None:
    """The default model card cites arXiv 1910.09700, so that tag links models that have nothing in common."""
    now_iso = datetime.now(timezone.utc).isoformat()

    def model(repo: str, paper: str) -> ExternalSignal:
        return ExternalSignal(
            signal_id=repo,
            platform="hf_trending_models",
            source_name="Hugging Face Trending Models",
            url=f"https://huggingface.co/{repo}",
            title=f"HF Model {repo}",
            summary=repo,
            published_at_utc=now_iso,
            fetched_at_utc=now_iso,
            score=80.0,
            tags=[f"arxiv:{paper}"],
            age_hours=2.0,
        )

    class IdenticalEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32), "fake-qwen3"

    clusters = detect_external_trends(
        signals=[
            model("nova-labs/story-writer-12b", "1910.09700"),
            model("nova-labs/clear-asr-large", "1910.09700"),
            model("medvision/retina-vit-base", "1910.09700"),
            model("Qwen/Qwen3-8B", "2505.09388"),
            model("Qwen/Qwen3-32B", "2505.09388"),
        ],
        state_store=StateStore(str(tmp_path / "hf_paper_tag.db")),
        embedding_engine=IdenticalEmbedder(),  # type: ignore[arg-type]
        top_n=None,
    )
    assert sorted(sorted(s.signal_id for s in c.signals) for c in clusters) == [
        ["Qwen/Qwen3-32B", "Qwen/Qwen3-8B"],
        ["medvision/retina-vit-base"],
        ["nova-labs/clear-asr-large"],
        ["nova-labs/story-writer-12b"],
    ]
