"""Unit tests for Show HN / Ask HN collector gating, Track 2A anti-self-match origin validation,
per-cluster / per-source diversity caps, and Track 2B HN source asymmetry scoring."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from src.external_collectors import collect_hacker_news
from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster
from src.previral_x import _score_source_asymmetry


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_ext_cluster(
    cid: str,
    title: str,
    url: str,
    platforms: list[str],
    top_terms: list[str],
    trend_score: float = 80.0,
) -> ExternalTrendCluster:
    now_iso = datetime.now(timezone.utc).isoformat()
    signals = [
        ExternalSignal(
            signal_id=f"{cid}_{p}",
            platform=p,
            source_name=p,
            url=url,
            title=title,
            summary=title,
            published_at_utc=now_iso,
            fetched_at_utc=now_iso,
            score=120.0,
            comments=40.0,
            age_hours=2.0,
        )
        for p in platforms
    ]
    return ExternalTrendCluster(
        cluster_id=cid,
        label=title,
        signals=signals,
        platforms=platforms,
        trend_score=trend_score,
        top_terms=top_terms,
    )


def _make_db_item(
    idx: int,
    *,
    title: str,
    url: str,
    source: str,
    source_type: str = "rss",
    tech: str = "SGLang FP4 KV-cache",
    bottleneck: str = "KV-cache HBM bandwidth latency",
    rel: float = 9.0,
) -> BotDBItem:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    return BotDBItem(
        bot_name="ai_software_stack",
        item_id=idx,
        composite_id=f"ai_software_stack:{idx}",
        url=url,
        title=title,
        source=source,
        source_type=source_type,
        published_at=now_iso,
        created_at=now_iso,
        domain="Inference Serving",
        bottleneck_addressed=bottleneck,
        specific_tech=tech,
        relevance_score=rel,
        why_it_matters="Concrete inference serving improvement.",
        thesis="Serving efficiency drives AI cluster throughput.",
        raw_summary=title,
    )


def test_hn_collector_gates_low_point_show_hn_and_drops_ask_hn() -> None:
    """Low-point Show HN launches (<80 pts) and Ask HN chatter must be filtered while breakout Show HN stays."""
    now_unix = int(datetime.now(timezone.utc).timestamp()) - 3600

    class FakeHNSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> _DummyResponse:
            return _DummyResponse(
                200,
                {
                    "hits": [
                        {
                            "objectID": "1",
                            "title": "Show HN: I built a tiny LLM prompt wrapper",
                            "url": "https://example.com/tiny-wrapper",
                            "points": 14,
                            "num_comments": 5,
                            "created_at_i": now_unix,
                            "_tags": ["story", "show_hn"],
                        },
                        {
                            "objectID": "2",
                            "title": "Show HN: Open-source FP4 Triton kernel library",
                            "url": "https://github.com/org/fp4-triton",
                            "points": 140,
                            "num_comments": 55,
                            "created_at_i": now_unix,
                            "_tags": ["story", "show_hn"],
                        },
                        {
                            "objectID": "3",
                            "title": "Ask HN: Which GPU cloud do you prefer in 2026?",
                            "url": "",
                            "points": 95,
                            "num_comments": 120,
                            "created_at_i": now_unix,
                            "_tags": ["story", "ask_hn"],
                        },
                        {
                            "objectID": "4",
                            "title": "TSMC CoWoS-L packaging yield limits analysis",
                            "url": "https://semiengineering.com/cowos-l-yield",
                            "points": 65,
                            "num_comments": 30,
                            "created_at_i": now_unix,
                            "_tags": ["story"],
                        },
                    ]
                },
            )

    sigs, st = collect_hacker_news(
        FakeHNSession(),
        domain_queries=[],
        exclude_show_hn=False,
        show_hn_min_points=80,
        exclude_ask_hn=True,
    )
    titles = [s.title for s in sigs]
    assert "TSMC CoWoS-L packaging yield limits analysis" in titles
    assert "Show HN: Open-source FP4 Triton kernel library" in titles
    assert "Show HN: I built a tiny LLM prompt wrapper" not in titles
    assert "Ask HN: Which GPU cloud do you prefer in 2026?" not in titles
    assert "filtered_show_hn=1" in st.detail
    assert "filtered_ask_hn=1" in st.detail

    # Full exclusion mode removes all Show HN posts regardless of points
    sigs_strict, _ = collect_hacker_news(
        FakeHNSession(),
        domain_queries=[],
        exclude_show_hn=True,
        show_hn_min_points=80,
        exclude_ask_hn=True,
    )
    assert [s.title for s in sigs_strict] == ["TSMC CoWoS-L packaging yield limits analysis"]


def test_matcher_blocks_hn_to_hn_self_match_but_allows_cross_source_and_multi_platform() -> None:
    """HN DB items must NOT circularly match HN-only clusters, while specialist->HN and HN->multi-platform pass."""
    # Cluster 1: HN-only cluster featuring a Show HN launch
    hn_only_cluster = _make_ext_cluster(
        cid="ext_hn_only",
        title="Show HN: FlashKV disaggregated FP4 attention server",
        url="https://github.com/founder/flashkv",
        platforms=["hacker_news"],
        top_terms=["flashkv", "disaggregated", "fp4", "attention"],
    )
    # Cluster 2: Multi-platform cluster (HN + GitHub)
    multi_plat_cluster = _make_ext_cluster(
        cid="ext_multi",
        title="SGLang RadixAttention FP4 disaggregated KV-cache benchmark",
        url="https://github.com/sgl-project/sglang-bench",
        platforms=["github", "hacker_news"],
        top_terms=["sglang", "radixattention", "fp4", "kv-cache"],
    )

    # DB Item 1: Exact circular self-match (scraped from HN Show HN -> matches HN-only cluster)
    db_show_hn_self = _make_db_item(
        1,
        title="Show HN: FlashKV disaggregated FP4 attention server",
        url="https://github.com/founder/flashkv?utm_source=hn",
        source="Hacker News",
        tech="FlashKV disaggregated FP4 attention",
        bottleneck="FP4 attention server latency",
    )
    # DB Item 2: Specialist RSS item covering the same FlashKV topic (independent origin -> MUST PASS!)
    db_specialist = _make_db_item(
        2,
        title="FlashKV disaggregated FP4 attention architecture deep dive",
        url="https://semianalysis.com/flashkv-fp4-attention-analysis",
        source="SemiAnalysis",
        tech="FlashKV disaggregated FP4 attention",
        bottleneck="FP4 attention KV-cache latency",
    )
    # DB Item 3: HN-sourced DB item whose topic broke out onto BOTH HN + GitHub (-> MUST PASS!)
    db_hn_breakout = _make_db_item(
        3,
        title="Show HN: SGLang RadixAttention FP4 KV-cache serving engine",
        url="https://news.ycombinator.com/item?id=99999",
        source="Hacker News",
        tech="SGLang RadixAttention FP4 KV-cache",
        bottleneck="Disaggregated KV-cache throughput",
    )

    res = match_db_items_to_external_trends(
        external_trends=[hn_only_cluster, multi_plat_cluster],
        db_items=[db_show_hn_self, db_specialist, db_hn_breakout],
        embedding_engine=None,
        llm_client=None,
        exclude_same_origin_echo=True,
    )

    assert res["has_viral_db_matches"] == "YES"
    assert res["skipped_same_origin_echo"] >= 1
    matched_ids = {m["db_item_id"] for m in res["matched_database_items"]}
    assert 1 not in matched_ids  # Show HN self-match on HN-only cluster BLOCKED
    assert 2 in matched_ids  # Specialist SemiAnalysis -> HN-only cluster ALLOWED
    assert 3 in matched_ids  # HN item corroborated by GitHub + HN ALLOWED


def test_matcher_enforces_source_and_cluster_diversity_caps_without_wasting_rejected_slots() -> None:
    """Diversity caps prevent 4/6 Show HN domination and don't burn a slot when LLM rejects a false positive."""
    ext_clusters = [
        _make_ext_cluster(
            cid=f"ext_{i}",
            title=f"Disaggregated FP4 kernel engine release alpha{i}",
            url=f"https://github.com/org/engine-{i}",
            platforms=["github", "hacker_news"],
            top_terms=["disaggregated", "fp4", "kernel", f"alpha{i}"],
        )
        for i in range(4)
    ]

    # 4 Show HN DB items (multi-platform clusters so origin guard allows them, testing diversity cap)
    db_items = [
        _make_db_item(
            i + 1,
            title=f"Show HN: Disaggregated FP4 kernel engine alpha{i}",
            url=f"https://example.com/show-hn-{i}",
            source="Hacker News",
            tech=f"Disaggregated FP4 kernel alpha{i}",
            bottleneck=f"FP4 kernel latency alpha{i}",
        )
        for i in range(4)
    ]
    # Plus 1 specialist item that should still appear alongside capped Show HN items
    db_items.append(
        _make_db_item(
            5,
            title="Disaggregated FP4 kernel engine alpha3 hardware evaluation",
            url="https://semiengineering.com/fp4-kernel-alpha3",
            source="Semiconductor Engineering",
            tech="Disaggregated FP4 kernel alpha3",
            bottleneck="FP4 kernel latency alpha3",
        )
    )

    # Mock LLM that rejects item #1 (so Show HN should still get 2 accepted matches from #2, #3, #4)
    class SelectiveLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompt = json["messages"][1]["content"]
            is_reject = "alpha0" in prompt
            payload = {
                "is_true_match": not is_reject,
                "match_type": "none" if is_reject else "direct",
                "rationale": "Superficial overlap" if is_reject else "Direct technical match",
                "x_hook": "" if is_reject else "Concrete FP4 kernel benchmark hook.",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": json.dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=SelectiveLLMSession(),
        max_retries=1,
    )

    res = match_db_items_to_external_trends(
        external_trends=ext_clusters,
        db_items=db_items,
        embedding_engine=None,
        llm_client=llm,
        max_matches_per_cluster=2,
        max_matches_per_source=2,
    )

    matches = res["matched_database_items"]
    show_hn_matches = [m for m in matches if m["title"].startswith("Show HN:")]
    specialist_matches = [m for m in matches if m["source"] == "Semiconductor Engineering"]

    # Item #1 was rejected by LLM, so 2 valid Show HN items still passed (capped at 2, never 4)
    assert len(show_hn_matches) == 2
    assert len(specialist_matches) == 1


def test_previral_source_asymmetry_downweights_hacker_news_items() -> None:
    """Items already scraped from Hacker News / Show HN should score lower asymmetry than primary/specialist sources."""
    hn_item = _make_db_item(
        1,
        title="Show HN: My new inference runtime",
        url="https://news.ycombinator.com/item?id=42",
        source="Hacker News",
    )
    arxiv_item = _make_db_item(
        2,
        title="Sub-4-Bit KV-Cache Quantization on HBM4",
        url="https://arxiv.org/abs/2612.01234",
        source="arXiv / cs.AR",
        source_type="research",
    )
    semi_item = _make_db_item(
        3,
        title="CoWoS-L Interposer Warpage Study",
        url="https://semiengineering.com/cowos-l-warpage",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
    )

    hn_pts, hn_label = _score_source_asymmetry(hn_item)
    arxiv_pts, _ = _score_source_asymmetry(arxiv_item)
    semi_pts, _ = _score_source_asymmetry(semi_item)

    assert hn_pts == 1.5
    assert hn_label == ""
    assert arxiv_pts > semi_pts > hn_pts
