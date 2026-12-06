"""Unit tests for Empirical-Bayes evidence confidence, continuous Information-Gain Match Utility,
online MMR diversity reranking, arXiv source normalization, and non-restrictive breakout preservation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster
from src.previral_x import _score_source_asymmetry
from src.state_store import StateStore
from src.trend_detector import detect_external_trends


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_cluster(
    cid: str,
    title: str,
    url: str,
    platforms: list[str],
    top_terms: list[str],
    trend_score: float,
    evidence_confidence: float = 0.9,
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
        evidence_confidence=evidence_confidence,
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


def test_empirical_bayes_shrinks_weak_hn_fluke_but_preserves_hn_exclusive_breakout(tmp_path) -> None:
    """Low-point HN domain flukes shrink naturally while an exclusive mega-HN breakout scores high."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    signals = [
        # Typical HN baseline items (~80-120 engagement)
        ExternalSignal(
            signal_id="hn_base_1",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://example.com/hn-base-1",
            title="Rust async runtime memory allocator benchmark alpha",
            summary="Systems allocation benchmark.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=60.0,
            comments=20.0,  # E = 100
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_base_2",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://example.com/hn-base-2",
            title="Linux kernel io_uring scheduler latency study beta",
            summary="Kernel scheduler study.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=70.0,
            comments=25.0,  # E = 120
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_base_3",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://example.com/hn-base-3",
            title="PostgreSQL vector index vacuum tuning gamma",
            summary="Database tuning.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=80.0,
            comments=20.0,  # E = 120
            age_hours=2.0,
        ),
        # Weak 5-point Show HN domain-query fluke (E = 7 vs median ~110)
        ExternalSignal(
            signal_id="hn_weak_show",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://example.com/show-hn-tiny-wrapper",
            title="Show HN: Tiny LLM prompt wrapper delta",
            summary="Side project wrapper.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=5.0,
            comments=1.0,  # E = 7
            age_hours=2.0,
        ),
        # Genuine HN-exclusive mega-breakout (NO other platform yet, E = 650)
        ExternalSignal(
            signal_id="hn_mega_exclusive",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://github.com/org/open-fp4-triton",
            title="Show HN: Open-source FP4 Triton kernel doubles Blackwell throughput",
            summary="Major HN-exclusive open-source kernel launch.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=350.0,
            comments=150.0,  # E = 650
            age_hours=2.0,
        ),
    ]

    clusters = detect_external_trends(
        signals=signals,
        state_store=StateStore(str(tmp_path / "eb_state.db")),
        embedding_engine=None,
        top_n=10,
    )

    by_title = {c.label: c for c in clusters}
    mega = next(c for t, c in by_title.items() if "FP4 Triton" in t)
    weak = next(c for t, c in by_title.items() if "Tiny LLM prompt wrapper" in t)

    # Mega HN-exclusive breakout is NOT banned — it ranks #1 with high confidence
    assert clusters[0].cluster_id == mega.cluster_id
    assert mega.evidence_confidence >= 0.85
    assert mega.trend_score >= 40.0

    # Weak 5-point Show HN fluke shrinks automatically without hard-dropping
    assert weak.evidence_confidence <= 0.20
    assert weak.trend_score <= 8.0


def test_utility_sinks_weak_show_hn_self_echo_but_preserves_mid_and_mega_exclusive_breakouts() -> None:
    """Weak Show HN self-echoes drop below min_match_utility, specialist matches rank #1,
    and both mid-strong and mega HN-exclusive breakouts survive without quadratic double-damping."""
    # 1. Weak 1-post HN-only cluster (low trend_score & low confidence)
    weak_hn_cluster = _make_cluster(
        cid="ext_weak_show",
        title="Show HN: Tiny prompt router wrapper xyz1",
        url="https://example.com/tiny-router",
        platforms=["hacker_news"],
        top_terms=["tiny", "prompt", "router", "wrapper", "xyz1"],
        trend_score=18.0,
        evidence_confidence=0.15,
    )
    # 2. Solid mid-strong HN-only breakout (trend_score=50, conf=0.75)
    mid_hn_cluster = _make_cluster(
        cid="ext_mid_hn",
        title="Show HN: Zero-copy NVMe tensor loader for multi-GPU MoE training",
        url="https://github.com/org/nvme-tensor-loader",
        platforms=["hacker_news"],
        top_terms=["zero-copy", "nvme", "tensor", "loader", "multi-gpu"],
        trend_score=50.0,
        evidence_confidence=0.75,
    )
    # 3. Strong HN-only exclusive breakout (no other platform yet, huge momentum)
    mega_hn_cluster = _make_cluster(
        cid="ext_mega_hn",
        title="Show HN: Open-source FP4 Triton kernel doubles Blackwell throughput",
        url="https://github.com/org/open-fp4-triton",
        platforms=["hacker_news"],
        top_terms=["fp4", "triton", "kernel", "blackwell", "throughput"],
        trend_score=82.0,
        evidence_confidence=0.92,
    )
    # 4. Strong external trend matched by an independent specialist DB report
    cowos_cluster = _make_cluster(
        cid="ext_cowos",
        title="TSMC CoWoS-L interposer warpage yield limits for 2027 AI GPUs",
        url="https://news.ycombinator.com/item?id=8881",
        platforms=["hacker_news"],
        top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
        trend_score=80.0,
        evidence_confidence=0.90,
    )

    db_weak_self = _make_db_item(
        1,
        title="Show HN: Tiny prompt router wrapper xyz1",
        url="https://example.com/tiny-router",
        source="Hacker News",
        tech="Tiny prompt router wrapper xyz1",
        bottleneck="Prompt routing xyz1",
        rel=8.5,
    )
    db_mid_self = _make_db_item(
        2,
        title="Show HN: Zero-copy NVMe tensor loader for multi-GPU MoE training",
        url="https://github.com/org/nvme-tensor-loader",
        source="Hacker News",
        tech="Zero-copy NVMe tensor loader multi-GPU",
        bottleneck="NVMe tensor loading multi-GPU MoE",
        rel=8.8,
    )
    db_mega_self = _make_db_item(
        3,
        title="Show HN: Open-source FP4 Triton kernel doubles Blackwell throughput",
        url="https://github.com/org/open-fp4-triton",
        source="Hacker News",
        tech="FP4 Triton kernel Blackwell throughput",
        bottleneck="Blackwell FP4 kernel throughput",
        rel=9.2,
    )
    db_specialist = _make_db_item(
        4,
        title="Finite-Element Analysis of TSMC CoWoS-L 3.5x Reticle Interposer Warpage Yield",
        url="https://semiengineering.com/cowos-l-warpage-fea",
        source="Semiconductor Engineering",
        tech="TSMC CoWoS-L 3.5x reticle interposer",
        bottleneck="CoWoS-L interposer warpage yield ceiling",
        rel=9.3,
    )

    res = match_db_items_to_external_trends(
        external_trends=[weak_hn_cluster, mid_hn_cluster, mega_hn_cluster, cowos_cluster],
        db_items=[db_weak_self, db_mid_self, db_mega_self, db_specialist],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=32.0,
    )

    assert res["has_viral_db_matches"] == "YES"
    matches = res["matched_database_items"]
    ids = [m["db_item_id"] for m in matches]

    # Weak Show HN self-echo dropped naturally by utility floor
    assert 1 not in ids
    assert res["filtered_low_utility_count"] >= 1

    # Independent specialist match ranks #1 with full cross-source information gain
    assert ids[0] == 4
    assert matches[0]["corroboration_type"] == "cross_source"
    assert matches[0]["information_gain"] == 1.0

    # Both mega AND solid mid-strong HN-exclusive breakouts survive, ordered below cross-source
    assert 3 in ids
    assert 2 in ids
    mega_match = next(m for m in matches if m["db_item_id"] == 3)
    mid_match = next(m for m in matches if m["db_item_id"] == 2)
    assert matches[0]["match_utility_score"] > mega_match["match_utility_score"] > mid_match["match_utility_score"]


def test_online_mmr_diversifies_same_cluster_and_ignores_llm_rejected_false_positives() -> None:
    """MMR demotes redundant same-cluster/same-topic items and ignores LLM-rejected false positives."""
    clusters = [
        _make_cluster(
            cid="ext_a",
            title="Disaggregated FP4 KV-cache serving engine alpha",
            url="https://github.com/org/fp4-alpha",
            platforms=["github", "hacker_news"],
            top_terms=["disaggregated", "fp4", "kv-cache", "serving", "alpha"],
            trend_score=82.0,
        ),
        _make_cluster(
            cid="ext_b",
            title="TSMC CoWoS-L glass substrate warpage packaging beta",
            url="https://github.com/org/cowos-beta",
            platforms=["github", "hacker_news"],
            top_terms=["tsmc", "cowos-l", "glass", "substrate", "warpage", "beta"],
            trend_score=78.0,
        ),
    ]

    db_items = [
        _make_db_item(
            1,
            title="Show HN: Disaggregated FP4 KV-cache serving engine alpha v1",
            url="https://example.com/show-1",
            source="Hacker News",
            tech="Disaggregated FP4 KV-cache alpha",
            bottleneck="KV-cache serving alpha",
            rel=9.5,
        ),
        _make_db_item(
            2,
            title="Show HN: Disaggregated FP4 KV-cache serving engine alpha v2",
            url="https://example.com/show-2",
            source="Hacker News",
            tech="Disaggregated FP4 KV-cache alpha",
            bottleneck="KV-cache serving alpha",
            rel=9.4,
        ),
        _make_db_item(
            3,
            title="Show HN: Disaggregated FP4 KV-cache serving engine alpha v3",
            url="https://example.com/show-3",
            source="Hacker News",
            tech="Disaggregated FP4 KV-cache alpha",
            bottleneck="KV-cache serving alpha",
            rel=9.3,
        ),
        _make_db_item(
            4,
            title="TSMC CoWoS-L glass substrate warpage packaging beta study",
            url="https://semiengineering.com/cowos-beta",
            source="Semiconductor Engineering",
            tech="TSMC CoWoS-L glass substrate warpage beta",
            bottleneck="CoWoS-L warpage packaging beta",
            rel=9.0,
        ),
    ]

    class RejectFirstLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompt = json["messages"][1]["content"]
            is_reject = "alpha v1" in prompt
            payload = {
                "is_true_match": not is_reject,
                "match_type": "none" if is_reject else "direct",
                "rationale": "False positive" if is_reject else "Valid link",
                "x_hook": "" if is_reject else "Grounded technical hook.",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": json.dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=RejectFirstLLMSession(),
        max_retries=1,
    )

    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=db_items,
        embedding_engine=None,
        llm_client=llm,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )

    ordered_ids = [m["db_item_id"] for m in res["matched_database_items"]]
    assert ordered_ids == [2, 4, 3]


def test_mmr_does_not_penalize_prolific_high_signal_source_across_unrelated_topics() -> None:
    """When one strong source (arXiv) genuinely hits 2 distinct unrelated clusters,
    its 2nd strong paper still outranks a noticeably weaker match from another source."""
    clusters = [
        _make_cluster(
            cid="ext_photonics",
            title="Silicon photonics co-packaged optics optical interconnect wave1",
            url="https://github.com/org/cpo-photonics",
            platforms=["github", "hacker_news"],
            top_terms=["silicon", "photonics", "co-packaged", "optics", "wave1"],
            trend_score=85.0,
        ),
        _make_cluster(
            cid="ext_quantum",
            title="Neutral atom logical qubit surface code decoder wave2",
            url="https://huggingface.co/papers/2612.99999",
            platforms=["hf_daily_papers", "hacker_news"],
            top_terms=["neutral", "atom", "logical", "qubit", "surface", "wave2"],
            trend_score=84.0,
        ),
        _make_cluster(
            cid="ext_cooling",
            title="Two-phase dielectric immersion cooling rack manifold wave3",
            url="https://lobste.rs/s/cool99",
            platforms=["lobsters", "hacker_news"],
            top_terms=["two-phase", "dielectric", "immersion", "cooling", "wave3"],
            trend_score=60.0,
        ),
    ]

    arxiv_1 = _make_db_item(
        1,
        title="Silicon photonics co-packaged optics optical interconnect wave1",
        url="https://arxiv.org/abs/2612.01001",
        source="arXiv",
        source_type="research",
        tech="Silicon photonics co-packaged optics wave1",
        bottleneck="Optical interconnect wave1",
        rel=9.5,
    )
    arxiv_2 = _make_db_item(
        2,
        title="Neutral atom logical qubit surface code decoder wave2",
        url="https://arxiv.org/abs/2612.01002",
        source="arXiv",
        source_type="research",
        tech="Neutral atom logical qubit surface code wave2",
        bottleneck="Surface code decoder wave2",
        rel=9.4,
    )
    weaker_blog = _make_db_item(
        3,
        title="Two-phase dielectric immersion cooling rack manifold wave3",
        url="https://otherblog.example.com/cooling-wave3",
        source="Other Tech Blog",
        source_type="rss",
        tech="Two-phase dielectric immersion cooling wave3",
        bottleneck="Rack manifold cooling wave3",
        rel=7.5,
    )

    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=[arxiv_1, arxiv_2, weaker_blog],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )

    ordered_ids = [m["db_item_id"] for m in res["matched_database_items"]]
    # Both unrelated strong arXiv breakthroughs must stay ahead of the weaker blog match
    assert ordered_ids == [1, 2, 3]


def test_arxiv_subcategories_collapse_and_progressive_fatigue_prevents_arxiv_flood() -> None:
    """arXiv sub-feeds (`arXiv / cs.AR`, `arXiv / cs.LG`, etc.) must collapse into one source family,
    exact arXiv<->HF Daily Papers mirrors must calibrate as `paper_mirror`, and progressive fatigue
    must stop 6/6 arXiv flooding in the top 6 results."""
    clusters = [
        _make_cluster(
            cid="ext_hf_mirror",
            title="Sparse FlashAttention4 kernel for Blackwell GPUs tok0",
            url="https://huggingface.co/papers/2612.11111",
            platforms=["hf_daily_papers"],
            top_terms=["sparse", "flashattention4", "kernel", "blackwell", "tok0"],
            trend_score=70.0,
            evidence_confidence=0.65,
        ),
        _make_cluster(
            cid="ext_c1",
            title="Optical silicon photonics chiplets interconnect tok1",
            url="https://github.com/org/c1",
            platforms=["github", "hacker_news"],
            top_terms=["optical", "silicon", "photonics", "chiplets", "tok1"],
            trend_score=86.0,
        ),
        _make_cluster(
            cid="ext_c2",
            title="Neutral atom logical qubit surface code tok2",
            url="https://github.com/org/c2",
            platforms=["github", "hacker_news"],
            top_terms=["neutral", "atom", "logical", "qubit", "tok2"],
            trend_score=85.0,
        ),
        _make_cluster(
            cid="ext_c3",
            title="Sub-4-bit KV-cache quantization inference tok3",
            url="https://github.com/org/c3",
            platforms=["github", "hacker_news"],
            top_terms=["sub-4-bit", "kv-cache", "quantization", "inference", "tok3"],
            trend_score=84.0,
        ),
        _make_cluster(
            cid="ext_c4",
            title="Glass core IC substrate thermal warpage tok4",
            url="https://github.com/org/c4",
            platforms=["github", "hacker_news"],
            top_terms=["glass", "core", "substrate", "warpage", "tok4"],
            trend_score=83.0,
        ),
        _make_cluster(
            cid="ext_c5",
            title="TSMC CoWoS-L reticle packaging capacity tok5",
            url="https://github.com/org/c5",
            platforms=["github", "hacker_news"],
            top_terms=["tsmc", "cowos-l", "reticle", "packaging", "tok5"],
            trend_score=78.0,
        ),
        _make_cluster(
            cid="ext_c6",
            title="HBM4 stacked DRAM bonding yield limits tok6",
            url="https://github.com/org/c6",
            platforms=["github", "hacker_news"],
            top_terms=["hbm4", "stacked", "dram", "bonding", "tok6"],
            trend_score=77.0,
        ),
    ]

    # 5 arXiv items across DIFFERENT subcategory strings (`arXiv / cs.AR`, `arXiv / quant-ph`, etc.)
    db_items = [
        _make_db_item(
            1,
            title="Sparse FlashAttention4 kernel for Blackwell GPUs tok0",
            url="https://arxiv.org/abs/2612.11111",
            source="arXiv / cs.LG",
            source_type="research",
            tech="Sparse FlashAttention4 Blackwell tok0",
            bottleneck="Blackwell kernel throughput tok0",
            rel=9.4,
        ),
        _make_db_item(
            2,
            title="Optical silicon photonics chiplets interconnect tok1",
            url="https://arxiv.org/abs/2612.22222",
            source="arXiv / cs.AR",
            source_type="research",
            tech="Optical silicon photonics chiplets tok1",
            bottleneck="Optical interconnect tok1",
            rel=9.4,
        ),
        _make_db_item(
            3,
            title="Neutral atom logical qubit surface code tok2",
            url="https://arxiv.org/abs/2612.33333",
            source="arXiv / quant-ph",
            source_type="research",
            tech="Neutral atom logical qubit tok2",
            bottleneck="Surface code decoding tok2",
            rel=9.3,
        ),
        _make_db_item(
            4,
            title="Sub-4-bit KV-cache quantization inference tok3",
            url="https://arxiv.org/abs/2612.44444",
            source="arXiv / cs.AI",
            source_type="research",
            tech="Sub-4-bit KV-cache quantization tok3",
            bottleneck="KV-cache quantization tok3",
            rel=9.2,
        ),
        _make_db_item(
            5,
            title="Glass core IC substrate thermal warpage tok4",
            url="https://arxiv.org/abs/2612.55555",
            source="arXiv / cond-mat",
            source_type="research",
            tech="Glass core IC substrate warpage tok4",
            bottleneck="Substrate warpage tok4",
            rel=9.1,
        ),
        # 2 non-arXiv specialist trade items with slightly lower trend_score (78, 77 vs 83-86)
        _make_db_item(
            6,
            title="TSMC CoWoS-L reticle packaging capacity tok5",
            url="https://semiengineering.com/cowos-tok5",
            source="Semiconductor Engineering",
            source_type="specialist_rss",
            tech="TSMC CoWoS-L reticle packaging tok5",
            bottleneck="CoWoS-L packaging capacity tok5",
            rel=9.0,
        ),
        _make_db_item(
            7,
            title="HBM4 stacked DRAM bonding yield limits tok6",
            url="https://trendforce.com/hbm4-tok6",
            source="TrendForce",
            source_type="specialist_rss",
            tech="HBM4 stacked DRAM bonding tok6",
            bottleneck="HBM4 bonding yield tok6",
            rel=8.9,
        ),
    ]

    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=db_items,
        embedding_engine=None,
        llm_client=None,
        max_matches=6,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )

    matches = res["matched_database_items"]
    top6_ids = [m["db_item_id"] for m in matches[:6]]
    # Both non-arXiv specialist trade items (#6, #7) must appear inside the top 6 instead of 5-6 arXiv!
    assert 6 in top6_ids[:4]
    assert 7 in top6_ids[:5]

    # Check that arXiv <-> HF Daily Papers exact same arXiv ID was tagged `paper_mirror` with I_gain < 1.0
    mirror = next((m for m in matches if m["db_item_id"] == 1), None)
    if mirror is not None:
        assert mirror["corroboration_type"] == "paper_mirror"
        assert mirror["information_gain"] < 1.0


def test_dense_zero_overlap_drift_guard_blocks_unrelated_physics_paper() -> None:
    """In dense mode, a 0.56-cosine unrelated pair with zero shared tokens must be filtered
    before reaching LLM verification, while a true conceptual match (>=0.64) still passes."""
    cluster = _make_cluster(
        cid="ext_local_llm",
        title="Local models are good enough now",
        url="https://news.ycombinator.com/item?id=12345",
        platforms=["hacker_news"],
        top_terms=["local", "models", "enough"],
        trend_score=80.0,
    )
    cluster.centroid_embedding = [1.0, 0.0]
    cluster.centroid_backend = "fake-dense"

    # Unrelated droplet paper with 0.56 cosine drift and zero lexical overlap
    droplet_paper = _make_db_item(
        1,
        title="Capillary viscous gravity scaling for droplet coalescence jumping",
        url="https://arxiv.org/abs/2612.77777",
        source="arXiv / physics.flu-dyn",
        source_type="research",
        tech="Droplet coalescence jumping",
        bottleneck="Capillary viscous scaling",
        rel=8.5,
    )
    # True conceptual paraphrase with zero exact word overlap but high semantic cosine (0.80)
    paraphrase_item = _make_db_item(
        2,
        title="On-device quantized inference reaches desktop parity",
        url="https://semiengineering.com/on-device-quantized-inference",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        tech="4-bit edge inference",
        bottleneck="Client RAM bandwidth",
        rel=8.8,
    )

    class FakeDenseEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            vecs = []
            for txt in texts:
                if "droplet" in txt.lower():
                    vecs.append([0.56, float(np.sqrt(1.0 - 0.56 ** 2))])
                else:
                    vecs.append([0.80, float(np.sqrt(1.0 - 0.80 ** 2))])
            return np.asarray(vecs, dtype=np.float32), "fake-dense"

    res = match_db_items_to_external_trends(
        external_trends=[cluster],
        db_items=[droplet_paper, paraphrase_item],
        embedding_engine=FakeDenseEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        dense_match_threshold=0.58,
        min_match_utility=32.0,
    )

    matched_ids = [m["db_item_id"] for m in res["matched_database_items"]]
    assert 1 not in matched_ids  # Droplet paper drift blocked before LLM
    assert 2 in matched_ids  # Strong conceptual paraphrase preserved


def test_mmr_handles_large_candidate_pool_fast_and_respects_max_matches() -> None:
    """Regression test for O(M^3) CPU spinlock: 1,500+ matching DB items must finish rapidly and cap output."""
    clusters = [
        _make_cluster(
            cid="ext_fast_1",
            title="TSMC CoWoS-L interposer warpage yield bottleneck",
            url="https://github.com/org/cowos-yield",
            platforms=["github", "hacker_news"],
            top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
            trend_score=85.0,
        ),
        _make_cluster(
            cid="ext_fast_2",
            title="SGLang FP4 disaggregated KV-cache serving engine",
            url="https://github.com/org/sglang-fp4",
            platforms=["github", "hacker_news"],
            top_terms=["sglang", "fp4", "disaggregated", "kv-cache", "serving"],
            trend_score=82.0,
        ),
    ]

    db_items = [
        _make_db_item(
            i,
            title=(
                f"TSMC CoWoS-L interposer warpage yield analysis #{i}"
                if i % 2 == 0
                else f"SGLang FP4 disaggregated KV-cache benchmark #{i}"
            ),
            url=f"https://semiengineering.com/article-{i}",
            source="Semiconductor Engineering" if i % 2 == 0 else "arXiv",
            tech="TSMC CoWoS-L interposer" if i % 2 == 0 else "SGLang FP4 KV-cache",
            bottleneck="CoWoS-L warpage yield" if i % 2 == 0 else "KV-cache bandwidth",
            rel=9.0,
        )
        for i in range(1, 1501)
    ]

    t0 = time.monotonic()
    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=db_items,
        embedding_engine=None,
        llm_client=None,
        max_matches=12,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )
    elapsed = time.monotonic() - t0

    assert res["has_viral_db_matches"] == "YES"
    assert res["matched_count"] == 12
    assert elapsed < 5.0


def test_mmr_stops_when_active_llm_verification_budget_is_exhausted() -> None:
    """When an LLM provider is active, Track 2A must stop after max_llm_verifications instead of appending unverified tail rows."""
    cluster = _make_cluster(
        cid="ext_llm_cap",
        title="TSMC CoWoS-L interposer warpage yield limits",
        url="https://github.com/org/cowos-cap",
        platforms=["github", "hacker_news"],
        top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
        trend_score=85.0,
    )
    db_items = [
        _make_db_item(
            i,
            title=f"TSMC CoWoS-L interposer warpage yield report #{i}",
            url=f"https://semiengineering.com/cowos-report-{i}",
            source="Semiconductor Engineering",
            tech="TSMC CoWoS-L interposer",
            bottleneck="CoWoS-L interposer warpage yield",
            rel=9.2,
        )
        for i in range(1, 26)
    ]

    llm_calls = 0

    class CountingAcceptSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            nonlocal llm_calls
            llm_calls += 1
            payload = {
                "is_true_match": True,
                "match_type": "direct",
                "rationale": "Direct CoWoS-L yield match",
                "x_hook": "CoWoS-L yield hook.",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": json.dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=CountingAcceptSession(),
        max_retries=1,
    )

    res = match_db_items_to_external_trends(
        external_trends=[cluster],
        db_items=db_items,
        embedding_engine=None,
        llm_client=llm,
        max_llm_verifications=5,
        max_matches=15,
        min_match_utility=32.0,
    )

    assert llm_calls == 5
    assert res["matched_count"] == 5
    assert all(m["llm_verified"] is True for m in res["matched_database_items"])


def test_previral_soft_hn_source_asymmetry_calibration() -> None:
    """HN items remain eligible in Track 2B but carry softer asymmetry than primary/specialist sources."""
    hn_item = _make_db_item(
        1,
        title="Show HN: New CUDA FP4 runtime",
        url="https://news.ycombinator.com/item?id=99",
        source="Hacker News",
    )
    arxiv_item = _make_db_item(
        2,
        title="Sub-4-Bit KV-Cache Paper",
        url="https://arxiv.org/abs/2612.01234",
        source="arXiv / cs.AR",
        source_type="research",
    )
    semi_item = _make_db_item(
        3,
        title="CoWoS-L Warpage Analysis",
        url="https://semiengineering.com/cowos-l",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
    )
    mainstream_item = _make_db_item(
        4,
        title="Big Tech AI Roundup",
        url="https://techcrunch.com/ai-roundup",
        source="TechCrunch",
    )

    assert _score_source_asymmetry(arxiv_item)[0] == 9.0
    assert _score_source_asymmetry(semi_item)[0] == 7.5
    assert _score_source_asymmetry(hn_item)[0] == 2.5
    assert _score_source_asymmetry(mainstream_item)[0] == 1.5
