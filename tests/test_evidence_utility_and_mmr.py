"""Unit tests for dependence-discounted Empirical-Bayes evidence confidence, continuous
Information-Gain Match Utility, full-corpus on-the-fly topic/cluster MMR (zero publisher bias,
pool truncation, or hard cluster bans), Empirical-Bayes cluster precision discounting, exact
artifact linking, and non-restrictive breakout preservation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from json import dumps  # the stubs' `json` argument hides the module
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster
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
            comments=20.0,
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
            comments=25.0,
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
            comments=20.0,
            age_hours=2.0,
        ),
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
            comments=1.0,
            age_hours=2.0,
        ),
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
            comments=150.0,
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

    assert clusters[0].cluster_id == mega.cluster_id
    assert mega.evidence_confidence >= 0.85
    assert mega.trend_score >= 40.0

    assert weak.evidence_confidence <= 0.20
    assert weak.trend_score <= 8.0


def test_dependence_discounted_noisy_or_handles_duplicates_syndication_and_same_paper_across_platforms(tmp_path) -> None:
    """Same-platform duplicates/syndicated articles must NOT inflate Noisy-OR confidence,
    and the same underlying paper across multiple platforms must produce strictly lower
    confidence, N_eff, and trend_score than genuinely independent stories with identical engagement."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    dup_signals = [
        ExternalSignal(
            signal_id="hn_dup_1",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://arxiv.org/abs/2612.33333",
            title="Compute-in-HBM Base Die Architecture Cuts Decode Energy 40%",
            summary="Compute-in-HBM base die simulation and energy breakdown.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_dup_2",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://arxiv.org/pdf/2612.33333",
            title="Compute-in-HBM Base Die Architecture Cuts Decode Energy 40%",
            summary="PDF mirror of Compute-in-HBM base die simulation.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_syndicated_3",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://yahoo.example.com/syndicated-chbm-copy",
            title="Compute-in-HBM Base Die Architecture Cuts Decode Energy 40%",
            summary="Syndicated copy of Compute-in-HBM base die simulation.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
    ]
    dup_clusters = detect_external_trends(
        signals=dup_signals,
        state_store=StateStore(str(tmp_path / "dup_state.db")),
        embedding_engine=None,
        top_n=10,
    )
    assert len(dup_clusters) == 1
    assert dup_clusters[0].effective_evidence_count == 1.0
    assert abs(dup_clusters[0].evidence_confidence - 0.50) < 0.01

    same_paper_cross = [
        ExternalSignal(
            signal_id="hn_paper",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://arxiv.org/abs/2612.44444",
            title="Compute-in-HBM Base Die Cuts Decode Energy 40%",
            summary="HN thread on Compute-in-HBM paper.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_paper",
            platform="hf_daily_papers",
            source_name="Hugging Face Daily Papers",
            url="https://huggingface.co/papers/2612.44444",
            title="Compute-in-HBM Base Die Cuts Decode Energy 40%",
            summary="HF Daily Papers mirror of Compute-in-HBM paper.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
    ]
    mirror_clusters = detect_external_trends(
        signals=same_paper_cross,
        state_store=StateStore(str(tmp_path / "mirror_state.db")),
        embedding_engine=None,
        top_n=10,
    )
    assert len(mirror_clusters) == 1
    assert mirror_clusters[0].effective_evidence_count == 1.45
    assert 0.60 < mirror_clusters[0].evidence_confidence < 0.67

    indep_cross = [
        ExternalSignal(
            signal_id="hn_blog",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://semiengineering.com/chbm-thermal-analysis",
            title="Thermal Modeling of Compute-in-HBM Base-Die Stacks for 2027 Accelerators",
            summary="Independent packaging thermal study on Compute-in-HBM stacks.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="gh_sim",
            platform="github",
            source_name="GitHub Velocity",
            url="https://github.com/open-silicon/chbm-sim",
            title="chbm-sim: Open RTL Simulator for Compute-in-HBM Base-Die Stacks",
            summary="Open-source simulator benchmarking Compute-in-HBM accelerator decode throughput.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=25.0,
            comments=0.0,
            age_hours=2.0,
        ),
    ]
    indep_clusters = detect_external_trends(
        signals=indep_cross,
        state_store=StateStore(str(tmp_path / "indep_state.db")),
        embedding_engine=None,
        top_n=10,
    )
    assert len(indep_clusters) == 1
    assert indep_clusters[0].effective_evidence_count == 2.0
    assert abs(indep_clusters[0].evidence_confidence - 0.75) < 0.01
    assert indep_clusters[0].evidence_confidence > mirror_clusters[0].evidence_confidence > dup_clusters[0].evidence_confidence
    assert indep_clusters[0].trend_score > mirror_clusters[0].trend_score > dup_clusters[0].trend_score
    assert indep_clusters[0].trend_score - mirror_clusters[0].trend_score >= 8.0


def test_utility_sinks_weak_show_hn_self_echo_but_preserves_mid_and_mega_exclusive_breakouts() -> None:
    """Weak Show HN self-echoes drop below min_match_utility, specialist matches rank #1,
    and both mid-strong and mega HN-exclusive breakouts survive without quadratic double-damping."""
    weak_hn_cluster = _make_cluster(
        cid="ext_weak_show",
        title="Show HN: Tiny prompt router wrapper xyz1",
        url="https://example.com/tiny-router",
        platforms=["hacker_news"],
        top_terms=["tiny", "prompt", "router", "wrapper", "xyz1"],
        trend_score=18.0,
        evidence_confidence=0.15,
    )
    mid_hn_cluster = _make_cluster(
        cid="ext_mid_hn",
        title="Show HN: Zero-copy NVMe tensor loader for multi-GPU MoE training",
        url="https://github.com/org/nvme-tensor-loader",
        platforms=["hacker_news"],
        top_terms=["zero-copy", "nvme", "tensor", "loader", "multi-gpu"],
        trend_score=50.0,
        evidence_confidence=0.75,
    )
    mega_hn_cluster = _make_cluster(
        cid="ext_mega_hn",
        title="Show HN: Open-source FP4 Triton kernel doubles Blackwell throughput",
        url="https://github.com/org/open-fp4-triton",
        platforms=["hacker_news"],
        top_terms=["fp4", "triton", "kernel", "blackwell", "throughput"],
        trend_score=82.0,
        evidence_confidence=0.92,
    )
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

    assert 1 not in ids
    assert res["filtered_low_utility_count"] >= 1
    assert ids[0] == 4
    assert matches[0]["corroboration_type"] == "cross_source"
    assert matches[0]["information_gain"] == 1.0
    assert 3 in ids
    assert 2 in ids
    mega_match = next(m for m in matches if m["db_item_id"] == 3)
    mid_match = next(m for m in matches if m["db_item_id"] == 2)
    assert matches[0]["match_utility_score"] > mega_match["match_utility_score"] > mid_match["match_utility_score"]


def test_online_mmr_diversifies_same_cluster_and_smoothly_yields_on_llm_rejection() -> None:
    """After an LLM rejection on cluster A, Empirical-Bayes cluster precision yields to
    unrejected cluster B first, then loops back to verify and accept the remaining valid
    items on cluster A without permanently banning them."""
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
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": dumps(payload)}}]})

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
    assert ordered_ids == [4, 2, 3]


def test_empirical_bayes_cluster_precision_prevents_hub_starvation_and_recovers_hidden_match() -> None:
    """Cap-free Empirical-Bayes cluster precision (`w_prec = (3 + A) / (3 + A + R)`):
    1) Prevents a noisy hub cluster (`sculta`) from starving other live clusters (`cowos`).
    2) NEVER permanently deletes remaining candidates: if a valid match sits behind 3 false
       positives on the same cluster and LLM budget remains, it is still recovered."""
    hub_cluster = _make_cluster(
        cid="ext_sculta_hub",
        title="wrong-nebula/sculta: pure-Rust 3D B-rep modeling engine for AI agents",
        url="https://github.com/wrong-nebula/sculta",
        platforms=["github", "hacker_news"],
        top_terms=["sculta", "rust", "3d", "b-rep", "modeling", "agent"],
        trend_score=95.0,
    )
    real_cluster = _make_cluster(
        cid="ext_cowos_real",
        title="TSMC CoWoS-L 3.5x reticle interposer warpage packaging yield",
        url="https://news.ycombinator.com/item?id=99001",
        platforms=["hacker_news"],
        top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
        trend_score=62.0,
    )

    # 3 higher-relevance false positives on hub_cluster + 1 genuine hidden match (#4) on hub_cluster
    # + 1 genuine match (#99) on real_cluster
    db_items = [
        _make_db_item(
            i,
            title=f"Pure-Rust sculta 3D agent wrapper false positive #{i}",
            url=f"https://example.com/fake-sculta-{i}",
            source="Tech Blog",
            tech="sculta rust 3d b-rep modeling",
            bottleneck="agent modeling",
            rel=9.8 - 0.1 * i,
        )
        for i in range(1, 4)
    ]
    db_items.append(
        _make_db_item(
            4,
            title="Headless Pure-Rust B-Rep CAD Kernel for sculta 3D Modeling Benchmark",
            url="https://example.com/real-sculta-cad-kernel",
            source="Systems Engineering",
            tech="sculta rust 3d b-rep modeling",
            bottleneck="3D B-rep CAD kernel precision",
            rel=8.4,
        )
    )
    db_items.append(
        _make_db_item(
            99,
            title="Finite-Element Analysis of TSMC CoWoS-L 3.5x Reticle Interposer Warpage Yield",
            url="https://semiengineering.com/cowos-l-real-match",
            source="Semiconductor Engineering",
            tech="TSMC CoWoS-L 3.5x reticle interposer",
            bottleneck="CoWoS-L interposer warpage yield",
            rel=8.8,
        )
    )

    check_order: list[str] = []

    class PrecisionTestLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompt = json["messages"][1]["content"]
            if "false positive #" in prompt.lower():  # the item titles; the prompt itself says "false positive"
                check_order.append("hub_reject")
                payload = {
                    "is_true_match": False,
                    "match_type": "none",
                    "rationale": "Generic agent overlap with 3D modeling engine.",
                }
            elif "real-sculta" in prompt.lower() or "cad kernel" in prompt.lower():
                check_order.append("hub_real_accept")
                payload = {
                    "is_true_match": True,
                    "match_type": "direct",
                    "rationale": "Genuine B-rep 3D CAD kernel benchmark for sculta.",
                }
            else:
                check_order.append("cowos_accept")
                payload = {
                    "is_true_match": True,
                    "match_type": "direct",
                    "rationale": "Direct CoWoS-L warpage match.",
                }
            return _DummyResponse(200, {"choices": [{"message": {"content": dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=PrecisionTestLLMSession(),
        max_retries=1,
    )

    res = match_db_items_to_external_trends(
        external_trends=[hub_cluster, real_cluster],
        db_items=db_items,
        embedding_engine=None,
        llm_client=llm,
        max_llm_verifications=6,
        max_matches=6,
        min_match_utility=32.0,
    )

    cowos_pos = check_order.index("cowos_accept")
    assert cowos_pos <= 2
    assert "hub_real_accept" in check_order
    assert res["has_viral_db_matches"] == "YES"
    assert [m["db_item_id"] for m in res["matched_database_items"]] == [99, 4]


def test_dense_generic_term_overlap_and_fit_first_pairing_prevents_hub_hijacking() -> None:
    """In dense mode:
    1) Sharing only generic terms ('agent', 'model', 'engine') at 0.62 cosine is blocked before LLM.
    2) When a DB item clears the dense threshold on BOTH clusters (0.70 cosine to trend=92 hub
       AND 0.89 cosine to trend=55 vLLM cluster), fit-anchored pairing selects vLLM rather than
       letting the high-trend_score hub hijack the DB item."""
    hub_cluster = _make_cluster(
        cid="ext_hub_92",
        title="sculta: pure-Rust 3D modeling engine for AI agents",
        url="https://github.com/wrong-nebula/sculta",
        platforms=["github", "hacker_news"],
        top_terms=["sculta", "rust", "3d", "modeling", "agent", "engine"],
        trend_score=92.0,
    )
    hub_cluster.centroid_embedding = [1.0, 0.0, 0.0]
    hub_cluster.centroid_backend = "fake-3d"

    vllm_cluster = _make_cluster(
        cid="ext_vllm_55",
        title="vLLM speculative decoding cuts MoE serving latency",
        url="https://github.com/vllm-project/vllm",
        platforms=["github"],
        top_terms=["vllm", "speculative", "decoding", "moe", "latency"],
        trend_score=55.0,
    )
    # Unit vector with dot(vllm, hub) = 0.30 so a candidate can simultaneously have
    # dot(v, hub) = 0.70 (>= 0.68 zero-overlap gate!) and dot(v, vllm) = 0.891.
    vllm_cluster.centroid_embedding = [0.30, float(np.sqrt(1.0 - 0.30 ** 2)), 0.0]
    vllm_cluster.centroid_backend = "fake-3d"

    generic_overlap_item = _make_db_item(
        1,
        title="Autonomous AI agent inference model engine optimizer",
        url="https://arxiv.org/abs/2612.10001",
        source="arXiv / cs.AI",
        tech="agent model engine",
        bottleneck="agent scheduling",
        rel=9.5,
    )
    vllm_item = _make_db_item(
        2,
        title="vLLM speculative decoding drafts cut MoE latency 35%",
        url="https://arxiv.org/abs/2612.10002",
        source="arXiv / cs.LG",
        tech="vLLM speculative decoding",
        bottleneck="MoE decode latency",
        rel=8.4,
    )

    class HubSimEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            vecs = []
            for txt in texts:
                low = txt.lower()
                if "speculative" in low:
                    # Exact unit vector: dot(v, hub) = 0.70 >= 0.68; dot(v, vllm) = 0.891
                    vecs.append([0.70, float(np.sqrt(1.0 - 0.70 ** 2)), 0.0])
                else:
                    # 0.62 cosine to hub, 0.186 to vllm
                    vecs.append([0.62, 0.0, float(np.sqrt(1.0 - 0.62 ** 2))])
            return np.asarray(vecs, dtype=np.float32), "fake-3d"

    res = match_db_items_to_external_trends(
        external_trends=[hub_cluster, vllm_cluster],
        db_items=[generic_overlap_item, vllm_item],
        embedding_engine=HubSimEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        dense_match_threshold=0.58,
        min_match_utility=32.0,
    )

    matches = res["matched_database_items"]
    assert [m["db_item_id"] for m in matches] == [2]
    assert matches[0]["matched_cluster_id"] == "ext_vllm_55"


def test_full_corpus_mmr_has_zero_publisher_bias_across_distinct_breakouts_and_marks_the_same_paper() -> None:
    """When one research venue (arXiv) genuinely produces 4 distinct higher-impact breakthroughs,
    all 4 stay ahead of lower-impact items from other publishers — while the same paper on Hugging
    Face Daily Papers is no second source (`self_echo`)."""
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
            trend_score=88.0,
        ),
        _make_cluster(
            cid="ext_c2",
            title="Neutral atom logical qubit surface code tok2",
            url="https://github.com/org/c2",
            platforms=["github", "hacker_news"],
            top_terms=["neutral", "atom", "logical", "qubit", "tok2"],
            trend_score=87.0,
        ),
        _make_cluster(
            cid="ext_c3",
            title="Sub-4-bit KV-cache quantization inference tok3",
            url="https://github.com/org/c3",
            platforms=["github", "hacker_news"],
            top_terms=["sub-4-bit", "kv-cache", "quantization", "inference", "tok3"],
            trend_score=86.0,
        ),
        _make_cluster(
            cid="ext_c4",
            title="Glass core IC substrate thermal warpage tok4",
            url="https://github.com/org/c4",
            platforms=["github", "hacker_news"],
            top_terms=["glass", "core", "substrate", "warpage", "tok4"],
            trend_score=85.0,
        ),
        _make_cluster(
            cid="ext_c5",
            title="TSMC CoWoS-L reticle packaging capacity tok5",
            url="https://github.com/org/c5",
            platforms=["github", "hacker_news"],
            top_terms=["tsmc", "cowos-l", "reticle", "packaging", "tok5"],
            trend_score=70.0,
        ),
    ]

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
            rel=9.5,
        ),
        _make_db_item(
            3,
            title="Neutral atom logical qubit surface code tok2",
            url="https://arxiv.org/abs/2612.33333",
            source="arXiv / quant-ph",
            source_type="research",
            tech="Neutral atom logical qubit tok2",
            bottleneck="Surface code decoding tok2",
            rel=9.4,
        ),
        _make_db_item(
            4,
            title="Sub-4-bit KV-cache quantization inference tok3",
            url="https://arxiv.org/abs/2612.44444",
            source="arXiv / cs.AI",
            source_type="research",
            tech="Sub-4-bit KV-cache quantization tok3",
            bottleneck="KV-cache quantization tok3",
            rel=9.3,
        ),
        _make_db_item(
            5,
            title="Glass core IC substrate thermal warpage tok4",
            url="https://arxiv.org/abs/2612.55555",
            source="arXiv / cond-mat",
            source_type="research",
            tech="Glass core IC substrate warpage tok4",
            bottleneck="Substrate warpage tok4",
            rel=9.2,
        ),
        _make_db_item(
            6,
            title="TSMC CoWoS-L reticle packaging capacity tok5",
            url="https://semiengineering.com/cowos-tok5",
            source="Semiconductor Engineering",
            source_type="specialist_rss",
            tech="TSMC CoWoS-L reticle packaging tok5",
            bottleneck="CoWoS-L packaging capacity tok5",
            rel=8.0,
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
    ordered_ids = [m["db_item_id"] for m in matches]
    assert ordered_ids[:4] == [2, 3, 4, 5]
    assert 6 in ordered_ids

    mirror = next(m for m in matches if m["db_item_id"] == 1)
    assert mirror["corroboration_type"] == "self_echo"
    assert mirror["information_gain"] < 1.0


def test_track2a_weighs_repeats_and_same_platform_stories_alike_on_every_site() -> None:
    """The same thing seen again, or another story on the same platform, gets the same factor whichever site it is on.
    Hugging Face Daily Papers lists papers from arXiv, so the two are one place."""
    sites = {
        "hacker_news": ("Hacker News Newest", "https://news.ycombinator.com/item?id=2612111{}", ""),
        "github": ("GitHub Trending", "https://github.com/org/flash{}", ""),
        "github_releases": ("GitHub Trending", "https://github.com/org/flash{}", ""),
        "hf_trending_models": ("Hugging Face Models", "https://huggingface.co/org/flash{}", ""),
        "hf_trending_spaces": ("Hugging Face Models", "https://huggingface.co/org/flash{}", ""),
        "hf_daily_papers": ("arXiv / cs.LG", "https://arxiv.org/abs/2612.1111{}", "https://huggingface.co/papers/2612.1111{}"),
    }
    for platform, (source, item_url, trend_url) in sites.items():
        trend = _make_cluster(
            cid="t",
            title="Sparse FlashAttention4 kernel for Blackwell GPUs",
            url=(trend_url or item_url).format(1),
            platforms=[platform],
            top_terms=["sparse", "flashattention4", "kernel", "blackwell"],
            trend_score=90.0,
            evidence_confidence=0.5,
        )
        titles = ("FlashAttention4 goes sparse on Blackwell GPUs", "A sparse Blackwell kernel that beats FlashAttention4")
        items = [
            _make_db_item(n, title=t, url=item_url.format(n), source=source, tech="Sparse FlashAttention4 kernel Blackwell")
            for n, t in enumerate(titles, 1)
        ]
        res = match_db_items_to_external_trends(
            external_trends=[trend], db_items=items, embedding_engine=None, llm_client=None, max_matches=5, min_match_utility=1.0
        )
        got = {m["db_item_id"]: (m["corroboration_type"], m["information_gain"]) for m in res["matched_database_items"]}
        assert got == {1: ("self_echo", 0.4), 2: ("same_platform_related", 0.765)}, platform


def test_exact_arxiv_id_catches_paraphrased_external_trend_in_track2a() -> None:
    """Paraphrased external headline pointing to the same arXiv ID must match DB paper directly."""
    cluster = _make_cluster(
        cid="ext_paraphrase_arxiv",
        title="Wild new memory stacking trick eliminates decode stalls",
        url="https://arxiv.org/abs/2612.88888",
        platforms=["hacker_news", "github"],
        top_terms=["wild", "stacking", "trick", "eliminates", "stalls"],
        trend_score=84.0,
    )
    db_paper = _make_db_item(
        1,
        title="Compute-in-HBM Base-Die Architecture for Sub-4-Bit Transformers",
        url="https://arxiv.org/abs/2612.88888",
        source="arXiv / cs.AR",
        source_type="research",
        tech="cHBM base-die logic",
        bottleneck="Autoregressive weight streaming",
        rel=9.4,
    )

    res = match_db_items_to_external_trends(
        external_trends=[cluster],
        db_items=[db_paper],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=32.0,
    )

    assert res["has_viral_db_matches"] == "YES"
    m = res["matched_database_items"][0]
    assert m["db_item_id"] == 1
    assert m["combined_match_score"] >= 95.0
    assert m["corroboration_type"] == "cross_source"


def test_exact_artifact_matching_normalizes_http_www_and_ignores_blank_urls() -> None:
    """Exact URL matching collapses http/https/www/trailing-slash mirrors and never matches blank URLs."""
    mirror_cluster = _make_cluster(
        cid="ext_www_mirror",
        title="Wild new optical chiplet packaging result shocks foundry engineers",
        url="http://www.semiengineering.com/glass-core-interposer-study/",
        platforms=["hacker_news", "github"],
        top_terms=["wild", "optical", "foundry", "engineers"],
        trend_score=84.0,
    )
    blank_url_cluster = _make_cluster(
        cid="ext_blank_url",
        title="Unrelated gardening newsletter roundup",
        url="   ",
        platforms=["hacker_news"],
        top_terms=["gardening", "newsletter", "roundup"],
        trend_score=80.0,
    )
    db_article = _make_db_item(
        1,
        title="Thermomechanical Reliability of TGV Glass Core Substrates at 120mm Panel Scale",
        url="https://semiengineering.com/glass-core-interposer-study",
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        tech="TGV glass core substrate",
        bottleneck="Co-planarity warpage",
        rel=9.2,
    )
    db_unrelated = _make_db_item(
        2,
        title="Quantum Cryogenic Dilutor Wiring Attenuation Budget",
        url="https://arxiv.org/abs/2612.90001",
        source="arXiv / quant-ph",
        source_type="research",
        tech="Cryo coaxial wiring",
        bottleneck="Thermal load at 10 mK stage",
        rel=9.0,
    )

    res = match_db_items_to_external_trends(
        external_trends=[mirror_cluster, blank_url_cluster],
        db_items=[db_article, db_unrelated],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=32.0,
    )

    matches = res["matched_database_items"]
    assert [m["db_item_id"] for m in matches] == [1]
    assert matches[0]["combined_match_score"] >= 95.0
    assert matches[0]["matched_cluster_id"] == "ext_www_mirror"


def test_track2a_deduplicates_cross_bot_arxiv_variants_keeping_highest_utility() -> None:
    """When two upstream bots ingest `/abs/` and `/pdf/` of the same arXiv paper, Track 2A collapses
    them into a single match and retains the higher-utility record."""
    cluster = _make_cluster(
        cid="ext_chbm_paper",
        title="Compute-in-HBM base-die logic for sub-4-bit decoding",
        url="https://arxiv.org/abs/2612.70707",
        platforms=["hacker_news", "github"],
        top_terms=["compute-in-hbm", "base-die", "sub-4-bit", "decoding"],
        trend_score=86.0,
    )
    low_copy = _make_db_item(
        1,
        title="Compute-in-HBM Base-Die Logic for Sub-4-Bit Decoding",
        url="https://arxiv.org/abs/2612.70707",
        source="arXiv / cs.AR",
        source_type="research",
        tech="Compute-in-HBM base-die",
        bottleneck="Memory wall",
        rel=7.5,
    )
    high_copy = _make_db_item(
        2,
        title="Compute-in-HBM Base-Die Logic for Sub-4-Bit Decoding",
        url="https://arxiv.org/pdf/2612.70707",
        source="arXiv / cs.LG",
        source_type="research",
        tech="Compute-in-HBM base-die",
        bottleneck="Autoregressive decode HBM bandwidth ceiling",
        rel=9.6,
    )

    res = match_db_items_to_external_trends(
        external_trends=[cluster],
        db_items=[low_copy, high_copy],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=32.0,
    )

    matches = res["matched_database_items"]
    assert len(matches) == 1
    assert matches[0]["db_item_id"] == 2
    assert matches[0]["db_relevance_score"] == 9.6


def test_dense_zero_overlap_drift_guard_blocks_unrelated_physics_paper() -> None:
    """In dense mode, a 0.56-cosine unrelated pair with zero shared tokens must be filtered
    before reaching LLM verification, while a true conceptual match (>=0.68) still passes."""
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
    assert 1 not in matched_ids
    assert 2 in matched_ids


def test_full_corpus_mmr_scales_to_3500_items_without_150_pool_truncation() -> None:
    """Full-corpus on-the-fly MMR must scan past index 200 across 3,500 items rapidly in both sparse & dense modes."""
    cluster_1 = _make_cluster(
        cid="ext_fast_1",
        title="TSMC CoWoS-L interposer warpage yield bottleneck",
        url="https://github.com/org/cowos-yield",
        platforms=["github", "hacker_news"],
        top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
        trend_score=90.0,
    )
    cluster_2 = _make_cluster(
        cid="ext_fast_2",
        title="SGLang FP4 disaggregated KV-cache serving engine",
        url="https://github.com/org/sglang-fp4",
        platforms=["github", "hacker_news"],
        top_terms=["sglang", "fp4", "disaggregated", "kv-cache", "serving"],
        trend_score=74.0,
    )

    db_items = [
        _make_db_item(
            i,
            title=f"TSMC CoWoS-L interposer warpage yield analysis #{i}",
            url=f"https://arxiv.org/abs/2612.{i:05d}",
            source="arXiv / cs.AR",
            tech="TSMC CoWoS-L interposer",
            bottleneck="CoWoS-L warpage yield",
            rel=9.5,
        )
        for i in range(1, 3500)
    ]
    db_items.append(
        _make_db_item(
            3500,
            title="SGLang FP4 disaggregated KV-cache serving engine breakthrough",
            url="https://github.com/sgl-project/sglang-fp4-release",
            source="GitHub Releases",
            tech="SGLang FP4 disaggregated KV-cache",
            bottleneck="KV-cache HBM bandwidth",
            rel=8.5,
        )
    )

    t0 = time.monotonic()
    res_sparse = match_db_items_to_external_trends(
        external_trends=[cluster_1, cluster_2],
        db_items=db_items,
        embedding_engine=None,
        llm_client=None,
        max_matches=6,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )
    elapsed_sparse = time.monotonic() - t0
    assert res_sparse["matched_count"] == 6
    assert elapsed_sparse < 5.0
    # First here, not second: 3,499 near-identical titles make their shared words worth little to TF-IDF
    assert res_sparse["matched_database_items"][0]["db_item_id"] == 3500

    vec_c1 = [1.0] + [0.0] * 63
    vec_c2 = [0.0, 1.0] + [0.0] * 62
    cluster_1.centroid_embedding = vec_c1
    cluster_1.centroid_backend = "fake-64d"
    cluster_2.centroid_embedding = vec_c2
    cluster_2.centroid_backend = "fake-64d"

    class FastDenseEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            mat = np.zeros((len(texts), 64), dtype=np.float32)
            for idx, txt in enumerate(texts):
                if "sglang" in txt.lower():
                    mat[idx, 1] = 1.0
                else:
                    mat[idx, 0] = 1.0
            return mat, "fake-64d"

    t1 = time.monotonic()
    res_dense = match_db_items_to_external_trends(
        external_trends=[cluster_1, cluster_2],
        db_items=db_items,
        embedding_engine=FastDenseEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        max_matches=6,
        min_match_utility=32.0,
        mmr_lambda=0.72,
    )
    elapsed_dense = time.monotonic() - t1
    assert res_dense["matched_count"] == 6
    assert elapsed_dense < 5.0
    assert res_dense["matched_database_items"][1]["db_item_id"] == 3500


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
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": dumps(payload)}}]})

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
