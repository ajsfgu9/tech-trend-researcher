"""Unit tests for Average-Linkage Agglomerative Clustering, exact artifact cross-platform linking,
platform-scale fairness, OpenRouter embeddings (qwen/qwen3-embedding-8b default), and cluster centroid reuse."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal
from src.similarity import EmbeddingEngine
from src.state_store import StateStore
from src.trend_detector import _agglomerative_average_linkage, detect_external_trends


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def test_agglomerative_average_linkage_is_order_independent_and_fixes_seed_trap() -> None:
    """Post B (0.74 to fast Post A, 0.90 to slow Post C) must cluster with C, regardless of order."""
    sim = np.array(
        [
            [1.00, 0.74, 0.55],
            [0.74, 1.00, 0.90],
            [0.55, 0.90, 1.00],
        ],
        dtype=np.float32,
    )
    clusters = _agglomerative_average_linkage(sim, threshold=0.72)
    normalized = sorted(sorted(c) for c in clusters)
    assert normalized == [[0], [1, 2]]

    perm = [2, 0, 1]
    sim_perm = sim[np.ix_(perm, perm)]
    clusters_perm = _agglomerative_average_linkage(sim_perm, threshold=0.72)
    mapped_back = sorted(sorted(perm[i] for i in c) for c in clusters_perm)
    assert mapped_back == [[0], [1, 2]]


def test_exact_arxiv_id_links_paraphrased_hn_and_hf_daily_papers_into_one_cluster(tmp_path) -> None:
    """HN post linking arxiv.org/abs/<id> with a paraphrased title must merge with HF Daily Papers."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    signals = [
        ExternalSignal(
            signal_id="hn_paraphrase",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://arxiv.org/abs/2612.04567",
            title="Clever new trick bypasses memory stalls completely",
            summary="Interesting engineering discussion.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=140.0,
            comments=55.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_formal",
            platform="hf_daily_papers",
            source_name="Hugging Face Daily Papers",
            url="https://huggingface.co/papers/2612.04567",
            title="Compute-in-HBM Base-Die Architectures for Sub-4-Bit Autoregressive Decoding",
            summary="Full silicon simulation of stacked DRAM base-die logic.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=42.0,
            comments=8.0,
            age_hours=2.0,
        ),
    ]

    clusters = detect_external_trends(
        signals=signals,
        state_store=StateStore(str(tmp_path / "arxiv_link.db")),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        top_n=10,
    )

    assert len(clusters) == 1
    assert set(clusters[0].platforms) == {"hacker_news", "hf_daily_papers"}
    assert len(clusters[0].signals) == 2


def test_platform_fairness_cluster_lead_and_median_normalized_acceleration(tmp_path) -> None:
    """A #1 HF Daily Paper should lead a shared cluster over a mediocre HN post and score fairly on deltas."""
    now = datetime.now(timezone.utc)
    prev_iso = (now - timedelta(hours=1)).isoformat()
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    state_store = StateStore(str(tmp_path / "fair_state.db"))
    state_store.record_snapshot(
        signal_id="hf_top",
        platform="hf_daily_papers",
        observed_at_utc=prev_iso,
        score=8.0,
        comments=0.0,
        shares=0.0,
        engagement_total=8.0,
        engagement_rate_per_hour=4.0,
    )
    state_store.record_snapshot(
        signal_id="hn_mid",
        platform="hacker_news",
        observed_at_utc=prev_iso,
        score=40.0,
        comments=0.0,
        shares=0.0,
        engagement_total=40.0,
        engagement_rate_per_hour=20.0,
    )

    signals = [
        ExternalSignal(
            signal_id="hn_mid",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://news.ycombinator.com/item?id=101",
            title="SGLang FP4 disaggregated KV-cache latency benchmark",
            summary="Brief HN link on SGLang FP4 disaggregated KV-cache serving.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=80.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_high_1",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://news.ycombinator.com/item?id=102",
            title="Unrelated SQLite B-tree compaction internals zebra",
            summary="Database page compaction notes.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=160.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hn_high_2",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://news.ycombinator.com/item?id=103",
            title="Unrelated browser WebGPU shader compiler banjo",
            summary="Browser graphics pipeline story.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=240.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_low_1",
            platform="hf_daily_papers",
            source_name="Hugging Face Daily Papers",
            url="https://huggingface.co/papers/2612.00001",
            title="Protein folding diffusion benchmark alpha",
            summary="Biotech structure prediction.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=4.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_low_2",
            platform="hf_daily_papers",
            source_name="Hugging Face Daily Papers",
            url="https://huggingface.co/papers/2612.00002",
            title="Robotic manipulation tactile sensor policy",
            summary="Dexterous grasping paper.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=8.0,
            comments=0.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="hf_top",
            platform="hf_daily_papers",
            source_name="Hugging Face Daily Papers",
            url="https://huggingface.co/papers/2612.00003",
            title="SGLang FP4 disaggregated KV-cache latency paper",
            summary="Full benchmark of SGLang FP4 disaggregated KV-cache serving.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=12.0,
            comments=0.0,
            age_hours=2.0,
        ),
    ]

    clusters = detect_external_trends(
        signals=signals,
        state_store=state_store,
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        top_n=10,
    )
    shared = next(c for c in clusters if len(c.signals) == 2)
    assert shared.signals[0].signal_id == "hf_top"
    assert "paper" in shared.label.lower()


def test_openrouter_embedding_provider_ordering_cache_and_dim_retry(tmp_path) -> None:
    """OpenRouter embeddings sort by index, L2-normalize, retry HTTP 400 without dimensions, and cache."""
    requests_log: list[dict[str, Any]] = []

    class FakeOpenRouterEmbedSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 45) -> _DummyResponse:
            requests_log.append({"url": url, "headers": headers, "json": dict(json)})
            if "dimensions" in json:
                return _DummyResponse(400, {"error": {"message": "dimensions not supported"}})
            return _DummyResponse(
                200,
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": 1, "embedding": [0.0, 3.0, 4.0]},
                        {"object": "embedding", "index": 0, "embedding": [3.0, 4.0, 0.0]},
                    ],
                },
            )

    store = StateStore(str(tmp_path / "or_embed.db"))
    engine = EmbeddingEngine(
        state_store=store,
        enable_embeddings=True,
        provider="openrouter",
        openrouter_api_key="or_test_key",
        openrouter_model="baai/bge-m3",
        dimensions=768,
        session=FakeOpenRouterEmbedSession(),
    )

    mat1, backend1 = engine.embed_texts(["TSMC CoWoS-L", "SGLang FP4"])
    assert backend1 == "baai/bge-m3"
    assert mat1 is not None and mat1.shape == (2, 3)
    assert np.allclose(mat1[0], [0.6, 0.8, 0.0], atol=1e-5)
    assert np.allclose(mat1[1], [0.0, 0.6, 0.8], atol=1e-5)
    assert len(requests_log) == 2
    assert requests_log[0]["headers"]["Authorization"] == "Bearer or_test_key"

    mat2, backend2 = engine.embed_texts(["TSMC CoWoS-L", "SGLang FP4"])
    assert backend2 == "baai/bge-m3"
    assert mat2 is not None and np.allclose(mat1, mat2, atol=1e-5)
    assert len(requests_log) == 2


def test_openrouter_default_qwen_embedding_centroid_reuse_and_no_gemini_path(tmp_path, monkeypatch) -> None:
    """EmbeddingEngine defaults strictly to OpenRouter `qwen/qwen3-embedding-8b` (1536d) with zero
    Gemini embedding calls, reuses cluster centroids in Track 2A, and serves repeat cycles from cache."""
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("OPENROUTER_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)

    calls: list[tuple[str, str, int]] = []

    class OpenRouterOnlyEmbedSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 45) -> _DummyResponse:
            assert "generativelanguage.googleapis.com" not in url
            inputs = json.get("input") or []
            calls.append((url, str(json.get("model") or ""), len(inputs)))
            data = []
            for idx, txt in enumerate(inputs):
                low = txt.lower()
                vec = [1.0, 0.0, 0.0] if "cowos" in low else [0.0, 1.0, 0.0]
                data.append({"object": "embedding", "index": idx, "embedding": vec})
            return _DummyResponse(200, {"object": "list", "data": data})

    store = StateStore(str(tmp_path / "openrouter_default_embed.db"))
    default_engine = EmbeddingEngine(
        state_store=store,
        enable_embeddings=True,
        openrouter_api_key="or_paid_key",
        session=OpenRouterOnlyEmbedSession(),
    )
    assert default_engine.primary == "openrouter"
    assert default_engine.openrouter_model == "qwen/qwen3-embedding-8b"
    assert default_engine.dimensions == 1536

    # Passing unsupported provider="gemini" must coerce to openrouter (never hit Gemini)
    coerced_engine = EmbeddingEngine(
        state_store=store,
        enable_embeddings=True,
        provider="gemini",
        openrouter_api_key="or_paid_key",
        dimensions=3,
        session=OpenRouterOnlyEmbedSession(),
    )
    assert coerced_engine.primary == "openrouter"

    now_iso = datetime.now(timezone.utc).isoformat()
    signals = [
        ExternalSignal(
            signal_id="ext_1",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://example.com/cowos-1",
            title="TSMC CoWoS-L warpage yield limit",
            summary="Packaging yield limits.",
            published_at_utc=now_iso,
            fetched_at_utc=now_iso,
            score=100.0,
            comments=20.0,
            age_hours=2.0,
        ),
        ExternalSignal(
            signal_id="ext_2",
            platform="github",
            source_name="GitHub Velocity",
            url="https://github.com/org/cowos-sim",
            title="CoWoS-L thermomechanical simulator",
            summary="CoWoS warpage modeling.",
            published_at_utc=now_iso,
            fetched_at_utc=now_iso,
            score=50.0,
            comments=5.0,
            age_hours=2.0,
        ),
    ]
    db_items = [
        BotDBItem(
            bot_name="ai_hardware",
            item_id=1,
            composite_id="ai_hardware:1",
            url="https://semiengineering.com/cowos-warpage",
            title="TSMC CoWoS-L Interposer Warpage",
            source="Semiconductor Engineering",
            source_type="rss",
            published_at=now_iso,
            domain="Advanced Packaging",
            bottleneck_addressed="CoWoS-L warpage",
            specific_tech="TSMC CoWoS-L",
            relevance_score=9.2,
            why_it_matters="Caps yield.",
            thesis="Packaging bottleneck.",
            raw_summary="FEA study.",
        )
    ]

    clusters = detect_external_trends(
        signals=signals,
        state_store=store,
        embedding_engine=coerced_engine,
        top_n=10,
    )
    assert len(clusters) == 1
    assert clusters[0].centroid_backend == "qwen/qwen3-embedding-8b"
    assert clusters[0].centroid_embedding is not None

    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=db_items,
        embedding_engine=coerced_engine,
        llm_client=None,
    )
    assert res["has_viral_db_matches"] == "YES"
    assert res["similarity_backend"] == "qwen/qwen3-embedding-8b"
    assert [cnt for _, _, cnt in calls] == [2, 1]
    assert all(model == "qwen/qwen3-embedding-8b" for _, model, _ in calls)

    calls.clear()
    clusters_2 = detect_external_trends(
        signals=signals,
        state_store=store,
        embedding_engine=coerced_engine,
        top_n=10,
    )
    res_2 = match_db_items_to_external_trends(
        external_trends=clusters_2,
        db_items=db_items,
        embedding_engine=coerced_engine,
        llm_client=None,
    )
    assert res_2["has_viral_db_matches"] == "YES"
    assert calls == []
