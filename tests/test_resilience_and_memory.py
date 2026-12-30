"""Unit tests for LLM/embedding auth circuit breakers and sparse TF-IDF memory optimization."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends, select_previral_standalone_picks
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_matrix,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _sample_cluster(idx: int = 1) -> ExternalTrendCluster:
    now_iso = datetime.now(timezone.utc).isoformat()
    sig = ExternalSignal(
        signal_id=f"sig_{idx}",
        platform="hacker_news",
        source_name="Hacker News",
        url=f"https://example.com/trend-{idx}",
        title=f"TSMC CoWoS-L interposer warpage yield bottleneck #{idx}",
        summary="Semiconductor advanced packaging warpage discussion.",
        published_at_utc=now_iso,
        fetched_at_utc=now_iso,
        score=120.0,
        comments=45.0,
        age_hours=2.0,
    )
    return ExternalTrendCluster(
        cluster_id=f"ext_{idx}",
        label=sig.title,
        signals=[sig],
        platforms=["hacker_news"],
        trend_score=75.0,
        top_terms=["tsmc", "cowos-l", "warpage", "interposer"],
    )


def _sample_db_item(idx: int = 1) -> BotDBItem:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    return BotDBItem(
        bot_name="ai_hardware",
        item_id=idx,
        composite_id=f"ai_hardware:{idx}",
        url=f"https://semiengineering.com/cowos-warpage-{idx}",
        title=f"3.5x Reticle TSMC CoWoS-L Interposer Warpage Cuts Yield 18% (#{idx})",
        source="Semiconductor Engineering",
        source_type="rss",
        published_at=now_iso,
        domain="Advanced Packaging",
        bottleneck_addressed="CoWoS-L interposer warpage yield ceiling",
        specific_tech="TSMC CoWoS-L 3.5x reticle",
        relevance_score=9.2,
        why_it_matters="Warpage above 3.5x reticle caps GPU packaging yield.",
        thesis="Packaging yield limits AI cluster supply.",
        raw_summary="FEA analysis of CoWoS-L warpage.",
    )


def test_openrouter_401_trips_circuit_breaker_after_single_call() -> None:
    """An expired OpenRouter key (HTTP 401) must trip after 1 call, fail closed in Track 2A
    (holding unverified candidates for Telegram reporting instead of auto-publishing), and
    avoid spamming all 24 pipeline calls."""
    calls: list[str] = []

    class ExpiredOpenRouterSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            calls.append(url)
            return _DummyResponse(401, {"error": {"message": "API key expired.", "code": 401}})

    client = DualLLMClient(
        provider="openrouter",
        fallback_provider="gemini",
        openrouter_api_key="expired_key",
        gemini_api_key="",  # Missing fallback key, mirroring production logs
        session=ExpiredOpenRouterSession(),
        max_retries=3,
        auth_cooldown_seconds=3600.0,
    )

    # Simulate 8 trend analyses + 15 DB match verifications + 1 pre-viral scoring call
    for i in range(8):
        res = client.analyze_external_trend(_sample_cluster(i))
        assert res["mode"] == "fallback_deterministic"

    clusters = [_sample_cluster(1)]
    items = [_sample_db_item(i) for i in range(1, 5)]
    out2 = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=items,
        embedding_engine=None,
        llm_client=client,
        max_llm_verifications=15,
    )
    assert out2["has_viral_db_matches"] == "NO"
    assert out2["matched_count"] == 0
    assert out2["llm_verification_failure_count"] == len(items)
    assert all("HTTP 401" in f["error"] for f in out2["llm_verification_failures"])

    picks = select_previral_standalone_picks(db_items=items, llm_client=client, max_picks=2)
    assert len(picks) >= 1
    assert picks[0]["scoring_mode"] == "deterministic"

    # Only ONE HTTP call should ever have been made across the entire pipeline
    assert len(calls) == 1
    assert not client.has_available_provider()
    assert "disabled: HTTP 401" in client.active_label()


def test_openrouter_401_fails_over_and_routes_directly_to_gemini_thereafter() -> None:
    """When OpenRouter trips on 401 and Gemini has a valid key, subsequent calls go straight to Gemini."""
    calls: list[str] = []

    class FailoverSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            calls.append(url)
            if "openrouter.ai" in url:
                return _DummyResponse(401, {"error": {"message": "API key expired."}})
            return _DummyResponse(
                200,
                {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]},
            )

    client = DualLLMClient(
        provider="openrouter",
        fallback_provider="gemini",
        openrouter_api_key="expired_key",
        gemini_api_key="valid_gemini_key",
        session=FailoverSession(),
        max_retries=2,
        auth_cooldown_seconds=3600.0,
    )

    r1 = client.generate_json("sys", "usr1")
    r2 = client.generate_json("sys", "usr2")
    r3 = client.generate_json("sys", "usr3")

    assert r1 == {"ok": True}
    assert r2 == {"ok": True}
    assert r3 == {"ok": True}
    # Call 1 hits OpenRouter (401 -> trip) then Gemini (200); Calls 2 & 3 hit Gemini directly
    assert len(calls) == 4
    assert sum(1 for u in calls if "openrouter.ai" in u) == 1
    assert sum(1 for u in calls if "generativelanguage.googleapis.com" in u) == 3


def test_auth_circuit_breaker_recovers_after_cooldown_expires() -> None:
    calls: list[str] = []

    class RecoveringSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            calls.append(url)
            if len(calls) == 1:
                return _DummyResponse(402, {"error": {"message": "Insufficient credits"}})
            return _DummyResponse(200, {"choices": [{"message": {"content": '{"recovered": true}'}}]})

    client = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="or_key",
        session=RecoveringSession(),
        auth_cooldown_seconds=0.05,
    )

    assert client.generate_json("sys", "usr1") is None
    assert client.generate_json("sys", "usr2") is None  # Suppressed during cooldown
    assert len(calls) == 1

    time.sleep(0.06)
    assert client.generate_json("sys", "usr3") == {"recovered": True}
    assert len(calls) == 2


def test_embedding_engine_trips_on_401_and_skips_repeat_calls() -> None:
    calls: list[str] = []

    class UnauthorizedEmbedSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 45) -> _DummyResponse:
            calls.append(url)
            return _DummyResponse(401, {"error": {"message": "Invalid API key"}})

    engine = EmbeddingEngine(
        enable_embeddings=True,
        openrouter_api_key="bad_key",
        session=UnauthorizedEmbedSession(),
        auth_cooldown_seconds=3600.0,
    )

    mat1, backend1 = engine.embed_texts(["TSMC CoWoS", "NVIDIA HBM4"])
    mat2, backend2 = engine.embed_texts(["TSMC CoWoS", "NVIDIA HBM4"])

    assert mat1 is None and backend1 == "tfidf_bm25"
    assert mat2 is None and backend2 == "tfidf_bm25"
    assert len(calls) == 1


def test_sparse_tfidf_matches_dense_tfidf_cosine_similarity() -> None:
    """Sparse TF-IDF cosine matrix must numerically match dense TF-IDF dot products."""
    docs = [
        "TSMC CoWoS-L 3.5x reticle interposer warpage yield bottleneck",
        "SGLang FP4 disaggregated KV-cache serving throughput benchmark",
        "Molten salt small modular reactor passive decay heat stability",
        "TSMC advanced packaging CoWoS yield limits for 2027 AI GPUs",
        "Rust PostgreSQL B-tree page layout heap tuple inspector",
        "",
    ]

    dense_mat, dense_idf, dense_tokens = compute_tfidf_matrix(docs)
    sparse_vecs, sparse_idf, sparse_tokens = compute_tfidf_sparse(docs)

    assert dense_idf == sparse_idf
    assert dense_tokens == sparse_tokens

    expected = np.clip(dense_mat[:2] @ dense_mat[2:].T, 0.0, 1.0)
    actual = sparse_cosine_similarity_matrix(sparse_vecs[:2], sparse_vecs[2:])
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, atol=1e-5)
