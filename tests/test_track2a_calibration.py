"""Unit tests for Track 2A model-aware dense auto-calibration, StateStore persistence,
clamped MAD threshold gates, and bounded residual specific-term bonus."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.matcher import (
    CALIBRATION_ENTRY_MAX,
    CALIBRATION_ENTRY_MIN,
    CALIBRATION_SIGMA_FLOOR,
    RESIDUAL_LEXICAL_BONUS_WEIGHT,
    _compute_specific_lexical_overlap,
    _effective_match_fit,
    _estimate_dense_background,
    _resolve_dense_calibration,
    match_db_items_to_external_trends,
)
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster
from src.state_store import StateStore


def _make_cluster(
    cid: str,
    title: str,
    url: str,
    top_terms: list[str],
    centroid: list[float],
    backend: str = "qwen/qwen3-embedding-8b",
    trend_score: float = 75.0,
) -> ExternalTrendCluster:
    now_iso = datetime.now(timezone.utc).isoformat()
    sig = ExternalSignal(
        signal_id=f"{cid}_hn",
        platform="hacker_news",
        source_name="Hacker News",
        url=url,
        title=title,
        summary=title,
        published_at_utc=now_iso,
        fetched_at_utc=now_iso,
        score=120.0,
        comments=35.0,
        age_hours=2.0,
    )
    return ExternalTrendCluster(
        cluster_id=cid,
        label=title,
        signals=[sig],
        platforms=["hacker_news"],
        trend_score=trend_score,
        evidence_confidence=0.90,
        top_terms=top_terms,
        centroid_embedding=centroid,
        centroid_backend=backend,
    )


def _make_db_item(
    idx: int,
    *,
    title: str,
    url: str,
    tech: str,
    bottleneck: str,
    rel: float = 8.8,
) -> BotDBItem:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    return BotDBItem(
        bot_name="ai_hardware",
        item_id=idx,
        composite_id=f"ai_hardware:{idx}",
        url=url,
        title=title,
        source="Semiconductor Engineering",
        source_type="specialist_rss",
        published_at=now_iso,
        created_at=now_iso,
        domain="Advanced Packaging",
        bottleneck_addressed=bottleneck,
        specific_tech=tech,
        relevance_score=rel,
        why_it_matters="Concrete technical shift.",
        thesis="Hardware bottleneck.",
        raw_summary=title,
    )


def test_state_store_calibration_persistence_ema_and_model_dimension_isolation(tmp_path) -> None:
    """Calibration store persists EMA-smoothed stats keyed strictly by `(model_id, dimensions)`."""
    store = StateStore(str(tmp_path / "cal_state.db"))

    assert store.get_similarity_calibration("qwen/qwen3-embedding-8b", 1536) is None

    first = store.update_similarity_calibration(
        model_id="qwen/qwen3-embedding-8b",
        dimensions=1536,
        observed_median=0.44,
        observed_sigma=0.06,
        sample_count=200,
        ema_alpha=0.25,
    )
    assert first["bg_median"] == pytest.approx(0.44)
    assert first["bg_sigma"] == pytest.approx(0.06)
    assert first["sample_count"] == 200

    # Second update applies EMA: 0.75 * 0.44 + 0.25 * 0.52 = 0.46; 0.75 * 0.06 + 0.25 * 0.10 = 0.07
    second = store.update_similarity_calibration(
        model_id="qwen/qwen3-embedding-8b",
        dimensions=1536,
        observed_median=0.52,
        observed_sigma=0.10,
        sample_count=300,
        ema_alpha=0.25,
    )
    assert second["bg_median"] == pytest.approx(0.46, abs=1e-6)
    assert second["bg_sigma"] == pytest.approx(0.07, abs=1e-6)
    assert second["sample_count"] == 500

    # Changing dimensions or model_id isolates calibration cleanly (no stale cross-contamination)
    assert store.get_similarity_calibration("qwen/qwen3-embedding-8b", 768) is None
    assert store.get_similarity_calibration("openai/text-embedding-3-small", 1536) is None

    alt = store.update_similarity_calibration(
        model_id="openai/text-embedding-3-small",
        dimensions=1536,
        observed_median=0.26,
        observed_sigma=0.05,
        sample_count=180,
    )
    assert alt["bg_median"] == pytest.approx(0.26)
    # Original key remains untouched
    orig = store.get_similarity_calibration("qwen/qwen3-embedding-8b", 1536)
    assert orig is not None and orig["bg_median"] == pytest.approx(0.46, abs=1e-6)


def test_mad_estimator_resists_true_match_outliers_and_enforces_sigma_floor() -> None:
    """MAD-based scale estimation ignores a tail of high-similarity true matches and floors zero MAD."""
    rng = np.random.default_rng(42)
    # 50x6 matrix of background noise around ~0.32 (std ~0.05) + 10 extreme 0.96 true-match outliers
    bg = np.clip(rng.normal(loc=0.32, scale=0.05, size=(50, 6)), 0.0, 1.0)
    bg[:10, 0] = 0.96
    med, sigma, count = _estimate_dense_background(bg)
    assert count == 300
    assert 0.29 <= med <= 0.35
    assert 0.035 <= sigma <= 0.075

    # Constant matrix -> MAD = 0 -> sigma clamped cleanly to CALIBRATION_SIGMA_FLOOR
    const_mat = np.full((30, 5), 0.40, dtype=np.float32)
    c_med, c_sig, _ = _estimate_dense_background(const_mat)
    assert c_med == pytest.approx(0.40)
    assert c_sig == pytest.approx(CALIBRATION_SIGMA_FLOOR)


def test_calibration_gates_clamp_entry_floor_and_use_persisted_on_small_batch(tmp_path) -> None:
    """Verify [0.35, 0.72] clamping on entry gate, baseline/drift ordering, and small-batch persistence."""
    store = StateStore(str(tmp_path / "clamp_state.db"))

    # 1. Very isotropic/low-baseline model: mu=0.14, sigma=0.04 -> mu+2s=0.22 clamped up to 0.35
    low_mat = np.clip(np.random.default_rng(1).normal(0.14, 0.04, size=(40, 6)), 0.0, 1.0)
    cal_low = _resolve_dense_calibration(
        low_mat, "low-baseline-model", 512, store, dense_match_threshold=0.58
    )
    assert cal_low.source == "batch_ema"
    assert cal_low.entry_threshold == pytest.approx(CALIBRATION_ENTRY_MIN)
    assert cal_low.baseline < cal_low.entry_threshold < cal_low.drift_guard

    # 2. Hyper-anisotropic model: mu=0.68, sigma=0.05 -> mu+2s=0.78 clamped down to 0.72
    high_mat = np.clip(np.random.default_rng(2).normal(0.68, 0.05, size=(40, 6)), 0.0, 1.0)
    cal_high = _resolve_dense_calibration(
        high_mat, "high-aniso-model", 1536, store, dense_match_threshold=0.58
    )
    assert cal_high.source == "batch_ema"
    assert cal_high.entry_threshold == pytest.approx(CALIBRATION_ENTRY_MAX)
    assert cal_high.baseline < cal_high.entry_threshold < cal_high.drift_guard

    # 3. Subsequent tiny batch (2 DB items x 2 trends) reuses persisted calibration for `low-baseline-model`
    tiny_mat = np.array([[0.85, 0.12], [0.15, 0.88]], dtype=np.float32)
    cal_persisted = _resolve_dense_calibration(
        tiny_mat, "low-baseline-model", 512, store, dense_match_threshold=0.58
    )
    assert cal_persisted.source == "persisted"
    assert cal_persisted.entry_threshold == pytest.approx(cal_low.entry_threshold)

    # 4. Tiny batch for an unseen model falls back to legacy defaults cleanly
    cal_fb = _resolve_dense_calibration(
        tiny_mat, "brand-new-model", 1536, store, dense_match_threshold=0.58
    )
    assert cal_fb.source == "fallback"
    assert cal_fb.entry_threshold == pytest.approx(0.58)
    assert cal_fb.drift_guard == pytest.approx(0.68)


def test_residual_specific_term_bonus_identity_and_generic_exclusion() -> None:
    """Residual bonus equals s_fit + 0.15*(1 - s_fit)*l_specific and ignores generic domain filler."""
    baseline = 0.42
    sem_sim = 0.60
    l_spec = 0.50

    s_fit = _effective_match_fit(sem_sim, eff_threshold=0.58, is_dense=True, dense_baseline=baseline)
    expected_boosted_fit = s_fit + RESIDUAL_LEXICAL_BONUS_WEIGHT * (1.0 - s_fit) * l_spec

    combined = sem_sim + RESIDUAL_LEXICAL_BONUS_WEIGHT * (1.0 - sem_sim) * l_spec
    actual_boosted_fit = _effective_match_fit(
        combined, eff_threshold=0.58, is_dense=True, dense_baseline=baseline
    )
    assert actual_boosted_fit == pytest.approx(expected_boosted_fit, abs=1e-6)
    assert combined > sem_sim  # Strictly boosts even when l_spec < sem_sim (unlike old linear max)
    assert combined <= 1.0

    # Generic terms ('agent', 'model', 'engine') yield zero specific lexical overlap
    idf = {"agent": 1.2, "model": 1.2, "engine": 1.2, "cowos-l": 4.5, "warpage": 4.2}
    l_gen, terms_gen = _compute_specific_lexical_overlap(
        {"agent", "model", "engine"}, {"agent", "model", "engine"}, idf, n_docs=20
    )
    assert l_gen == 0.0 and terms_gen == []

    l_real, terms_real = _compute_specific_lexical_overlap(
        {"cowos-l", "warpage", "agent"}, {"cowos-l", "warpage", "model"}, idf, n_docs=20
    )
    assert l_real > 0.7
    assert set(terms_real) == {"cowos-l", "warpage"}


def test_auto_calibration_adapts_end_to_end_to_low_baseline_isotropic_model(tmp_path) -> None:
    """For an isotropic model with background cosine ~0.25 (sigma ~0.05), a genuine 0.48 match
    that would be rejected by a hardcoded 0.58 threshold must be auto-calibrated and matched,
    while background noise and generic-only drift remain blocked."""
    store = StateStore(str(tmp_path / "e2e_cal.db"))
    model_id = "openai/text-embedding-3-small"
    dims = 8

    # Construct 6 orthogonal-ish clusters in 8D space with unit norm
    cluster_vecs = []
    clusters = []
    for k in range(6):
        v = np.zeros(dims, dtype=np.float32)
        v[0] = 0.50  # shared anisotropy axis -> 0.50^2 = 0.25 background dot product
        v[k + 1] = float(np.sqrt(1.0 - 0.50 ** 2))
        cluster_vecs.append(v.tolist())
        clusters.append(
            _make_cluster(
                cid=f"ext_c{k}",
                title=f"TSMC CoWoS-L interposer warpage topic{k}" if k == 0 else f"Unrelated niche topic {k} alpha{k}",
                url=f"https://example.com/ext-{k}",
                top_terms=["tsmc", "cowos-l", "warpage"] if k == 0 else [f"alpha{k}", f"beta{k}"],
                centroid=v.tolist(),
                backend=model_id,
                trend_score=80.0,
            )
        )

    # 35 DB items: 33 background noise items (cosine ~0.25 to all clusters),
    # 1 genuine match to cluster 0 at cosine ~0.48 with specific terms (below hardcoded 0.58!),
    # 1 zero-specific-term drift item at cosine ~0.37 (above entry ~0.35, below drift guard ~0.40).
    rng = np.random.default_rng(7)
    db_items = []
    item_vecs: dict[str, list[float]] = {}

    for i in range(1, 34):
        title = f"Unrelated background semiconductor report item{i}"
        it = _make_db_item(
            i,
            title=title,
            url=f"https://semiengineering.com/bg-{i}",
            tech=f"uniqtech{i}",
            bottleneck=f"uniqbottle{i}",
            rel=8.2,
        )
        db_items.append(it)
        # Background vector: ~0.50 on axis 0 + noise on axis 7 -> cosine ~0.25 +- 0.04 to clusters
        c0 = float(np.clip(0.50 + rng.normal(0.0, 0.05), 0.35, 0.65))
        vec = np.zeros(dims, dtype=np.float32)
        vec[0] = c0
        vec[7] = float(np.sqrt(max(1e-6, 1.0 - c0 ** 2)))
        item_vecs[it.match_text()] = vec.tolist()

    # Genuine match (#100): cosine = 0.48 to cluster 0 + specific term 'cowos-l' & 'warpage'
    real_match = _make_db_item(
        100,
        title="TSMC CoWoS-L interposer warpage thermal study",
        url="https://semiengineering.com/cowos-l-real",
        tech="TSMC CoWoS-L",
        bottleneck="Interposer warpage",
        rel=9.2,
    )
    db_items.append(real_match)
    c0_vec = np.asarray(cluster_vecs[0], dtype=np.float32)
    orth = np.zeros(dims, dtype=np.float32)
    orth[7] = 1.0
    v_real = 0.48 * c0_vec + float(np.sqrt(1.0 - 0.48 ** 2)) * orth
    item_vecs[real_match.match_text()] = (v_real / np.linalg.norm(v_real)).tolist()

    # Zero-specific-term drift (#101): shares only generic 'agent'/'model' at cosine = 0.37
    drift_item = _make_db_item(
        101,
        title="Generic AI agent model framework overview",
        url="https://semiengineering.com/generic-drift",
        tech="agent model",
        bottleneck="system framework",
        rel=9.0,
    )
    db_items.append(drift_item)
    v_drift = 0.37 * c0_vec + float(np.sqrt(1.0 - 0.37 ** 2)) * orth
    item_vecs[drift_item.match_text()] = (v_drift / np.linalg.norm(v_drift)).tolist()

    class SyntheticEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.asarray([item_vecs[t] for t in texts], dtype=np.float32), model_id

    res = match_db_items_to_external_trends(
        external_trends=clusters,
        db_items=db_items,
        embedding_engine=SyntheticEmbedder(),  # type: ignore[arg-type]
        llm_client=None,
        state_store=store,
        dense_match_threshold=0.58,  # Hardcoded fallback would have missed 0.48!
        min_match_utility=32.0,
    )

    assert res["has_viral_db_matches"] == "YES"
    matched_ids = [m["db_item_id"] for m in res["matched_database_items"]]
    assert 100 in matched_ids
    assert 101 not in matched_ids  # Blocked by calibrated drift guard (mu + 3*sigma)

    cal_info = res["dense_calibration"]
    assert cal_info["source"] == "batch_ema"
    assert cal_info["model_id"] == model_id
    assert cal_info["dimensions"] == dims
    assert cal_info["entry_threshold"] < 0.48  # Auto-calibrated well below hardcoded 0.58

    # Persisted to StateStore under (model_id, dims)
    persisted = store.get_similarity_calibration(model_id, dims)
    assert persisted is not None
    assert persisted["sample_count"] == len(db_items) * len(clusters)
