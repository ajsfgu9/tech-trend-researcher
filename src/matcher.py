"""Cross-matcher (Track 2A) and Track 2B early-breakthrough facade for the 3 upstream bot databases.

Discovery-first architectural guarantees (zero arbitrary caps/quotas, zero circular leakage):
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations, dense centroid reuse, exact canonical
  URL / arXiv ID artifact linking, and Szymkiewicz–Simpson lexical overlap.
- Model-Aware Dense Auto-Calibration (`StateStore` `similarity_calibration`):
  Estimates the empirical background cosine distribution `(mu, sigma)` via robust
  `median` and `1.4826 * MAD` directly from the unclipped cross-similarity matrix when
  batch size is sufficient (`>= 30` DB items and `>= 5` external trends), EMA-smoothed
  and persisted in `state.db` keyed by `(model_id, dimensions)` so switching embedding
  models or Matryoshka dimensions resets calibration cleanly:
  - Background Baseline: `max(0.0, min(mu + 1 * sigma, entry - 0.02))`.
  - Entry Floor: `clamp(mu + 2 * sigma, 0.35, max(0.85, min(0.93, mu + 1 * sigma)))`
    so hyper-anisotropic models never invert `entry <= mu`.
  - Zero-Specific-Term Drift Guard: `min(0.95, max(entry + sigma, mu + 3 * sigma))`.
  Falls back to persisted calibration (or legacy dense defaults when uncalibrated) on
  small batches so quiet cycles and small tests stay deterministic.
- Specific-Term Dense Drift Guard & Residual Specific-Term Bonus:
  In dense embedding mode, generic domain-wide words (`agent`, `ai`, `model`, `llm`,
  `engine`, `tool`, etc.) or high-frequency corpus terms (>=5% DF) cannot lower the
  dense drift guard or boost match scores. Specific shared technical terms apply a
  bounded residual bonus:
      s_fit_eff = s_fit + 0.15 * (1 - s_fit) * l_specific
  which algebraically corresponds to `combined = sem_sim + 0.15 * (1 - sem_sim) * l_specific`
  above the calibrated baseline, with short-title denominator smoothing (`+2.0` IDF prior)
  and a semantic floor (`>= max(baseline, entry - 0.5 * sigma)`) so background noise cannot
  bypass `entry` via a single shared token.
- Match-Fit-Anchored Pairing & Rescaled Discovery Utility:
  Each DB item pairs with its best external cluster anchored on rescaled match fit
  `s_fit_eff` rather than letting a high-`trend_score` hub cluster hijack unrelated DB items.
  Match Utility weights rescaled fit cleanly without double-penalizing sparse TF-IDF or
  borderline valid dense matches:
      U = 100 * (0.52 * s_fit_eff + 0.26 * T_norm + 0.22 * Q_db) * I_gain
  while `I_gain` performs factual corroboration accounting:
  - `cross_source` (`1.00`): independent external validation.
  - `same_platform_related` (`0.68..0.85`): distinct story on the same origin platform.
  - `paper_mirror` (`0.45..0.75`): exact same arXiv ID mirrored onto `hf_daily_papers` only.
  - `self_echo` (`0.22..0.58`): exact same URL/title on a single-platform cluster from its own origin.
- Full-Corpus Exact On-the-Fly MMR + Empirical-Bayes Cluster Precision Discounting:
  Evaluates 100% of candidates clearing `min_match_utility` (no 150-item truncation, no
  25% per-source quota, and no hard per-cluster rejection bans) using on-the-fly vectorized
  dot products (`cand_vecs @ cand_vecs[ci]` in dense mode; inverted postings in sparse mode —
  avoiding any MxM similarity matrix allocation with O(M) working buffers). Deduplicates
  cross-bot artifact variants (e.g., `/abs/` vs `/pdf/`, `http`/`www` mirrors) keeping the
  highest-utility record, deduplicates MMR strictly on **semantic topic & cluster overlap**
  (`0.60 * item_sim + 0.40 * same_cluster`) with zero publisher/source-count fatigue, and
  scales each cluster's MMR utility smoothly by Empirical-Bayes precision:
      w_prec(c) = (alpha_0 + A_c) / (alpha_0 + A_c + R_c),   alpha_0 = 3.0
  so noisy hub clusters immediately yield LLM budget to unverified trends without ever
  permanently killing deeper valid matches when LLM budget remains.
- If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using a Tech Breakthrough × Dec 2026 X Phoenix pre-viral engine.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from src.external_collectors import DEFAULT_MASTODON_INSTANCES, canonicalize_url
from src.llm_client import DualLLMClient
from src.models import BotDBItem, DBViralMatch, ExternalTrendCluster
from src.previral_x import select_previral_standalone_picks
from src.security_utils import validate_mastodon_instance
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    weighted_lexical_overlap,
)
from src.state_store import StateStore
from src.trend_detector import _artifact_key, _extract_arxiv_id

log = logging.getLogger(__name__)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Model-aware dense cosine auto-calibration constants
CALIBRATION_MIN_DB_ITEMS = 30
CALIBRATION_MIN_TRENDS = 5
CALIBRATION_SIGMA_FLOOR = 0.03
CALIBRATION_ENTRY_MIN = 0.35
CALIBRATION_ENTRY_MAX = 0.85
CALIBRATION_EMA_ALPHA = 0.25
RESIDUAL_LEXICAL_BONUS_WEIGHT = 0.15
SPECIFIC_LEXICAL_DENOM_PRIOR = 2.0

# Generic domain-wide tokens that appear across unrelated AI/hardware/software records and
# must NOT satisfy the specific-term lexical overlap guard in dense embedding mode.
_GENERIC_DOMAIN_TERMS = frozenset(
    {
        "ai",
        "agent",
        "agentic",
        "agents",
        "model",
        "models",
        "llm",
        "llms",
        "system",
        "systems",
        "tool",
        "tools",
        "tooling",
        "engine",
        "framework",
        "platform",
        "open",
        "open-source",
        "source",
        "code",
        "software",
        "hardware",
        "compute",
        "computing",
        "data",
        "tech",
        "technology",
        "performance",
        "optimization",
        "architecture",
        "benchmark",
        "neural",
        "network",
        "learning",
        "machine",
        "deep",
        "training",
        "inference",
        "serving",
        "gpu",
        "gpus",
        "cpu",
        "cpus",
        "chip",
        "chips",
        "fast",
        "faster",
        "new",
        "build",
        "building",
        "pure",
        "local",
        "native",
        "high",
        "low",
        "large",
        "small",
        "multi",
        "real",
        "time",
        "real-time",
        "world",
        "memory",
        "scale",
        "scaling",
        "layer",
        "stack",
        "research",
        "study",
        "analysis",
        "report",
        "method",
        "approach",
        "design",
        "based",
    }
)

__all__ = [
    "match_db_items_to_external_trends",
    "select_previral_standalone_picks",
]


@dataclass(frozen=True)
class _DenseCalibration:
    bg_median: float
    bg_sigma: float
    baseline: float
    entry_threshold: float
    drift_guard: float
    source: str  # batch_ema | batch_only | persisted | fallback
    sample_count: int = 0


@dataclass
class _MatchCandidate:
    db_idx: int
    utility: float
    pair_quality: float
    combined: float
    info_gain: float
    corroboration_type: str
    trend: ExternalTrendCluster
    item: BotDBItem
    sem_sim: float
    lex_sim: float
    shared_terms: list[str]


def _normalize_title_for_dedup(title: str) -> str:
    """Normalize a title for self-echo / paper-mirror detection across prefixes."""
    stripped = _HN_PREFIX_RE.sub("", (title or "").strip().lower())
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _filter_specific_shared_terms(
    shared_terms: list[str],
    idf: dict[str, float],
    n_docs: int,
) -> list[str]:
    """Return shared terms that carry specific technical identity rather than broad AI filler.

    In large corpora (`n_docs >= 50`), also enforces document frequency < 5% (`idf >= log(20) + 1`)
    so ubiquitous vocabulary never bypasses the dense zero-overlap drift guard.
    """
    if not shared_terms:
        return []
    min_idf = (math.log(20.0) + 1.0) if n_docs >= 50 else 0.0
    return [
        t
        for t in shared_terms
        if t not in _GENERIC_DOMAIN_TERMS and idf.get(t, 0.0) >= min_idf
    ]


def _compute_specific_lexical_overlap(
    db_toks: set[str],
    trend_toks: set[str],
    idf: dict[str, float],
    n_docs: int,
) -> tuple[float, list[str]]:
    """Compute smoothed IDF-weighted Szymkiewicz–Simpson overlap strictly over specific shared terms.

    Generic domain filler and high-DF corpus tokens (>=5% DF for n_docs >= 50) are excluded
    from the numerator, and a small denominator prior (`+2.0`) prevents 1-2 token titles from
    saturating at `1.0` on a single shared entity word.
    """
    if not db_toks or not trend_toks:
        return 0.0, []
    raw_shared = db_toks & trend_toks
    if not raw_shared:
        return 0.0, []
    specific = _filter_specific_shared_terms(list(raw_shared), idf, n_docs)
    if not specific:
        return 0.0, []
    w_a = sum(idf.get(t, 1.0) for t in db_toks)
    w_b = sum(idf.get(t, 1.0) for t in trend_toks)
    denom = min(w_a, w_b) + SPECIFIC_LEXICAL_DENOM_PRIOR
    if denom <= 0.0:
        return 0.0, []
    spec_w = sum(idf.get(t, 1.0) for t in specific)
    top_specific = sorted(specific, key=lambda t: idf.get(t, 1.0), reverse=True)[:10]
    return float(min(1.0, spec_w / denom)), top_specific


def _estimate_dense_background(sim_mat: np.ndarray) -> tuple[float, float, int]:
    """Estimate robust background cosine location and scale via median and 1.4826 * MAD.

    Expects the unclipped dot-product matrix so zero-centered isotropic models preserve
    their negative tail and do not collapse MAD to zero.
    """
    flat = np.asarray(sim_mat, dtype=np.float64).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return 0.0, CALIBRATION_SIGMA_FLOOR, 0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    sigma = max(CALIBRATION_SIGMA_FLOOR, 1.4826 * mad)
    return med, sigma, int(finite.size)


def _calibration_from_stats(
    bg_median: float,
    bg_sigma: float,
    source: str,
    sample_count: int,
) -> _DenseCalibration:
    """Derive model-invariant dense gates from background `(mu, sigma)`.

    - Entry Floor: `clamp(mu + 2 * sigma, 0.35, max(0.85, min(0.93, mu + 1 * sigma)))`
      so hyper-anisotropic models never invert `entry <= mu`.
    - Baseline: `max(0.0, min(mu + 1 * sigma, entry - 0.02))` (strictly below `entry`).
    - Drift Guard: `min(0.95, max(entry + sigma, mu + 3 * sigma))`.
    """
    mu = max(-1.0, min(0.95, float(bg_median)))
    sigma = max(CALIBRATION_SIGMA_FLOOR, float(bg_sigma))
    entry_upper = max(CALIBRATION_ENTRY_MAX, min(0.93, mu + 1.0 * sigma))
    entry = max(CALIBRATION_ENTRY_MIN, min(entry_upper, mu + 2.0 * sigma))
    baseline = max(0.0, min(mu + 1.0 * sigma, entry - 0.02))
    drift_guard = min(0.95, max(entry + sigma, mu + 3.0 * sigma))
    return _DenseCalibration(
        bg_median=mu,
        bg_sigma=sigma,
        baseline=baseline,
        entry_threshold=entry,
        drift_guard=drift_guard,
        source=source,
        sample_count=int(sample_count),
    )


def _resolve_dense_calibration(
    raw_sim_mat: np.ndarray,
    model_id: str,
    dimensions: int,
    state_store: StateStore | None,
    dense_match_threshold: float,
) -> _DenseCalibration:
    """Resolve Track 2A dense cosine thresholds from live batch MAD, persisted EMA, or fallback."""
    n_db, n_trends = raw_sim_mat.shape[:2] if raw_sim_mat.ndim == 2 else (0, 0)
    if n_db >= CALIBRATION_MIN_DB_ITEMS and n_trends >= CALIBRATION_MIN_TRENDS:
        obs_med, obs_sig, n_pairs = _estimate_dense_background(raw_sim_mat)
        if state_store is not None and model_id and dimensions > 0 and n_pairs > 0:
            saved = state_store.update_similarity_calibration(
                model_id=model_id,
                dimensions=dimensions,
                observed_median=obs_med,
                observed_sigma=obs_sig,
                sample_count=n_pairs,
                ema_alpha=CALIBRATION_EMA_ALPHA,
            )
            return _calibration_from_stats(
                bg_median=saved["bg_median"],
                bg_sigma=saved["bg_sigma"],
                source="batch_ema",
                sample_count=saved["sample_count"],
            )
        return _calibration_from_stats(
            bg_median=obs_med,
            bg_sigma=obs_sig,
            source="batch_only",
            sample_count=n_pairs,
        )

    if state_store is not None and model_id and dimensions > 0:
        persisted = state_store.get_similarity_calibration(model_id, dimensions)
        if persisted is not None:
            return _calibration_from_stats(
                bg_median=persisted["bg_median"],
                bg_sigma=persisted["bg_sigma"],
                source="persisted",
                sample_count=persisted["sample_count"],
            )

    # Graceful fallback for small uncalibrated runs / synthetic unit tests
    entry = max(0.45, min(0.88, float(dense_match_threshold)))
    baseline = max(0.35, min(0.50, entry - 0.16))
    drift_guard = min(0.95, max(entry + 0.08, 0.68))
    est_sigma = max(CALIBRATION_SIGMA_FLOOR, (entry - baseline) / 2.0)
    est_mu = max(0.0, baseline - est_sigma)
    return _DenseCalibration(
        bg_median=est_mu,
        bg_sigma=est_sigma,
        baseline=baseline,
        entry_threshold=entry,
        drift_guard=drift_guard,
        source="fallback",
        sample_count=int(n_db * n_trends),
    )


def _infer_db_origin_platform(item: BotDBItem) -> str | None:
    """Infer whether a DB item originated from one of the live external platforms or arXiv."""
    src = (item.source or "").strip().lower()
    src_type = (item.source_type or "").strip().lower()
    title_low = (item.title or "").strip().lower()
    parsed = urlsplit((item.url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    path_low = (parsed.path or "").lower()

    if (
        "hacker news" in src
        or "hackernews" in src
        or src in {"hn", "hn_algolia", "show_hn", "ask_hn"}
        or "hacker_news" in src_type
        or src_type in {"hn", "hn_algolia"}
        or host == "news.ycombinator.com"
        or bool(_HN_PREFIX_RE.match(title_low))
    ):
        return "hacker_news"

    if host.endswith("arxiv.org") or "arxiv" in src:
        return "arxiv"

    if (
        "github_release" in src_type
        or "github release" in src
        or (host == "github.com" and "/releases/" in path_low)
    ):
        return "github_releases"

    if "github" in src or "github" in src_type or host == "github.com":
        return "github"

    if host == "huggingface.co":
        if "/papers/" in path_low:
            return "hf_daily_papers"
        if "/spaces/" in path_low:
            return "hf_trending_spaces"
        return "hf_trending_models"
    if "hugging face" in src or "huggingface" in src:
        if "paper" in src:
            return "hf_daily_papers"
        if "space" in src:
            return "hf_trending_spaces"
        return "hf_trending_models"

    if "techmeme" in src or host == "techmeme.com":
        return "techmeme"

    if "lobste.rs" in src or "lobsters" in src or host == "lobste.rs":
        return "lobsters"

    mastodon_hosts = set(DEFAULT_MASTODON_INSTANCES) | {"mastodon.social"}
    raw_masto = os.getenv("MASTODON_INSTANCES", "")
    if raw_masto:
        for h in raw_masto.split(","):
            valid_h = validate_mastodon_instance(h)
            if valid_h:
                mastodon_hosts.add(valid_h)
    if "mastodon" in src or host in mastodon_hosts:
        return "mastodon"

    if "reddit" in src or src.startswith("r/") or host.endswith("reddit.com"):
        return "reddit"

    if "bluesky" in src or host in {"bsky.app", "bsky.social"}:
        return "bluesky"

    if "twitter" in src or "x (api" in src or "x/twitter" in src or host in {"x.com", "twitter.com"}:
        return "x_twitter"

    return None


def _compute_information_gain(
    db_origin: str | None,
    canon_db_url: str,
    db_artifact: str,
    norm_db_title: str,
    db_arxiv_id: str,
    trend: ExternalTrendCluster,
    cluster_urls: set[str],
    cluster_artifacts: set[str],
    cluster_titles: set[str],
    cluster_arxiv_ids: set[str],
    cluster_platforms: set[str],
) -> tuple[float, str]:
    """Compute factual corroboration Information Gain in [0.22, 1.00] without platform bans.

    - Independent cross-source validation (specialist DB -> HN, arXiv -> HN/GitHub, or HN -> multi-platform):
      `1.00` (`cross_source`).
    - Exact arXiv <-> Hugging Face Daily Papers mirror (same arXiv ID or exact title on an
      `hf_daily_papers`-only cluster): `0.45 .. 0.75` scaled by cluster confidence (`paper_mirror`).
      Prevents counting one mirrored preprint as two independent sources while keeping high-confidence
      papers eligible on merit.
    - Same-platform related (different URL & title on single-platform cluster):
      `0.68 .. 0.85` scaled by cluster confidence (`same_platform_related`).
    - Exact same-origin self-echo (same URL or title on single-platform cluster from own origin):
      `0.22 .. 0.58` scaled linearly by `evidence_confidence` (`self_echo`).
    """
    conf = max(0.0, min(1.0, float(trend.evidence_confidence)))

    if db_origin == "arxiv" and cluster_platforms == {"hf_daily_papers"}:
        is_same_paper = (
            (bool(db_arxiv_id) and db_arxiv_id in cluster_arxiv_ids)
            or (bool(norm_db_title) and norm_db_title in cluster_titles)
        )
        if is_same_paper:
            gain = 0.45 + 0.30 * conf
            return round(gain, 3), "paper_mirror"
        return 1.0, "cross_source"

    same_origin_family = (
        (
            db_origin in {"github", "github_releases"}
            and bool(cluster_platforms)
            and cluster_platforms <= {"github", "github_releases"}
        )
        or (
            db_origin in {"hf_trending_models", "hf_trending_spaces"}
            and bool(cluster_platforms)
            and cluster_platforms <= {"hf_trending_models", "hf_trending_spaces"}
        )
        or (db_origin is not None and cluster_platforms == {db_origin})
    )

    if not same_origin_family:
        return 1.0, "cross_source"

    is_exact_self = (
        (bool(db_artifact) and db_artifact in cluster_artifacts)
        or (bool(canon_db_url) and canon_db_url in cluster_urls)
        or (bool(norm_db_title) and norm_db_title in cluster_titles)
    )
    if is_exact_self:
        gain = 0.22 + 0.36 * conf
        return round(gain, 3), "self_echo"

    gain = 0.68 + 0.17 * conf
    return round(gain, 3), "same_platform_related"


def _effective_match_fit(
    combined_sim: float,
    eff_threshold: float,
    is_dense: bool,
    dense_baseline: float | None = None,
) -> float:
    """Rescale dense cosine similarity above calibrated background baseline so weak borderline hits
    separate cleanly from strong true matches."""
    s_raw = max(0.0, min(1.0, float(combined_sim)))
    if not is_dense:
        return s_raw
    baseline = (
        max(0.0, min(0.95, float(dense_baseline)))
        if dense_baseline is not None
        else max(0.35, min(0.50, float(eff_threshold) - 0.16))
    )
    if s_raw <= baseline:
        return 0.0
    return max(0.0, min(1.0, (s_raw - baseline) / (1.0 - baseline)))


def _compute_match_utility(
    combined_sim: float,
    trend: ExternalTrendCluster,
    item: BotDBItem,
    info_gain: float,
    eff_threshold: float = 0.18,
    is_dense: bool = False,
    dense_baseline: float | None = None,
) -> tuple[float, float]:
    """Discovery-first 0-100 Track 2A Match Utility and fit-anchored pairing quality.

    Returns `(utility, pair_quality)`:
    - `pair_quality` anchors each DB item to its strongest genuine semantic match rather
      than letting a high-`trend_score` unrelated hub cluster hijack the DB item.
    - `utility` weights rescaled match fit strongly (`0.52 * s_fit_eff + 0.26 * t_norm + 0.22 * q_db`)
      so a true high-similarity match on a mid-tier trend cleanly outranks a weak borderline
      overlap on trend #1 without over-penalizing valid sparse TF-IDF or threshold-passing dense matches.
    """
    s_fit_eff = _effective_match_fit(
        combined_sim,
        eff_threshold=eff_threshold,
        is_dense=is_dense,
        dense_baseline=dense_baseline,
    )
    t_norm = max(0.0, min(1.0, float(trend.trend_score) / 100.0))
    q_db = 0.40 + 0.60 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))

    base_utility = 0.52 * s_fit_eff + 0.26 * t_norm + 0.22 * q_db
    utility = round(min(100.0, max(0.0, 100.0 * base_utility * info_gain)), 1)
    pair_quality = round((0.75 * s_fit_eff + 0.25 * t_norm) * info_gain, 4)
    return utility, pair_quality


def match_db_items_to_external_trends(
    external_trends: list[ExternalTrendCluster],
    db_items: list[BotDBItem],
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: DualLLMClient | None = None,
    state_store: StateStore | None = None,
    match_threshold: float = 0.18,
    dense_match_threshold: float = 0.58,
    max_llm_verifications: int = 15,
    max_matches: int = 15,
    min_match_utility: float = 32.0,
    mmr_lambda: float = 0.72,
    cluster_precision_prior: float = 3.0,
) -> dict[str, Any]:
    """Track 2A: Cross-compare upstream bot DB items strictly against live external trend clusters."""
    if not external_trends or not db_items:
        reason = (
            "No live external trends were detected in this window."
            if not external_trends
            else "No classified items were loaded from the configured bot databases."
        )
        return {
            "has_viral_db_matches": "NO",
            "matched_count": 0,
            "similarity_backend": "none",
            "summary": f"NO — {reason}",
            "matched_database_items": [],
        }

    # Use focused entity/tech match_text() to avoid diluting vectors with generic thesis prose
    trend_texts = [t.match_text() for t in external_trends]
    db_texts = [item.match_text() for item in db_items]
    all_texts = trend_texts + db_texts
    n_all_docs = len(all_texts)

    tfidf_sparse, idf, token_sets = compute_tfidf_sparse(all_texts)
    n_trends = len(external_trends)
    trend_sparse = tfidf_sparse[:n_trends]
    db_sparse = tfidf_sparse[n_trends:]
    trend_tokens = token_sets[:n_trends]
    db_tokens = token_sets[n_trends:]

    trend_dense: np.ndarray | None = None
    db_dense: np.ndarray | None = None
    backend = "tfidf_bm25"

    if embedding_engine is not None:
        # Reuse precomputed L2-normalized cluster centroids from external clustering (Call #1)
        # whenever every cluster has a uniform-length centroid from the same embedding backend.
        centroid_backends = {
            t.centroid_backend for t in external_trends if t.centroid_embedding
        }
        centroid_lens = {
            len(t.centroid_embedding) for t in external_trends if t.centroid_embedding
        }
        has_all_centroids = (
            len(centroid_backends) == 1
            and len(centroid_lens) == 1
            and 0 not in centroid_lens
            and all(bool(t.centroid_embedding) for t in external_trends)
        )
        if has_all_centroids:
            expected_backend = next(iter(centroid_backends))
            db_dense_try, db_backend = embedding_engine.embed_texts(db_texts)
            if (
                db_dense_try is not None
                and db_dense_try.ndim == 2
                and db_dense_try.shape[0] == len(db_items)
                and db_dense_try.shape[1] > 0
            ):
                cand_trend_dense = np.asarray(
                    [t.centroid_embedding for t in external_trends], dtype=np.float32
                )
                if (
                    db_backend == expected_backend
                    and cand_trend_dense.ndim == 2
                    and cand_trend_dense.shape[1] == db_dense_try.shape[1]
                ):
                    trend_dense = cand_trend_dense
                    db_dense = db_dense_try
                    backend = db_backend
                else:
                    # Active embedding provider switched mid-run: embed trends in the same model space
                    tr_dense_try, tr_backend = embedding_engine.embed_texts(trend_texts)
                    if (
                        tr_dense_try is not None
                        and tr_dense_try.ndim == 2
                        and tr_dense_try.shape[0] == n_trends
                        and tr_backend == db_backend
                        and tr_dense_try.shape[1] == db_dense_try.shape[1]
                    ):
                        trend_dense = tr_dense_try
                        db_dense = db_dense_try
                        backend = db_backend
        else:
            dense_mat, dense_backend = embedding_engine.embed_texts(all_texts)
            if (
                dense_mat is not None
                and dense_mat.ndim == 2
                and dense_mat.shape[0] == len(all_texts)
                and dense_mat.shape[1] > 0
            ):
                trend_dense = dense_mat[:n_trends]
                db_dense = dense_mat[n_trends:]
                backend = dense_backend

    is_dense = trend_dense is not None and db_dense is not None
    dense_cal: _DenseCalibration | None = None
    dense_dims = 0
    if is_dense and trend_dense is not None and db_dense is not None:
        raw_sim_mat = db_dense @ trend_dense.T
        semantic_sim_mat = np.clip(raw_sim_mat, 0.0, 1.0)
        dense_dims = int(db_dense.shape[1]) if db_dense.ndim == 2 else 0
        dense_cal = _resolve_dense_calibration(
            raw_sim_mat=raw_sim_mat,
            model_id=backend,
            dimensions=dense_dims,
            state_store=state_store,
            dense_match_threshold=dense_match_threshold,
        )
        eff_threshold = dense_cal.entry_threshold
        dense_baseline = dense_cal.baseline
        zero_overlap_dense_floor = dense_cal.drift_guard
        # Fast pre-filter: must sit above calibrated baseline, within 0.5*sigma of entry
        # (so mu+1*sigma background noise cannot bypass entry via lexical bonus alone), AND
        # remain capable of clearing `eff_threshold` with maximum residual lexical bonus.
        max_bonus_inv = (eff_threshold - RESIDUAL_LEXICAL_BONUS_WEIGHT) / (
            1.0 - RESIDUAL_LEXICAL_BONUS_WEIGHT
        )
        dense_sem_floor = max(
            dense_baseline,
            eff_threshold - 0.5 * dense_cal.bg_sigma,
            max_bonus_inv,
        )
        log.info(
            "Track 2A dense calibration [%s @ %dd | %s]: mu=%.3f sigma=%.3f -> "
            "baseline=%.3f entry=%.3f drift=%.3f (samples=%d).",
            backend,
            dense_dims,
            dense_cal.source,
            dense_cal.bg_median,
            dense_cal.bg_sigma,
            dense_baseline,
            eff_threshold,
            zero_overlap_dense_floor,
            dense_cal.sample_count,
        )
    else:
        semantic_sim_mat = sparse_cosine_similarity_matrix(db_sparse, trend_sparse)
        eff_threshold = match_threshold
        dense_baseline = None
        dense_sem_floor = 0.0
        zero_overlap_dense_floor = 0.68
        backend = "tfidf_bm25"

    # Precompute cluster metadata for exact artifact linking & continuous information-gain accounting
    cluster_urls: list[set[str]] = [
        {u for s in t.signals if (u := canonicalize_url(s.url))}
        for t in external_trends
    ]
    cluster_artifacts: list[set[str]] = [
        {ak for s in t.signals if (ak := _artifact_key(s.url))}
        for t in external_trends
    ]
    cluster_titles: list[set[str]] = [
        {nt for s in t.signals if (nt := _normalize_title_for_dedup(s.title))}
        for t in external_trends
    ]
    cluster_arxiv_ids: list[set[str]] = [
        {aid for s in t.signals if (aid := _extract_arxiv_id(s.url))}
        for t in external_trends
    ]
    cluster_platforms: list[set[str]] = [
        {p.strip().lower() for p in t.platforms if p}
        for t in external_trends
    ]

    best_by_artifact: dict[str, _MatchCandidate] = {}
    below_utility_floor = 0

    for db_idx, item in enumerate(db_items):
        canon_db_url = canonicalize_url(item.url)
        if not canon_db_url:
            continue

        db_origin = _infer_db_origin_platform(item)
        norm_db_title = _normalize_title_for_dedup(item.title)
        db_arxiv_id = _extract_arxiv_id(item.url)
        db_artifact = _artifact_key(item.url)
        dedup_key = db_artifact or canon_db_url

        best_cand: _MatchCandidate | None = None
        any_above_sim = False

        for t_idx, trend in enumerate(external_trends):
            sem_sim = float(semantic_sim_mat[db_idx, t_idx])
            is_exact_artifact = (
                (bool(db_artifact) and db_artifact in cluster_artifacts[t_idx])
                or (bool(canon_db_url) and canon_db_url in cluster_urls[t_idx])
                or (bool(db_arxiv_id) and db_arxiv_id in cluster_arxiv_ids[t_idx])
            )

            # Fast pre-filter before lexical overlap (bypassed for exact URL / arXiv ID artifacts)
            if not is_exact_artifact:
                if is_dense:
                    if sem_sim < dense_sem_floor:
                        continue
                elif sem_sim <= 0.0:
                    continue

            lex_sim, shared_terms = weighted_lexical_overlap(
                db_tokens[db_idx],
                trend_tokens[t_idx],
                idf,
            )
            specific_lex_sim, specific_shared = _compute_specific_lexical_overlap(
                db_tokens[db_idx],
                trend_tokens[t_idx],
                idf,
                n_all_docs,
            )

            if is_exact_artifact:
                base_combined = (
                    (sem_sim + RESIDUAL_LEXICAL_BONUS_WEIGHT * (1.0 - sem_sim) * specific_lex_sim)
                    if is_dense
                    else (0.60 * sem_sim + 0.40 * lex_sim)
                )
                combined = max(base_combined, 0.95)
            elif is_dense:
                # Require stronger semantic similarity (`drift_guard`) when there are no specific
                # shared technical terms (blocks generic 'agent'/'ai'/'model' overlap from bypassing
                # the vector-drift guard). Otherwise apply bounded residual specific-term bonus:
                #   combined = sem_sim + 0.15 * (1 - sem_sim) * l_specific
                # which maps identically to `s_fit + 0.15 * (1 - s_fit) * l_specific` above baseline.
                if not specific_shared:
                    if sem_sim < zero_overlap_dense_floor:
                        continue
                    combined = sem_sim
                else:
                    combined = min(
                        1.0,
                        sem_sim + RESIDUAL_LEXICAL_BONUS_WEIGHT * (1.0 - sem_sim) * specific_lex_sim,
                    )
            else:
                if len(shared_terms) < 1:
                    continue
                combined = 0.60 * sem_sim + 0.40 * lex_sim

            if combined < eff_threshold:
                continue

            any_above_sim = True
            info_gain, corr_type = _compute_information_gain(
                db_origin=db_origin,
                canon_db_url=canon_db_url,
                db_artifact=db_artifact,
                norm_db_title=norm_db_title,
                db_arxiv_id=db_arxiv_id,
                trend=trend,
                cluster_urls=cluster_urls[t_idx],
                cluster_artifacts=cluster_artifacts[t_idx],
                cluster_titles=cluster_titles[t_idx],
                cluster_arxiv_ids=cluster_arxiv_ids[t_idx],
                cluster_platforms=cluster_platforms[t_idx],
            )
            utility, pair_quality = _compute_match_utility(
                combined,
                trend,
                item,
                info_gain,
                eff_threshold=eff_threshold,
                is_dense=is_dense,
                dense_baseline=dense_baseline,
            )

            if best_cand is None or (pair_quality, utility, combined, trend.trend_score) > (
                best_cand.pair_quality,
                best_cand.utility,
                best_cand.combined,
                best_cand.trend.trend_score,
            ):
                best_cand = _MatchCandidate(
                    db_idx=db_idx,
                    utility=utility,
                    pair_quality=pair_quality,
                    combined=combined,
                    info_gain=info_gain,
                    corroboration_type=corr_type,
                    trend=trend,
                    item=item,
                    sem_sim=sem_sim,
                    lex_sim=specific_lex_sim if is_dense else lex_sim,
                    shared_terms=specific_shared or shared_terms,
                )

        if best_cand is not None:
            if best_cand.utility >= float(min_match_utility):
                prev = best_by_artifact.get(dedup_key)
                if prev is None or (
                    best_cand.utility,
                    best_cand.combined,
                    best_cand.item.relevance_score,
                ) > (
                    prev.utility,
                    prev.combined,
                    prev.item.relevance_score,
                ):
                    best_by_artifact[dedup_key] = best_cand
            elif any_above_sim:
                below_utility_floor += 1

    if below_utility_floor:
        log.info(
            "Track 2A utility gate (min=%.1f) filtered %d low-utility/weak self-echo candidate(s).",
            min_match_utility,
            below_utility_floor,
        )

    # Sort descending by discovery utility across the FULL surviving candidate corpus
    # (zero 150-item truncation, zero per-source quotas).
    candidates = sorted(
        best_by_artifact.values(),
        key=lambda c: (c.utility, c.combined, c.item.relevance_score),
        reverse=True,
    )
    m = len(candidates)
    if m:
        log.info(
            "Track 2A full-corpus MMR: evaluating all %d candidate(s) above utility floor (max_matches=%d).",
            m,
            max_matches,
        )

    # Full-corpus O(M*K) on-the-fly online MMR with Empirical-Bayes cluster precision discounting:
    # - Computes similarity against the 1 newly accepted vector on the fly (no MxM matrix).
    # - Deduplicates strictly on semantic topic & cluster overlap (`0.60 * item_sim + 0.40 * same_cluster`)
    #   with zero publisher bias.
    # - Applies smooth Bayesian precision shrinkage `w_prec(c) = (alpha_0 + A_c) / (alpha_0 + A_c + R_c)`
    #   on each cluster's MMR utility: noisy hub clusters smoothly yield to unverified trends after
    #   rejections while NEVER permanently deleting candidates (so leftover LLM budget still recovers
    #   valid deeper matches, and accepts self-heal the cluster's precision).
    prior_alpha = max(0.5, float(cluster_precision_prior))
    lam = max(0.0, min(1.0, float(mmr_lambda)))
    utilities = np.array([c.utility / 100.0 for c in candidates], dtype=np.float32)
    cluster_ids = [c.trend.cluster_id for c in candidates]
    remaining_mask = np.ones(m, dtype=bool)
    max_topic_red = np.zeros(m, dtype=np.float32)
    cluster_precision = np.ones(m, dtype=np.float32)

    cluster_indices_map: dict[str, list[int]] = defaultdict(list)
    for idx_c, cid in enumerate(cluster_ids):
        cluster_indices_map[cid].append(idx_c)
    cluster_rejections: dict[str, int] = defaultdict(int)
    cluster_accepts: dict[str, int] = defaultdict(int)

    def _refresh_cluster_precision(target_cid: str) -> None:
        acc = cluster_accepts[target_cid]
        rej = cluster_rejections[target_cid]
        w_prec = (prior_alpha + acc) / (prior_alpha + acc + rej)
        for idx_c in cluster_indices_map[target_cid]:
            cluster_precision[idx_c] = w_prec

    cand_dense_vecs: np.ndarray | None = None
    sparse_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    if m > 0:
        if db_dense is not None:
            cand_dense_vecs = np.ascontiguousarray(
                db_dense[[c.db_idx for c in candidates]], dtype=np.float32
            )
        else:
            for ci_idx, c_obj in enumerate(candidates):
                for tok, w in db_sparse[c_obj.db_idx].items():
                    sparse_postings[tok].append((ci_idx, w))

    remaining_count = m
    verified_matches: list[DBViralMatch] = []
    llm_checks = 0

    while remaining_count > 0:
        if max_matches > 0 and len(verified_matches) >= max_matches:
            break
        if (
            llm_client is not None
            and max_llm_verifications > 0
            and llm_checks >= max_llm_verifications
            and llm_client.has_available_provider()
        ):
            break

        mmr_scores = lam * (utilities * cluster_precision) - (1.0 - lam) * max_topic_red
        mmr_scores = np.where(remaining_mask, mmr_scores, -np.inf)
        ci = int(np.argmax(mmr_scores))
        if not remaining_mask[ci]:
            break

        remaining_mask[ci] = False
        remaining_count -= 1

        cand = candidates[ci]
        trend = cand.trend
        item = cand.item
        cid = trend.cluster_id

        llm_verified: bool | None = None
        match_type = "direct"

        if (
            llm_client is not None
            and llm_checks < max_llm_verifications
            and llm_client.has_available_provider()
        ):
            llm_checks += 1
            verdict = llm_client.verify_and_angle_db_match(trend, item)
            llm_verified = verdict.get("is_true_match")
            match_type = str(verdict.get("match_type") or "direct")
            rationale = str(verdict.get("rationale") or "")
            if llm_verified is False:
                log.info(
                    "LLM rejected false-positive match [%s #%d] vs '%s': %s",
                    item.bot_name,
                    item.item_id,
                    trend.label[:50],
                    rationale,
                )
                cluster_rejections[cid] += 1
                _refresh_cluster_precision(cid)
                continue

        cluster_accepts[cid] += 1
        if cluster_rejections[cid] > 0:
            _refresh_cluster_precision(cid)

        # Update topic & cluster redundancy strictly against the newly accepted item
        if remaining_count > 0:
            if cand_dense_vecs is not None:
                item_sims = np.clip(cand_dense_vecs @ cand_dense_vecs[ci], 0.0, 1.0)
            else:
                item_sims = np.zeros(m, dtype=np.float32)
                for tok, w_a in db_sparse[cand.db_idx].items():
                    for rj, w_b in sparse_postings.get(tok, ()):
                        item_sims[rj] += w_a * w_b
                np.clip(item_sims, 0.0, 1.0, out=item_sims)

            same_cluster = np.fromiter(
                (1.0 if c_id == cid else 0.0 for c_id in cluster_ids),
                dtype=np.float32,
                count=m,
            )
            topic_red = np.minimum(1.0, 0.60 * item_sims + 0.40 * same_cluster)
            np.maximum(max_topic_red, topic_red, out=max_topic_red)

        verified_matches.append(
            DBViralMatch(
                bot_name=item.bot_name,
                db_item_id=item.item_id,
                composite_id=item.composite_id,
                title=item.title,
                url=item.url,
                source=item.source,
                domain=item.domain,
                published_at=item.published_at or item.created_at,
                db_relevance_score=item.relevance_score,
                bottleneck_addressed=item.bottleneck_addressed,
                specific_tech=item.specific_tech,
                why_it_matters=item.why_it_matters,
                thesis=item.thesis,
                matched_cluster_id=cid,
                matched_trend_label=trend.label,
                matched_platforms=trend.platforms,
                matched_trend_score=trend.trend_score,
                combined_match_score=round(cand.combined * 100.0, 1),
                semantic_similarity=round(cand.sem_sim, 3),
                lexical_overlap=round(cand.lex_sim, 3),
                similarity_backend=backend,
                shared_terms=cand.shared_terms,
                match_utility_score=cand.utility,
                information_gain=cand.info_gain,
                corroboration_type=cand.corroboration_type,
                match_type=match_type if match_type in {"direct", "adjacent"} else "direct",
                llm_verified=llm_verified,
            )
        )

    calibration_telemetry: dict[str, Any] | None = None
    if dense_cal is not None:
        calibration_telemetry = {
            "model_id": backend,
            "dimensions": dense_dims,
            "bg_median": round(dense_cal.bg_median, 4),
            "bg_sigma": round(dense_cal.bg_sigma, 4),
            "baseline": round(dense_cal.baseline, 4),
            "entry_threshold": round(dense_cal.entry_threshold, 4),
            "drift_guard": round(dense_cal.drift_guard, 4),
            "source": dense_cal.source,
            "sample_count": dense_cal.sample_count,
        }

    if verified_matches:
        bots_hit = sorted({m.bot_name for m in verified_matches})
        result: dict[str, Any] = {
            "has_viral_db_matches": "YES",
            "matched_count": len(verified_matches),
            "similarity_backend": backend,
            "filtered_low_utility_count": below_utility_floor,
            "summary": (
                f"YES — {len(verified_matches)} database item(s) across {', '.join(bots_hit)} "
                f"matched active external trends (backend: {backend})."
            ),
            "matched_database_items": [m.to_dict() for m in verified_matches],
        }
        if calibration_telemetry is not None:
            result["dense_calibration"] = calibration_telemetry
        return result

    result = {
        "has_viral_db_matches": "NO",
        "matched_count": 0,
        "similarity_backend": backend,
        "filtered_low_utility_count": below_utility_floor,
        "summary": (
            f"NO — None of the {len(db_items)} loaded bot DB items met the external trend match "
            f"criteria (backend: {backend})."
        ),
        "matched_database_items": [],
    }
    if calibration_telemetry is not None:
        result["dense_calibration"] = calibration_telemetry
    return result
