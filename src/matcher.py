"""Cross-matcher (Track 2A) and Track 2B early-breakthrough facade for the 3 upstream bot databases.

Discovery-first architectural guarantees (zero arbitrary publisher quotas, zero circular leakage):
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations, dense centroid reuse, exact canonical
  URL / arXiv ID artifact linking, and Szymkiewicz–Simpson lexical overlap with a zero-
  overlap dense drift guard (`>= 0.64`) so unrelated preprints do not burn LLM calls.
- Discovery-First Match Utility & Factual Corroboration Accounting:
  Every `(db_item, external_cluster)` pair is scored by continuous Match Utility:
      U = 100 * (0.42 * S_match + 0.30 * T_norm + 0.28 * Q_db) * I_gain
  where `Q_db` spans `[0.40, 1.00]` across `relevance_score` 7.0..10.0 so genuinely high-
  impact technological developments separate cleanly from routine 7.0 items, and `I_gain`
  performs factual corroboration accounting (not publisher censorship):
  - `cross_source` (`1.00`): independent external validation.
  - `same_platform_related` (`0.68..0.85`): distinct story on the same origin platform.
  - `paper_mirror` (`0.45..0.75`): exact same arXiv ID mirrored onto `hf_daily_papers` only.
  - `self_echo` (`0.22..0.58`): exact same URL/title on a single-platform cluster from its own origin.
- Full-Corpus Exact On-the-Fly MMR (Zero Pool Caps, Zero Publisher Penalties):
  Evaluates 100% of candidates clearing `min_match_utility` (no 150-item truncation and no
  25% per-source quota) using on-the-fly vectorized dot products (`cand_vecs @ cand_vecs[ci]`
  in dense mode; inverted postings in sparse mode — avoiding any MxM similarity matrix
  allocation with O(M) working buffers). Deduplicates cross-bot artifact variants
  (e.g., `/abs/` vs `/pdf/`, `http`/`www` mirrors) keeping the highest-utility record,
  deduplicates MMR strictly on **semantic topic & cluster overlap** (`0.60 * item_sim +
  0.40 * same_cluster`) with zero publisher/source-count fatigue, and updates redundancy
  state ONLY on LLM-accepted matches.
- If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using a Tech Breakthrough × Dec 2026 X Phoenix pre-viral engine.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from src.external_collectors import canonicalize_url
from src.llm_client import DualLLMClient
from src.models import BotDBItem, DBViralMatch, ExternalTrendCluster
from src.previral_x import select_previral_standalone_picks
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    weighted_lexical_overlap,
)
from src.trend_detector import _artifact_key, _extract_arxiv_id

log = logging.getLogger(__name__)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

__all__ = [
    "match_db_items_to_external_trends",
    "select_previral_standalone_picks",
]


@dataclass
class _MatchCandidate:
    db_idx: int
    utility: float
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


def _infer_db_origin_platform(item: BotDBItem) -> str | None:
    """Infer whether a DB item originated from one of the live platforms or arXiv."""
    src = (item.source or "").strip().lower()
    src_type = (item.source_type or "").strip().lower()
    title_low = (item.title or "").strip().lower()
    host = urlsplit((item.url or "").strip()).netloc.lower().removeprefix("www.")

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

    if "github" in src or "github" in src_type or host == "github.com":
        return "github"

    if "hugging face" in src or "huggingface" in src or host == "huggingface.co":
        return "hf_daily_papers"

    if "lobste.rs" in src or "lobsters" in src or host == "lobste.rs":
        return "lobsters"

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

    if db_origin is None or cluster_platforms != {db_origin}:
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


def _compute_match_utility(
    combined_sim: float,
    trend: ExternalTrendCluster,
    item: BotDBItem,
    info_gain: float,
) -> float:
    """Discovery-first 0-100 Track 2A Match Utility fusing match fit, external validation,
    technical DB conviction (wide dynamic range), and factual corroboration gain."""
    s_fit = max(0.0, min(1.0, float(combined_sim)))
    t_norm = max(0.0, min(1.0, float(trend.trend_score) / 100.0))
    q_db = 0.40 + 0.60 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))
    base_utility = 0.42 * s_fit + 0.30 * t_norm + 0.28 * q_db
    return round(min(100.0, max(0.0, 100.0 * base_utility * info_gain)), 1)


def match_db_items_to_external_trends(
    external_trends: list[ExternalTrendCluster],
    db_items: list[BotDBItem],
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: DualLLMClient | None = None,
    match_threshold: float = 0.18,
    dense_match_threshold: float = 0.58,
    max_llm_verifications: int = 15,
    max_matches: int = 15,
    min_match_utility: float = 32.0,
    mmr_lambda: float = 0.72,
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
        # whenever every cluster has a centroid from the same embedding backend as DB items.
        centroid_backends = {
            t.centroid_backend for t in external_trends if t.centroid_embedding
        }
        has_all_centroids = (
            len(centroid_backends) == 1
            and all(bool(t.centroid_embedding) for t in external_trends)
        )
        if has_all_centroids:
            expected_backend = next(iter(centroid_backends))
            db_dense_try, db_backend = embedding_engine.embed_texts(db_texts)
            if db_dense_try is not None and db_dense_try.shape[0] == len(db_items):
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
                        and tr_dense_try.shape[0] == n_trends
                        and tr_backend == db_backend
                        and tr_dense_try.shape[1] == db_dense_try.shape[1]
                    ):
                        trend_dense = tr_dense_try
                        db_dense = db_dense_try
                        backend = db_backend
        else:
            dense_mat, dense_backend = embedding_engine.embed_texts(all_texts)
            if dense_mat is not None and dense_mat.shape[0] == len(all_texts):
                trend_dense = dense_mat[:n_trends]
                db_dense = dense_mat[n_trends:]
                backend = dense_backend

    if trend_dense is not None and db_dense is not None:
        semantic_sim_mat = np.clip(db_dense @ trend_dense.T, 0.0, 1.0)
        eff_threshold = max(0.45, dense_match_threshold)
    else:
        semantic_sim_mat = sparse_cosine_similarity_matrix(db_sparse, trend_sparse)
        eff_threshold = match_threshold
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

    dense_sem_floor = max(0.40, eff_threshold - 0.06)
    zero_overlap_dense_floor = max(eff_threshold + 0.06, 0.64)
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
                if backend != "tfidf_bm25":
                    if sem_sim < dense_sem_floor:
                        continue
                elif sem_sim <= 0.0:
                    continue

            lex_sim, shared_terms = weighted_lexical_overlap(
                db_tokens[db_idx],
                trend_tokens[t_idx],
                idf,
            )

            if is_exact_artifact:
                base_combined = (
                    max(sem_sim, 0.80 * sem_sim + 0.20 * lex_sim)
                    if backend != "tfidf_bm25"
                    else (0.60 * sem_sim + 0.40 * lex_sim)
                )
                combined = max(base_combined, 0.95)
            elif backend != "tfidf_bm25":
                # Require stronger semantic similarity when there are zero shared terms
                # so dense vector drift (e.g., unrelated preprints) doesn't waste LLM calls.
                if not shared_terms and sem_sim < zero_overlap_dense_floor:
                    continue
                combined = max(sem_sim, 0.80 * sem_sim + 0.20 * lex_sim)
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
            utility = _compute_match_utility(combined, trend, item, info_gain)

            if best_cand is None or (utility, combined, trend.trend_score) > (
                best_cand.utility,
                best_cand.combined,
                best_cand.trend.trend_score,
            ):
                best_cand = _MatchCandidate(
                    db_idx=db_idx,
                    utility=utility,
                    combined=combined,
                    info_gain=info_gain,
                    corroboration_type=corr_type,
                    trend=trend,
                    item=item,
                    sem_sim=sem_sim,
                    lex_sim=lex_sim,
                    shared_terms=shared_terms,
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

    # Full-corpus O(M*K) on-the-fly online MMR:
    # Computes similarity against the 1 newly accepted vector on the fly (never allocates an MxM matrix),
    # deduplicates strictly on semantic topic & cluster overlap (`0.60 * item_sim + 0.40 * same_cluster`)
    # with zero publisher bias, and updates state ONLY on LLM-accepted matches.
    lam = max(0.0, min(1.0, float(mmr_lambda)))
    utilities = np.array([c.utility / 100.0 for c in candidates], dtype=np.float32)
    cluster_ids = [c.trend.cluster_id for c in candidates]
    remaining_mask = np.ones(m, dtype=bool)
    max_topic_red = np.zeros(m, dtype=np.float32)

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

        mmr_scores = lam * utilities - (1.0 - lam) * max_topic_red
        mmr_scores = np.where(remaining_mask, mmr_scores, -np.inf)
        ci = int(np.argmax(mmr_scores))
        if not remaining_mask[ci]:
            break

        remaining_mask[ci] = False
        remaining_count -= 1

        cand = candidates[ci]
        trend = cand.trend
        item = cand.item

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
                continue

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
                (1.0 if cid == trend.cluster_id else 0.0 for cid in cluster_ids),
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
                matched_cluster_id=trend.cluster_id,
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

    if verified_matches:
        bots_hit = sorted({m.bot_name for m in verified_matches})
        return {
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

    return {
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
