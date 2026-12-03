"""Cross-matcher (Track 2A) and Track 2B pre-viral facade for the 3 upstream bot databases.

Zero circular leakage:
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations and overlap-coefficient lexical scoring.
  When clusters already carry L2-normalized dense centroids from external clustering
  (matching the active embedding backend), Track 2A reuses them directly so external
  clusters are never re-embedded unnecessarily.
  If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using an X/Twitter Heavy-Ranker / Phoenix-calibrated pre-viral engine.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.models import BotDBItem, DBViralMatch, ExternalTrendCluster
from src.previral_x import select_previral_standalone_picks
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    weighted_lexical_overlap,
)

log = logging.getLogger(__name__)

__all__ = [
    "match_db_items_to_external_trends",
    "select_previral_standalone_picks",
]


def match_db_items_to_external_trends(
    external_trends: list[ExternalTrendCluster],
    db_items: list[BotDBItem],
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: DualLLMClient | None = None,
    match_threshold: float = 0.18,
    dense_match_threshold: float = 0.52,
    max_llm_verifications: int = 15,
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

    candidates: list[tuple[float, ExternalTrendCluster, BotDBItem, float, float, list[str]]] = []
    seen_urls: set[str] = set()

    for db_idx, item in enumerate(db_items):
        if not item.url or item.url in seen_urls:
            continue

        best_score = 0.0
        best_trend: ExternalTrendCluster | None = None
        best_sem = 0.0
        best_lex = 0.0
        best_shared: list[str] = []

        for t_idx, trend in enumerate(external_trends):
            sem_sim = float(semantic_sim_mat[db_idx, t_idx])
            lex_sim, shared_terms = weighted_lexical_overlap(
                db_tokens[db_idx],
                trend_tokens[t_idx],
                idf,
            )

            # Dense mode: lexical overlap can boost a semantic candidate without penalizing
            # genuine paraphrases where exact tokens differ.
            if backend != "tfidf_bm25":
                if sem_sim < (eff_threshold - 0.06) and not (sem_sim >= 0.40 and len(shared_terms) >= 1):
                    continue
                combined = max(sem_sim, 0.80 * sem_sim + 0.20 * lex_sim)
            else:
                if len(shared_terms) < 1:
                    continue
                combined = 0.60 * sem_sim + 0.40 * lex_sim

            if combined > best_score:
                best_score = combined
                best_trend = trend
                best_sem = sem_sim
                best_lex = lex_sim
                best_shared = shared_terms

        if best_trend is not None and best_score >= eff_threshold:
            seen_urls.add(item.url)
            candidates.append((best_score, best_trend, item, best_sem, best_lex, best_shared))

    candidates.sort(
        key=lambda row: (row[0], row[1].trend_score, row[2].relevance_score),
        reverse=True,
    )

    verified_matches: list[DBViralMatch] = []
    llm_checks = 0

    for combined, trend, item, sem_sim, lex_sim, shared_terms in candidates:
        llm_verified: bool | None = None
        match_type = "direct"
        rationale = ""
        x_hook = ""
        sniper_reply = ""
        reply_prompt = ""
        visual_idea = ""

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
            x_hook = str(verdict.get("x_hook") or "")
            sniper_reply = str(verdict.get("sniper_reply_angle") or "")
            reply_prompt = str(verdict.get("reply_prompt") or "")
            visual_idea = str(verdict.get("visual_idea") or "")
            if llm_verified is False:
                log.info(
                    "LLM rejected false-positive match [%s #%d] vs '%s': %s",
                    item.bot_name,
                    item.item_id,
                    trend.label[:50],
                    rationale,
                )
                continue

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
                combined_match_score=round(combined * 100.0, 1),
                semantic_similarity=round(sem_sim, 3),
                lexical_overlap=round(lex_sim, 3),
                similarity_backend=backend,
                shared_terms=shared_terms,
                match_type=match_type if match_type in {"direct", "adjacent"} else "direct",
                llm_verified=llm_verified,
                llm_rationale=rationale,
                llm_x_hook=x_hook,
                llm_sniper_reply=sniper_reply,
                llm_reply_prompt=reply_prompt,
                llm_visual_idea=visual_idea,
            )
        )

    if verified_matches:
        bots_hit = sorted({m.bot_name for m in verified_matches})
        return {
            "has_viral_db_matches": "YES",
            "matched_count": len(verified_matches),
            "similarity_backend": backend,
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
        "summary": (
            f"NO — None of the {len(db_items)} loaded bot DB items met the external trend match "
            f"criteria (backend: {backend})."
        ),
        "matched_database_items": [],
    }
