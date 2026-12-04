"""Cross-matcher (Track 2A) and Track 2B pre-viral facade for the 3 upstream bot databases.

Zero circular leakage:
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations and overlap-coefficient lexical scoring.
  When clusters already carry L2-normalized dense centroids from external clustering
  (matching the active embedding backend), Track 2A reuses them directly so external
  clusters are never re-embedded unnecessarily.
- Anti-self-match & origin-independence guards prevent circular echo matches where an
  item scraped from Hacker News (e.g. a `Show HN:` launch) matches an external
  `hacker_news`-only cluster on the exact same story/platform, while preserving genuine
  cross-source validation (specialist DB -> HN, or HN DB -> multi-platform breakout).
- Diversity caps (`max_matches_per_cluster`, `max_matches_per_source`) prevent any single
  external topic or noisy feed (like `Show HN`) from dominating Track 2A output.
- If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using an X/Twitter Heavy-Ranker / Phoenix-calibrated pre-viral engine.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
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

log = logging.getLogger(__name__)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_SHOW_HN_PREFIX_RE = re.compile(r"^show\s+hn\b", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

__all__ = [
    "match_db_items_to_external_trends",
    "select_previral_standalone_picks",
]


def _normalize_title_for_dedup(title: str) -> str:
    """Normalize a title for exact self-match detection across HN/aggregator prefixes."""
    stripped = _HN_PREFIX_RE.sub("", (title or "").strip().lower())
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _infer_db_origin_platform(item: BotDBItem) -> str | None:
    """Infer whether a DB item was ingested from one of the same live platforms as Output 1."""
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


def _source_bucket_key(item: BotDBItem) -> str:
    """Group matches by source bucket for diversity capping (isolating `Show HN` launches)."""
    if _SHOW_HN_PREFIX_RE.match((item.title or "").strip()):
        return "show_hn"
    src = (item.source or "").strip().lower()
    if "hacker news" in src or "hackernews" in src or src in {"hn", "hn_algolia"}:
        return "hacker_news"
    return src or item.bot_name


def match_db_items_to_external_trends(
    external_trends: list[ExternalTrendCluster],
    db_items: list[BotDBItem],
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: DualLLMClient | None = None,
    match_threshold: float = 0.18,
    dense_match_threshold: float = 0.52,
    max_llm_verifications: int = 15,
    exclude_same_origin_echo: bool = True,
    max_matches_per_cluster: int = 2,
    max_matches_per_source: int = 2,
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
            "skipped_same_origin_echo": 0,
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

    # Precompute cluster URLs, normalized titles, and platform sets for anti-self-match checks
    cluster_urls: list[set[str]] = [
        {canonicalize_url(s.url) for s in t.signals if s.url}
        for t in external_trends
    ]
    cluster_titles: list[set[str]] = [
        {nt for s in t.signals if (nt := _normalize_title_for_dedup(s.title))}
        for t in external_trends
    ]
    cluster_platforms: list[set[str]] = [
        {p.strip().lower() for p in t.platforms if p}
        for t in external_trends
    ]

    candidates: list[tuple[float, ExternalTrendCluster, BotDBItem, float, float, list[str]]] = []
    seen_urls: set[str] = set()
    skipped_same_origin_echo = 0

    for db_idx, item in enumerate(db_items):
        canon_db_url = canonicalize_url(item.url)
        if not canon_db_url or canon_db_url in seen_urls:
            continue

        db_origin = _infer_db_origin_platform(item)
        norm_db_title = _normalize_title_for_dedup(item.title)

        best_score = 0.0
        best_trend: ExternalTrendCluster | None = None
        best_sem = 0.0
        best_lex = 0.0
        best_shared: list[str] = []

        for t_idx, trend in enumerate(external_trends):
            # Anti-circular self-match & same-origin echo guard:
            # If the DB item was scraped from platform X (e.g. Hacker News / Show HN) and the
            # external cluster ONLY exists on platform X, reject the circular echo.
            # Specialist DB items (arXiv, SemiEngineering, etc.) matching HN remain fully allowed,
            # and HN DB items that break out onto another platform (e.g. GitHub/HF) remain allowed.
            if db_origin is not None and cluster_platforms[t_idx] == {db_origin}:
                is_exact_self = (
                    canon_db_url in cluster_urls[t_idx]
                    or (bool(norm_db_title) and norm_db_title in cluster_titles[t_idx])
                )
                if exclude_same_origin_echo or is_exact_self:
                    skipped_same_origin_echo += 1
                    continue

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
            seen_urls.add(canon_db_url)
            candidates.append((best_score, best_trend, item, best_sem, best_lex, best_shared))

    if skipped_same_origin_echo:
        log.info(
            "Track 2A anti-circular guard skipped %d same-origin DB-to-external pair(s).",
            skipped_same_origin_echo,
        )

    candidates.sort(
        key=lambda row: (row[0], row[1].trend_score, row[2].relevance_score),
        reverse=True,
    )

    verified_matches: list[DBViralMatch] = []
    llm_checks = 0
    cluster_match_counts: dict[str, int] = defaultdict(int)
    source_match_counts: dict[str, int] = defaultdict(int)

    for combined, trend, item, sem_sim, lex_sim, shared_terms in candidates:
        src_bucket = _source_bucket_key(item)
        if max_matches_per_cluster > 0 and cluster_match_counts[trend.cluster_id] >= max_matches_per_cluster:
            continue
        if max_matches_per_source > 0 and source_match_counts[src_bucket] >= max_matches_per_source:
            continue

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

        cluster_match_counts[trend.cluster_id] += 1
        source_match_counts[src_bucket] += 1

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
            "skipped_same_origin_echo": skipped_same_origin_echo,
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
        "skipped_same_origin_echo": skipped_same_origin_echo,
        "summary": (
            f"NO — None of the {len(db_items)} loaded bot DB items met the external trend match "
            f"criteria (backend: {backend})."
        ),
        "matched_database_items": [],
    }
