"""Cross-matcher (Track 2A) and Track 2B pre-viral facade for the 3 upstream bot databases.

Architectural guarantees (zero brittle platform bans, zero circular leakage):
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations, dense centroid reuse, and
  Szymkiewicz–Simpson lexical overlap.
- Utility-First Pairing & Continuous Information Gain:
  Instead of sorting solely by raw text similarity (which lets a 100%-similar self-echo
  on a weak 1-signal cluster beat a 75%-similar specialist report on a major wave) or
  hard-banning any platform (which would blind the radar to genuine HN-first breakouts),
  every `(db_item, external_cluster)` pair is scored by continuous Match Utility:
      U = 100 * (0.45 * S_match + 0.35 * T_norm + 0.20 * Q_db) * I_gain
  where `I_gain` continuously rewards independent cross-source corroboration (1.0),
  mildly discounts same-platform related threads (0.68..0.85), and scales exact
  same-origin self-echoes solely by cluster evidence confidence (0.22..0.58) so weak
  self-echoes sink naturally below `min_match_utility` while genuine mid-to-major
  exclusive breakouts survive without quadratic trend_score double-damping.
- Incremental O(M*K) Online Maximal Marginal Relevance (MMR) Diversity Reranking:
  Strongly diversifies overlapping topics and shared clusters (`0.55 * item_sim +
  0.35 * same_cluster`) while using only a light same-source tie-breaker (`0.07`,
  or `0.18` for consecutive same-origin self-echoes) so a prolific high-signal source
  like `arXiv` or `Semiconductor Engineering` is never penalized across unrelated
  topics. Maintains incremental `max_red` state (avoiding O(M^3) CPU spinlocks on
  multi-thousand-item DBs), pre-caps the MMR pool before similarity matrix allocation,
  stops cleanly at `max_matches` or once an active LLM verification budget is spent,
  and updates redundancy only on LLM-accepted matches.
- If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using an X/Twitter Phoenix-calibrated pre-viral engine.
"""

from __future__ import annotations

import logging
import re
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

log = logging.getLogger(__name__)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_SHOW_HN_PREFIX_RE = re.compile(r"^show\s+hn\b", re.IGNORECASE)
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
    source_bucket: str


def _normalize_title_for_dedup(title: str) -> str:
    """Normalize a title for self-echo detection across HN/aggregator prefixes."""
    stripped = _HN_PREFIX_RE.sub("", (title or "").strip().lower())
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _infer_db_origin_platform(item: BotDBItem) -> str | None:
    """Infer whether a DB item originated from one of the same live platforms as Output 1."""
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
    """Group items by source bucket for soft MMR source-diversity scoring."""
    if _SHOW_HN_PREFIX_RE.match((item.title or "").strip()):
        return "show_hn"
    src = (item.source or "").strip().lower()
    if "hacker news" in src or "hackernews" in src or src in {"hn", "hn_algolia"}:
        return "hacker_news"
    return src or item.bot_name


def _compute_information_gain(
    db_origin: str | None,
    canon_db_url: str,
    norm_db_title: str,
    trend: ExternalTrendCluster,
    cluster_urls: set[str],
    cluster_titles: set[str],
    cluster_platforms: set[str],
) -> tuple[float, str]:
    """Compute continuous Information Gain factor in [0.22, 1.00] without hard platform bans.

    - Independent cross-source validation (specialist DB -> HN, OR HN DB -> multi-platform wave):
      `1.00` (`cross_source`).
    - Same-platform related (different URL & title on single-platform cluster):
      `0.68 .. 0.85` scaled by cluster evidence confidence (`same_platform_related`).
    - Exact same-origin self-echo (same URL or title on single-platform cluster from own origin):
      `0.22 .. 0.58` scaled linearly by `evidence_confidence` (`self_echo`). Because
      `trend_score` already enters `base_utility` linearly, scaling `I_gain` strictly by
      `evidence_confidence` avoids quadratic double-damping: weak low-confidence self-echoes
      still drop below `min_match_utility`, while solid mid-to-major exclusive breakouts
      remain eligible cleanly below independent cross-source matches.
    """
    if db_origin is None or cluster_platforms != {db_origin}:
        return 1.0, "cross_source"

    conf = max(0.0, min(1.0, float(trend.evidence_confidence)))
    is_exact_self = (
        canon_db_url in cluster_urls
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
    """Unified 0-100 Track 2A Match Utility fusing semantic fit, trend momentum, DB conviction & info gain."""
    s_fit = max(0.0, min(1.0, float(combined_sim)))
    t_norm = max(0.0, min(1.0, float(trend.trend_score) / 100.0))
    q_db = 0.65 + 0.35 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))
    base_utility = 0.45 * s_fit + 0.35 * t_norm + 0.20 * q_db
    return round(min(100.0, max(0.0, 100.0 * base_utility * info_gain)), 1)


def _compute_candidate_item_similarity(
    candidates: list[_MatchCandidate],
    db_dense: np.ndarray | None,
    db_sparse: list[dict[str, float]],
) -> np.ndarray:
    """Compute pairwise semantic similarity among surviving Track 2A candidates for MMR."""
    m = len(candidates)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32)
    idxs = [c.db_idx for c in candidates]
    if db_dense is not None:
        sub = db_dense[idxs]
        return np.clip(sub @ sub.T, 0.0, 1.0)
    sub_sparse = [db_sparse[i] for i in idxs]
    return sparse_cosine_similarity_matrix(sub_sparse, sub_sparse)


def _pairwise_redundancy(
    cand_a: _MatchCandidate,
    cand_b: _MatchCandidate,
    item_sim: float,
) -> float:
    """Soft redundancy in [0, 1] prioritizing topic/cluster diversity with a light source tie-breaker.

    Strong topic/cluster terms (`0.55 * item_sim + 0.35 * same_cluster`) prevent duplicate
    coverage of the same story, while the light same-source tie-breaker (`0.07`, ~2.7 utility pts)
    ensures prolific specialist sources (e.g. arXiv, Semiconductor Engineering) are never
    unfairly demoted below weaker sources when they legitimately cover distinct topics.
    Consecutive same-origin `self_echo` matches carry a firmer `0.18` source penalty.
    """
    same_cluster = 1.0 if cand_a.trend.cluster_id == cand_b.trend.cluster_id else 0.0
    same_source = 1.0 if cand_a.source_bucket == cand_b.source_bucket else 0.0
    both_self_echo = (
        cand_a.corroboration_type == "self_echo"
        and cand_b.corroboration_type == "self_echo"
    )
    source_weight = 0.18 if both_self_echo else 0.07
    return min(1.0, 0.55 * max(0.0, item_sim) + 0.35 * same_cluster + source_weight * same_source)


def match_db_items_to_external_trends(
    external_trends: list[ExternalTrendCluster],
    db_items: list[BotDBItem],
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: DualLLMClient | None = None,
    match_threshold: float = 0.18,
    dense_match_threshold: float = 0.52,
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

    # Precompute cluster metadata for continuous information-gain evaluation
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

    dense_sem_floor = min(0.40, eff_threshold - 0.06)
    candidates: list[_MatchCandidate] = []
    seen_urls: set[str] = set()
    below_utility_floor = 0

    for db_idx, item in enumerate(db_items):
        canon_db_url = canonicalize_url(item.url)
        if not canon_db_url or canon_db_url in seen_urls:
            continue

        db_origin = _infer_db_origin_platform(item)
        norm_db_title = _normalize_title_for_dedup(item.title)

        best_cand: _MatchCandidate | None = None
        any_above_sim = False

        for t_idx, trend in enumerate(external_trends):
            sem_sim = float(semantic_sim_mat[db_idx, t_idx])

            # Fast pre-filter before lexical overlap to avoid redundant set ops on low-sim pairs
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

            if combined < eff_threshold:
                continue

            any_above_sim = True
            info_gain, corr_type = _compute_information_gain(
                db_origin=db_origin,
                canon_db_url=canon_db_url,
                norm_db_title=norm_db_title,
                trend=trend,
                cluster_urls=cluster_urls[t_idx],
                cluster_titles=cluster_titles[t_idx],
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
                    source_bucket=_source_bucket_key(item),
                )

        if best_cand is not None:
            if best_cand.utility >= float(min_match_utility):
                seen_urls.add(canon_db_url)
                candidates.append(best_cand)
            elif any_above_sim:
                below_utility_floor += 1

    if below_utility_floor:
        log.info(
            "Track 2A utility gate (min=%.1f) filtered %d low-utility/weak self-echo candidate(s).",
            min_match_utility,
            below_utility_floor,
        )

    # Sort descending by utility and cap MMR working pool BEFORE allocating cand_sim_mat
    # so large multi-thousand-item DB corpora stay low-RAM and sub-millisecond on 1 GB droplets.
    candidates.sort(
        key=lambda c: (c.utility, c.combined, c.item.relevance_score),
        reverse=True,
    )
    total_candidates = len(candidates)
    pool_limit = max(150, max(0, int(max_matches)) * 8, max(0, int(max_llm_verifications)) * 10)
    if total_candidates > pool_limit:
        candidates = candidates[:pool_limit]
    if total_candidates:
        log.info(
            "Track 2A MMR pool: %d candidate(s) above utility floor (evaluating top %d, max_matches=%d).",
            total_candidates,
            len(candidates),
            max_matches,
        )

    # Incremental O(M*K) online Maximal Marginal Relevance (MMR) selection.
    # Maintains `max_red[ci]` updated only against the newly accepted item — mathematically
    # identical to full pairwise rescanning, immune to O(M^3) CPU spinlocks, and never
    # distorted by LLM-rejected false positives.
    cand_sim_mat = _compute_candidate_item_similarity(candidates, db_dense, db_sparse)
    lam = max(0.0, min(1.0, float(mmr_lambda)))

    remaining: list[int] = list(range(len(candidates)))
    max_red: list[float] = [0.0] * len(candidates)
    has_accepted = False
    verified_matches: list[DBViralMatch] = []
    llm_checks = 0

    while remaining:
        if max_matches > 0 and len(verified_matches) >= max_matches:
            break
        if (
            llm_client is not None
            and max_llm_verifications > 0
            and llm_checks >= max_llm_verifications
            and llm_client.has_available_provider()
        ):
            break

        if not has_accepted:
            pick_pos = 0
        else:
            best_pos = 0
            best_mmr = -1e9
            for pos, ci in enumerate(remaining):
                mmr_val = lam * (candidates[ci].utility / 100.0) - (1.0 - lam) * max_red[ci]
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_pos = pos
            pick_pos = best_pos

        ci = remaining.pop(pick_pos)
        cand = candidates[ci]
        trend = cand.trend
        item = cand.item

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

        has_accepted = True
        for rj in remaining:
            red = _pairwise_redundancy(candidates[rj], cand, float(cand_sim_mat[rj, ci]))
            if red > max_red[rj]:
                max_red[rj] = red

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
