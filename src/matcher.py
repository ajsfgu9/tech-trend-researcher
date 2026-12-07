"""Cross-matcher (Track 2A) and Track 2B pre-viral facade for the 3 upstream bot databases.

Architectural guarantees (zero brittle platform bans, zero circular leakage):
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations, dense centroid reuse, and
  Szymkiewicz–Simpson lexical overlap, with a tighter zero-overlap dense drift guard so
  loosely related preprints do not waste LLM verification slots.
- Utility-First Pairing & Continuous Information Gain:
  Every `(db_item, external_cluster)` pair is scored by continuous Match Utility:
      U = 100 * (0.45 * S_match + 0.35 * T_norm + 0.20 * Q_db) * I_gain
  where `I_gain` rewards independent cross-source corroboration (`1.00`), softly
  calibrates exact arXiv-to-Hugging-Face-Daily-Papers paper mirrors (`0.45..0.75`),
  mildly discounts same-platform related threads (`0.68..0.85`), and scales exact
  same-origin self-echoes by cluster confidence (`0.22..0.58`).
- Normalized Source Families + Balanced MMR Pool + Progressive Source Fatigue:
  Sub-feeds such as `arXiv / cs.AR`, `arXiv / cs.LG`, and `arXiv / quant-ph` collapse
  into a single canonical source family (`arxiv`). Before MMR runs, a source-balanced
  working pool guarantees non-arXiv specialist outlets enter alongside high-volume
  preprint feeds. Inside incremental O(M*K) MMR, topic/cluster redundancy stays cleanly
  separated from a simple progressive source-concentration curve (0.00 -> 0.06 -> 0.22
  -> 0.40 -> 0.58) so a strong source easily holds 1-2 unrelated breakthroughs without
  flooding all 6 Telegram slots.
- If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B (`src/previral_x.py`) scores strictly fresh (<=72h fail-closed) high-conviction
  DB items using an X/Twitter Phoenix-calibrated pre-viral engine.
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

log = logging.getLogger(__name__)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_SHOW_HN_PREFIX_RE = re.compile(r"^show\s+hn\b", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers)/(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)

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
    """Normalize a title for self-echo / paper-mirror detection across prefixes."""
    stripped = _HN_PREFIX_RE.sub("", (title or "").strip().lower())
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _extract_arxiv_id(url: str) -> str:
    """Extract canonical arXiv ID (e.g. `2612.01234`) from arxiv.org or huggingface.co/papers URLs."""
    m = _ARXIV_ID_RE.search((url or "").strip())
    return m.group(1) if m else ""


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


def _source_family_key(item: BotDBItem) -> str:
    """Collapse sub-feeds (`arXiv / cs.AR`, `arXiv / cs.LG`, etc.) into one canonical source family."""
    if _SHOW_HN_PREFIX_RE.match((item.title or "").strip()):
        return "show_hn"
    src = (item.source or "").strip().lower()
    host = urlsplit((item.url or "").strip()).netloc.lower().removeprefix("www.")

    if host.endswith("arxiv.org") or "arxiv" in src:
        return "arxiv"
    if host.endswith("biorxiv.org") or "biorxiv" in src:
        return "biorxiv"
    if host.endswith("medrxiv.org") or "medrxiv" in src:
        return "medrxiv"
    if (
        "hacker news" in src
        or "hackernews" in src
        or src in {"hn", "hn_algolia"}
        or host == "news.ycombinator.com"
    ):
        return "hacker_news"
    if "github" in src or host == "github.com":
        return "github"
    if "hugging face" in src or "huggingface" in src or host == "huggingface.co":
        return "huggingface"
    return src or host or item.bot_name


def _source_concentration_fatigue(accepted_count: int) -> float:
    """Progressive diversity pressure as one source family accumulates accepted Track 2A slots.

    - 0 accepted: 0.00 (pure merit)
    - 1 accepted: 0.06 (~2.3 utility pts — lets a strong source easily hold 2 unrelated topics)
    - 2 accepted: 0.22 (~8.6 utility pts — yields 3rd+ slots to other strong sources)
    - 3+ accepted: grows steeply (+0.18 per extra pick, capped at 0.65) to stop single-source floods
      without hard-banning any source if nothing else matched.
    """
    if accepted_count <= 0:
        return 0.0
    if accepted_count == 1:
        return 0.06
    return min(0.65, 0.22 + 0.18 * (accepted_count - 2))


def _select_balanced_mmr_pool(
    candidates: list[_MatchCandidate],
    pool_limit: int,
) -> list[_MatchCandidate]:
    """Build a source-balanced MMR candidate pool so high-volume feeds (e.g. arXiv)
    cannot crowd out specialist trade outlets before MMR even starts."""
    if len(candidates) <= pool_limit:
        return candidates

    per_source_quota = max(20, pool_limit // 4)
    selected: list[_MatchCandidate] = []
    overflow: list[_MatchCandidate] = []
    counts: dict[str, int] = defaultdict(int)

    for cand in candidates:
        if counts[cand.source_bucket] < per_source_quota and len(selected) < pool_limit:
            selected.append(cand)
            counts[cand.source_bucket] += 1
        else:
            overflow.append(cand)

    if len(selected) < pool_limit and overflow:
        selected.extend(overflow[: pool_limit - len(selected)])

    selected.sort(
        key=lambda c: (c.utility, c.combined, c.item.relevance_score),
        reverse=True,
    )
    return selected


def _compute_information_gain(
    db_origin: str | None,
    canon_db_url: str,
    norm_db_title: str,
    db_arxiv_id: str,
    trend: ExternalTrendCluster,
    cluster_urls: set[str],
    cluster_titles: set[str],
    cluster_arxiv_ids: set[str],
    cluster_platforms: set[str],
) -> tuple[float, str]:
    """Compute continuous Information Gain factor in [0.22, 1.00] without hard platform bans.

    - Independent cross-source validation (specialist DB -> HN, arXiv -> HN/GitHub, or HN -> multi-platform):
      `1.00` (`cross_source`).
    - Exact arXiv <-> Hugging Face Daily Papers mirror (same arXiv ID or exact title on an
      `hf_daily_papers`-only cluster): `0.45 .. 0.75` scaled by cluster confidence (`paper_mirror`).
      Preserves genuine HF-curated breakout papers without letting every mirrored preprint
      automatically beat cross-source trade/industry intelligence.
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


def _pairwise_topic_redundancy(
    cand_a: _MatchCandidate,
    cand_b: _MatchCandidate,
    item_sim: float,
) -> float:
    """Pure topic & cluster redundancy in [0, 1] (source concentration is handled progressively)."""
    same_cluster = 1.0 if cand_a.trend.cluster_id == cand_b.trend.cluster_id else 0.0
    return min(1.0, 0.55 * max(0.0, item_sim) + 0.35 * same_cluster)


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

    # Precompute cluster metadata for continuous information-gain evaluation
    cluster_urls: list[set[str]] = [
        {canonicalize_url(s.url) for s in t.signals if s.url}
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
    candidates: list[_MatchCandidate] = []
    seen_urls: set[str] = set()
    below_utility_floor = 0

    for db_idx, item in enumerate(db_items):
        canon_db_url = canonicalize_url(item.url)
        if not canon_db_url or canon_db_url in seen_urls:
            continue

        db_origin = _infer_db_origin_platform(item)
        norm_db_title = _normalize_title_for_dedup(item.title)
        db_arxiv_id = _extract_arxiv_id(item.url)
        src_family = _source_family_key(item)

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

            # Dense mode: require stronger semantic similarity when there are zero shared terms
            # so dense embedding drift (e.g., unrelated physics papers) doesn't flood candidates.
            if backend != "tfidf_bm25":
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
                norm_db_title=norm_db_title,
                db_arxiv_id=db_arxiv_id,
                trend=trend,
                cluster_urls=cluster_urls[t_idx],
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
                    source_bucket=src_family,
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

    # Sort descending by utility and build a source-balanced MMR pool BEFORE allocating
    # cand_sim_mat so high-volume preprint feeds never crowd out specialist outlets.
    candidates.sort(
        key=lambda c: (c.utility, c.combined, c.item.relevance_score),
        reverse=True,
    )
    total_candidates = len(candidates)
    pool_limit = max(150, max(0, int(max_matches)) * 8, max(0, int(max_llm_verifications)) * 10)
    if total_candidates > pool_limit:
        candidates = _select_balanced_mmr_pool(candidates, pool_limit)
    if total_candidates:
        log.info(
            "Track 2A MMR pool: %d candidate(s) above utility floor (evaluating top %d across %d source families, max_matches=%d).",
            total_candidates,
            len(candidates),
            len({c.source_bucket for c in candidates}),
            max_matches,
        )

    # Incremental O(M*K) online Maximal Marginal Relevance (MMR) selection.
    # Separates topic/cluster redundancy (`max_topic_red[ci]`) from progressive
    # source-concentration fatigue (`_source_concentration_fatigue`), updating state
    # ONLY on LLM-accepted matches so rejected false positives never distort diversity.
    cand_sim_mat = _compute_candidate_item_similarity(candidates, db_dense, db_sparse)
    lam = max(0.0, min(1.0, float(mmr_lambda)))

    remaining: list[int] = list(range(len(candidates)))
    max_topic_red: list[float] = [0.0] * len(candidates)
    accepted_source_counts: dict[str, int] = defaultdict(int)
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
                src_fat = _source_concentration_fatigue(
                    accepted_source_counts[candidates[ci].source_bucket]
                )
                eff_red = min(1.0, max_topic_red[ci] + src_fat)
                mmr_val = lam * (candidates[ci].utility / 100.0) - (1.0 - lam) * eff_red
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
        accepted_source_counts[cand.source_bucket] += 1
        for rj in remaining:
            t_red = _pairwise_topic_redundancy(candidates[rj], cand, float(cand_sim_mat[rj, ci]))
            if t_red > max_topic_red[rj]:
                max_topic_red[rj] = t_red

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
