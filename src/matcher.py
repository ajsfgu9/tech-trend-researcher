"""Cross-matcher (Track 2A) and pre-viral standalone X scorer (Track 2B) for the 3 upstream bot databases.

Zero circular leakage:
- Track 2A compares upstream bot DB items strictly against live external trend clusters
  using focused `match_text()` representations and overlap-coefficient lexical scoring.
  When clusters already carry L2-normalized dense centroids from external clustering
  (matching the active embedding backend), Track 2A reuses them directly so external
  clusters are never re-embedded unnecessarily.
  If Output 1 is empty, Track 2A strictly returns `has_viral_db_matches: "NO"` with 0 matches.
- Track 2B scores fresh, high-relevance DB items directly for standalone pre-viral X/Twitter
  potential (clearly separated from Track 2A external matches) so first-mover stories are
  captured BEFORE Hacker News or GitHub picks them up.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.models import BotDBItem, DBViralMatch, ExternalTrendCluster, PreViralPick
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    weighted_lexical_overlap,
)

log = logging.getLogger(__name__)

FLAGSHIP_ENTITIES: tuple[str, ...] = (
    "nvidia", "tsmc", "asml", "openai", "anthropic", "google", "deepmind", "amd",
    "intel", "broadcom", "meta", "apple", "tesla", "sk hynix", "micron", "samsung",
    "deepseek", "xai", "spacex", "huawei", "smic", "arm", "qualcomm", "cerebras",
    "groq", "blackwell", "rubin", "cowos", "hbm4", "hbm3e", "cuda", "sglang", "vllm",
)

SHOCK_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|x\b|nm\b|gb\b|tb\b|mw\b|gw\b|kw\b|ms\b|us\b|ns\b|"
    r"tflops\b|tops\b|ghz\b|mhz\b|billion\b|million\b|kv\b|tok/s\b|tokens/s\b)|\$\d+(?:\.\d+)?[bmk]?\b",
    re.IGNORECASE,
)

DEBATE_TRIGGER_TERMS: tuple[str, ...] = (
    "bottleneck", "warpage", "yield", "shortage", "ceiling", "limit", "breakthrough",
    "cuts", "replaces", "cheaper", "faster", "latency", "thermal", "power", "ban",
    "tariff", "margin", "disaggregated", "collapse", "outperforms", "beats", "failure",
)


def _parse_pub_dt(raw: str) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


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
                published_at=item.published_at,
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


def _score_previral_deterministic(item: BotDBItem, now: datetime) -> tuple[float, list[str]]:
    """Transparent heuristic pre-viral X score (0-100) used for shortlisting and --no-llm fallback."""
    text = f"{item.title} {item.specific_tech} {item.bottleneck_addressed} {item.why_it_matters}"
    low = text.lower()
    drivers: list[str] = []

    # 1. Base relevance (up to 30 pts)
    rel_pts = max(0.0, min(30.0, (item.relevance_score - 6.0) * 7.5))

    # 2. Flagship entity tie-in (up to 25 pts)
    entities_hit = [ent for ent in FLAGSHIP_ENTITIES if re.search(rf"\b{re.escape(ent)}\b", low)]
    ent_pts = min(25.0, 15.0 + 5.0 * (len(entities_hit) - 1)) if entities_hit else 0.0
    if entities_hit:
        drivers.append(f"Flagship entity: {', '.join(entities_hit[:3]).upper()}")

    # 3. Concrete shock number / metric (up to 20 pts)
    nums = SHOCK_NUMBER_RE.findall(text)
    num_pts = min(20.0, 14.0 + 3.0 * (len(nums) - 1)) if nums else 0.0
    if nums:
        drivers.append(f"Concrete metric: {', '.join(n.strip() for n in nums[:2])}")

    # 4. Debate / bottleneck trigger (up to 15 pts)
    triggers = [t for t in DEBATE_TRIGGER_TERMS if t in low]
    trig_pts = min(15.0, 9.0 + 3.0 * (len(triggers) - 1)) if triggers else 0.0
    if triggers:
        drivers.append(f"Bottleneck tension: {', '.join(triggers[:2])}")

    # 5. Freshness bonus (up to 10 pts)
    pub_dt = _parse_pub_dt(item.published_at)
    fresh_pts = 5.0
    if pub_dt is not None:
        age_h = max(0.0, (now - pub_dt).total_seconds() / 3600.0)
        if age_h <= 24.0:
            fresh_pts = 10.0
            drivers.append("Fresh (<24h)")
        elif age_h <= 48.0:
            fresh_pts = 7.0
            drivers.append("Fresh (<48h)")
        else:
            fresh_pts = 3.0

    total = round(min(100.0, rel_pts + ent_pts + num_pts + trig_pts + fresh_pts), 1)
    return total, drivers[:4]


def select_previral_standalone_picks(
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    llm_client: DualLLMClient | None = None,
    lookback_hours: int = 72,
    min_relevance: float = 7.5,
    max_picks: int = 3,
) -> list[dict[str, Any]]:
    """Track 2B: Surface fresh high-conviction DB items with high X viral potential before HN/GitHub notices."""
    if not db_items or max_picks <= 0:
        return []

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=lookback_hours)
    excluded = exclude_urls or set()

    fresh_candidates: list[tuple[float, list[str], BotDBItem]] = []
    seen_urls: set[str] = set()
    for item in db_items:
        if not item.url or item.url in excluded or item.url in seen_urls:
            continue
        if item.relevance_score < min_relevance:
            continue
        pub_dt = _parse_pub_dt(item.published_at)
        if pub_dt is not None and pub_dt < cutoff:
            continue
        seen_urls.add(item.url)
        det_score, det_drivers = _score_previral_deterministic(item, now)
        fresh_candidates.append((det_score, det_drivers, item))

    if not fresh_candidates:
        return []

    fresh_candidates.sort(key=lambda row: (row[0], row[2].relevance_score), reverse=True)
    shortlist_items = [row[2] for row in fresh_candidates[:15]]
    by_cid = {item.composite_id: item for item in shortlist_items}

    picks: list[PreViralPick] = []
    use_llm = llm_client is not None and llm_client.has_available_provider()
    if use_llm:
        llm_picks = llm_client.score_previral_db_items(shortlist_items, max_picks=max_picks)
        for lp in llm_picks:
            it = by_cid.get(lp["composite_id"])
            if it is None:
                continue
            picks.append(
                PreViralPick(
                    bot_name=it.bot_name,
                    db_item_id=it.item_id,
                    composite_id=it.composite_id,
                    title=it.title,
                    url=it.url,
                    source=it.source,
                    domain=it.domain,
                    published_at=it.published_at,
                    db_relevance_score=it.relevance_score,
                    specific_tech=it.specific_tech,
                    bottleneck_addressed=it.bottleneck_addressed,
                    x_virality_score=float(lp["x_virality_score"]),
                    virality_drivers=list(lp.get("virality_drivers") or []),
                    scoring_mode="llm",
                    x_hook=str(lp.get("x_hook") or ""),
                    sniper_reply_angle=str(lp.get("sniper_reply_angle") or ""),
                    reply_prompt=str(lp.get("reply_prompt") or ""),
                    visual_idea=str(lp.get("visual_idea") or ""),
                )
            )

    if not picks:
        for det_score, det_drivers, it in fresh_candidates[:max_picks]:
            if det_score < 50.0:
                continue
            bottleneck = it.bottleneck_addressed or it.domain or "this bottleneck"
            tech = it.specific_tech or it.title[:70]
            picks.append(
                PreViralPick(
                    bot_name=it.bot_name,
                    db_item_id=it.item_id,
                    composite_id=it.composite_id,
                    title=it.title,
                    url=it.url,
                    source=it.source,
                    domain=it.domain,
                    published_at=it.published_at,
                    db_relevance_score=it.relevance_score,
                    specific_tech=it.specific_tech,
                    bottleneck_addressed=it.bottleneck_addressed,
                    x_virality_score=det_score,
                    virality_drivers=det_drivers,
                    scoring_mode="deterministic",
                    x_hook=f"Most people are watching the headline layer, not {bottleneck}. {tech}: {it.why_it_matters}"[:240],
                    sniper_reply_angle=f"Data point worth adding on {bottleneck}: {it.title[:140]}"[:220],
                    reply_prompt=f"Does {tech[:60]} actually break {bottleneck[:60]}, or just shift the limit?",
                    visual_idea="Crop key benchmark chart or build a 3-row before/after spec table from the source.",
                )
            )

    return [p.to_dict() for p in picks]
