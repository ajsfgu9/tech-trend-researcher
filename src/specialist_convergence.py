"""Phase 2 Isolated Cross-Bot Specialist Convergence Radar (Zero Circular Leakage).

Detects emerging industry waves where >=2 genuinely independent specialist publishers
(e.g., Semiconductor Engineering + TrendForce + DIGITIMES + arXiv) converge on the same
technological development within 48h — even BEFORE Hacker News, GitHub, or Techmeme notice.

Architectural guarantees:
- Strictly isolated from Output 1 (`external_trends`) and Track 2A: NEVER mixes DB items
  into external trend discovery (preserving zero circular leakage).
- Reuses `EmbeddingEngine` (100% SQLite cache hits after Track 2A -> zero extra embedding cost)
  with transparent sparse TF-IDF fallback.
- Enforces strict fail-closed freshness (`resolve_item_freshness_utc`) and excludes automated
  GitHub CI/nightly/RC tags.
- Collapses exact artifact variants (`/abs/` vs `/pdf/`, `http`/`www`, `/index.html`) and
  identical normalized titles BEFORE counting independent publishers, so one paper ingested
  by two different bots NEVER triggers a false 2-source convergence alert.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from src.external_collectors import canonicalize_url
from src.models import BotDBItem, ExternalTrendCluster, SpecialistConvergenceCluster
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    tokenize_technical,
)
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import (
    _agglomerative_average_linkage,
    _artifact_key,
    _normalize_title_key,
)

log = logging.getLogger(__name__)

_AUTO_GH_TAG_RE = re.compile(
    r"^(?:"
    r"(?:ciflow|viable|trunk|nightly|canary|snapshot|dev|ci|auto|test)(?:[/._-]|$)"
    r"|[br]\d{4,}$"
    r"|(?:nightly|weekly|daily|build|dev)[._-]?\d{6,8}"
    r"|20\d{2}[._-]?\d{2}[._-]?\d{2}(?:[._-]|$)"
    r")"
    r"|(?:^|[._-])(?:rc|alpha|beta|pre)[._-]?\d+(?:$|[._-])"
    r"|\d+(?:rc|alpha|beta)\d+$",
    re.IGNORECASE,
)


def _is_automated_ci_release_url(url: str) -> bool:
    parsed = urlsplit((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        return False
    m = re.search(r"/releases/tag/(.+)$", unquote(parsed.path or ""), re.IGNORECASE)
    if not m:
        return False
    return bool(_AUTO_GH_TAG_RE.search(m.group(1).strip("/")))


def _publisher_family_key(item: BotDBItem) -> str:
    """Collapse sub-feeds (`arXiv / cs.AR`, `arXiv / cs.LG`) and URL mirrors into one publisher venue."""
    src = (item.source or "").strip().lower()
    host = urlsplit((item.url or "").strip()).netloc.lower().removeprefix("www.")

    if host.endswith("arxiv.org") or "arxiv" in src:
        return "arxiv"
    if host.endswith("biorxiv.org") or "biorxiv" in src:
        return "biorxiv"
    if host.endswith("medrxiv.org") or "medrxiv" in src:
        return "medrxiv"
    if host == "github.com" or "github" in src:
        parts = [p for p in urlsplit((item.url or "").strip()).path.split("/") if p]
        return f"github:{parts[0].lower()}" if parts else "github"
    if host == "huggingface.co" or "hugging face" in src or "huggingface" in src:
        return "huggingface"
    if host == "news.ycombinator.com" or "hacker news" in src or src in {"hn", "hn_algolia"}:
        return "hacker_news"
    if host:
        return host
    return src or item.bot_name


def detect_specialist_convergence(
    db_items: list[BotDBItem],
    external_trends: list[ExternalTrendCluster] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    lookback_hours: int = 48,
    min_relevance: float = 7.5,
    min_independent_publishers: int = 2,
    dense_threshold: float = 0.74,
    sparse_threshold: float = 0.32,
    max_clusters: int = 5,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Cluster fresh (<=48h) upstream bot DB records via UPGMA and surface topics where
    >=2 genuinely independent specialist publishers converge."""
    if not db_items or max_clusters <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)

    # 1. Strict fail-closed freshness filter + cross-bot artifact deduplication
    fresh_by_artifact: dict[str, tuple[BotDBItem, float]] = {}
    for item in db_items:
        if not item.url or item.relevance_score < float(min_relevance):
            continue
        if _is_automated_ci_release_url(item.url):
            continue
        is_fresh, _eff_dt, age_h, _reason = resolve_item_freshness_utc(
            published_at=item.published_at,
            created_at=item.created_at,
            url=item.url,
            source_type=item.source_type,
            now_utc=now,
            lookback_hours=lookback_hours,
        )
        if not is_fresh or age_h is None:
            continue

        akey = _artifact_key(item.url) or canonicalize_url(item.url)
        if not akey:
            continue
        prev = fresh_by_artifact.get(akey)
        if prev is None or (item.relevance_score, -age_h) > (prev[0].relevance_score, -prev[1]):
            fresh_by_artifact[akey] = (item, age_h)

    fresh_entries = list(fresh_by_artifact.values())
    if len(fresh_entries) < max(2, int(min_independent_publishers)):
        return []

    # Cap to top 250 freshest/highest-conviction rows so UPGMA O(N^2) stays sub-50ms on 1 vCPU
    if len(fresh_entries) > 250:
        fresh_entries.sort(key=lambda pair: (pair[0].relevance_score, -pair[1]), reverse=True)
        fresh_entries = fresh_entries[:250]

    items = [p[0] for p in fresh_entries]
    ages = [p[1] for p in fresh_entries]
    texts = [it.match_text() for it in items]

    # 2. Compute pairwise similarity matrix (reusing cached OpenRouter embeddings when enabled)
    tfidf_sparse, idf, _ = compute_tfidf_sparse(texts)
    dense_mat: np.ndarray | None = None
    dense_backend = ""
    if embedding_engine is not None and getattr(embedding_engine, "enabled", False):
        dm, dbk = embedding_engine.embed_texts(texts)
        if dm is not None and dm.ndim == 2 and dm.shape[0] == len(items) and dm.shape[1] > 0:
            dense_mat = dm
            dense_backend = dbk

    is_dense = dense_mat is not None
    if is_dense and dense_mat is not None:
        raw_sim = np.clip(dense_mat @ dense_mat.T, 0.0, 1.0)
        eff_thresh = float(dense_threshold)
    else:
        raw_sim = sparse_cosine_similarity_matrix(tfidf_sparse, tfidf_sparse)
        eff_thresh = float(sparse_threshold)

    # Order-independent UPGMA clustering
    cluster_indices = _agglomerative_average_linkage(raw_sim, eff_thresh)

    # Prepare Output 1 external trend comparison (to tag EARLY vs. already confirmed externally)
    ext_list = external_trends or []
    ext_dense: np.ndarray | None = None
    ext_sparse: list[dict[str, float]] = []
    if ext_list:
        if (
            is_dense
            and dense_mat is not None
            and all(bool(t.centroid_embedding) and t.centroid_backend == dense_backend for t in ext_list)
        ):
            cand_ext = np.asarray([t.centroid_embedding for t in ext_list], dtype=np.float32)
            if cand_ext.ndim == 2 and cand_ext.shape[1] == dense_mat.shape[1]:
                ext_dense = cand_ext
        if ext_dense is None:
            ext_texts = [t.match_text() for t in ext_list]
            all_sp, _, _ = compute_tfidf_sparse(texts + ext_texts)
            ext_sparse = all_sp[len(texts) :]
            tfidf_for_ext = all_sp[: len(texts)]
        else:
            tfidf_for_ext = tfidf_sparse
    else:
        tfidf_for_ext = tfidf_sparse

    ext_sat_thresh = 0.78 if (is_dense and ext_dense is not None) else 0.45
    near_dup_thresh = 0.94 if is_dense else 0.86

    clusters: list[SpecialistConvergenceCluster] = []
    for members in cluster_indices:
        if len(members) < min_independent_publishers:
            continue

        ordered_m = sorted(
            members,
            key=lambda idx: (items[idx].relevance_score, -ages[idx], items[idx].composite_id),
            reverse=True,
        )

        # Collapse syndicated identical titles or near-verbatim copies before counting publishers
        independent_members: list[int] = []
        seen_titles: set[str] = set()
        seen_pubs: dict[str, int] = {}
        for idx in ordered_m:
            it = items[idx]
            tkey = _normalize_title_key(it.title)
            if tkey and tkey in seen_titles:
                continue
            if any(float(raw_sim[idx, prev_i]) >= near_dup_thresh for prev_i in independent_members):
                continue
            pub = _publisher_family_key(it)
            if pub in seen_pubs:
                continue
            seen_pubs[pub] = idx
            if tkey:
                seen_titles.add(tkey)
            independent_members.append(idx)

        n_indep_pubs = len(independent_members)
        if n_indep_pubs < int(min_independent_publishers):
            continue

        cluster_items = [items[i] for i in independent_members]
        cluster_ages = [ages[i] for i in independent_members]
        lead = cluster_items[0]
        publishers = sorted({_publisher_family_key(it) for it in cluster_items})
        bots = sorted({it.bot_name for it in cluster_items})
        max_rel = max(it.relevance_score for it in cluster_items)
        avg_rel = sum(it.relevance_score for it in cluster_items) / len(cluster_items)
        newest_age = min(cluster_ages)

        already_in_ext = False
        matched_ext_label = ""
        if ext_list:
            if is_dense and dense_mat is not None and ext_dense is not None:
                c_vec = np.mean(dense_mat[independent_members], axis=0).astype(np.float32)
                c_norm = float(np.linalg.norm(c_vec))
                if c_norm > 0.0:
                    c_vec /= c_norm
                sims_ext = np.clip(ext_dense @ c_vec, 0.0, 1.0)
                best_e = int(np.argmax(sims_ext))
                if float(sims_ext[best_e]) >= ext_sat_thresh:
                    already_in_ext = True
                    matched_ext_label = ext_list[best_e].label[:90]
            elif ext_sparse:
                sub_sp = [tfidf_for_ext[i] for i in independent_members]
                sims_mat = sparse_cosine_similarity_matrix(sub_sp, ext_sparse)
                max_per_ext = np.max(sims_mat, axis=0)
                best_e = int(np.argmax(max_per_ext))
                if float(max_per_ext[best_e]) >= ext_sat_thresh:
                    already_in_ext = True
                    matched_ext_label = ext_list[best_e].label[:90]

        # Transparent 0-100 Specialist Convergence Score
        pub_pts = min(38.0, 22.0 + 8.0 * (n_indep_pubs - 2))
        bot_pts = min(16.0, 10.0 * (len(bots) - 1)) if len(bots) >= 2 else 0.0
        rel_norm = max(0.0, min(1.0, ((0.6 * max_rel + 0.4 * avg_rel) - 7.0) / 3.0))
        rel_pts = 28.0 * (rel_norm ** 1.2)
        fresh_pts = 18.0 * math.exp(-math.log(2.0) * (newest_age / 24.0))
        conv_score = round(min(100.0, pub_pts + bot_pts + rel_pts + fresh_pts), 1)

        term_counts: Counter[str] = Counter()
        for it in cluster_items:
            for tok in set(tokenize_technical(f"{it.title} {it.specific_tech}")):
                term_counts[tok] += 1
        top_terms = sorted(
            term_counts.keys(),
            key=lambda t: (term_counts[t], idf.get(t, 1.0)),
            reverse=True,
        )[:6]

        cid = hashlib.sha1(f"conv:{lead.title}:{','.join(publishers)}".encode("utf-8")).hexdigest()[:12]
        clusters.append(
            SpecialistConvergenceCluster(
                cluster_id=f"conv_{cid}",
                label=lead.title[:120],
                convergence_score=conv_score,
                independent_publishers=n_indep_pubs,
                publishers=publishers,
                bots=bots,
                item_count=len(members),
                max_relevance_score=round(max_rel, 1),
                avg_relevance_score=round(avg_rel, 2),
                newest_age_hours=round(newest_age, 1),
                already_in_output1=already_in_ext,
                matched_external_trend=matched_ext_label,
                lead_url=lead.url,
                lead_bot_name=lead.bot_name,
                lead_item_id=lead.item_id,
                lead_why_it_matters=lead.why_it_matters,
                top_terms=top_terms,
                items=[
                    {
                        "bot_name": it.bot_name,
                        "db_item_id": it.item_id,
                        "title": it.title,
                        "url": it.url,
                        "source": it.source,
                        "publisher_family": _publisher_family_key(it),
                        "relevance_score": it.relevance_score,
                    }
                    for it in cluster_items[:6]
                ],
            )
        )

    clusters.sort(
        key=lambda c: (
            not c.already_in_output1,
            c.convergence_score,
            c.independent_publishers,
            c.max_relevance_score,
        ),
        reverse=True,
    )
    return [c.to_dict() for c in clusters[:max_clusters]]
