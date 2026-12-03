"""External trend detection using platform-normalized velocity and Average-Linkage Agglomerative Clustering.

Key guarantees:
- Operates STRICTLY on external signals (never on upstream bot DB rows).
- Computes real age-normalized engagement rates, within-platform percentile ranks,
  median-normalized intensity and acceleration (so lower-volume specialist platforms
  like HF Daily Papers and Lobste.rs compete fairly against HN/GitHub), and real
  snapshot-to-snapshot engagement deltas from `StateStore`.
- Computes z-scores ONLY when `StateStore` has >= 10 real historical snapshots
  for that platform (no fabricated history arrays).
- Clusters related signals via order-independent Average-Linkage Agglomerative
  Clustering (UPGMA) over pairwise cosine similarity, eliminating arrival-order
  and raw-speed seed bias.
- Attaches L2-normalized cluster centroids from Call #1 dense embeddings so Track 2A
  can reuse them directly without re-embedding external clusters.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from src.models import ExternalSignal, ExternalTrendCluster
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    tokenize_technical,
)
from src.state_store import StateStore


def _parse_iso(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _agglomerative_average_linkage(
    sim_matrix: np.ndarray,
    threshold: float,
) -> list[list[int]]:
    """Order-independent Average-Linkage Agglomerative Clustering (UPGMA).

    Repeatedly merges the globally closest pair of active clusters using the exact
    Lance-Williams UPGMA average-linkage update rule until no remaining pair meets
    `threshold`. Because merges depend strictly on pairwise similarity rather than
    arrival speed, high-volume platforms cannot trap borderline posts into early seeds.
    """
    n = int(sim_matrix.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    work = np.asarray(sim_matrix, dtype=np.float64).copy()
    work = 0.5 * (work + work.T)
    np.fill_diagonal(work, -1.0)

    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    active = np.ones(n, dtype=bool)

    while len(clusters) > 1:
        flat_idx = int(np.argmax(work))
        a, b = divmod(flat_idx, n)
        best_sim = float(work[a, b])
        if best_sim < threshold or a == b or not active[a] or not active[b]:
            break

        if a > b:
            a, b = b, a

        s_a = sizes[a]
        s_b = sizes[b]
        s_new = s_a + s_b

        new_row = (s_a * work[a] + s_b * work[b]) / float(s_new)
        work[a, :] = np.where(active, new_row, -1.0)
        work[:, a] = work[a, :]
        work[a, a] = -1.0

        active[b] = False
        work[b, :] = -1.0
        work[:, b] = -1.0

        clusters[a].extend(clusters.pop(b))
        sizes[a] = s_new
        del sizes[b]

    return list(clusters.values())


def enrich_signal_velocities(
    signals: list[ExternalSignal],
    state_store: StateStore,
) -> list[ExternalSignal]:
    """Compute real engagement rates, observed snapshot deltas, and baseline z-scores."""
    for sig in signals:
        eng_total = sig.score + 2.0 * sig.comments + 1.5 * sig.shares
        eng_rate = eng_total / max(1.0, sig.age_hours)
        sig.engagement_total = round(eng_total, 2)
        sig.engagement_rate_per_hour = round(eng_rate, 3)

        prev = state_store.get_previous_snapshot(sig.signal_id)
        if prev is not None:
            dt_prev = _parse_iso(str(prev["observed_at_utc"]))
            dt_now = _parse_iso(sig.fetched_at_utc)
            elapsed_h = (dt_now - dt_prev).total_seconds() / 3600.0
            if elapsed_h >= 0.05:  # >= 3 minutes between observations
                delta_eng = max(0.0, eng_total - float(prev["engagement_total"]))
                sig.delta_engagement = round(delta_eng, 2)
                sig.delta_rate_per_hour = round(delta_eng / elapsed_h, 3)

        baseline = state_store.get_platform_rate_baseline(sig.platform)
        if baseline is not None:
            mean, std, _ = baseline
            sig.velocity_z_score = round((eng_rate - mean) / std, 3)
            sig.has_historical_baseline = True
        else:
            sig.velocity_z_score = None
            sig.has_historical_baseline = False

        state_store.record_snapshot(
            signal_id=sig.signal_id,
            platform=sig.platform,
            observed_at_utc=sig.fetched_at_utc,
            score=sig.score,
            comments=sig.comments,
            shares=sig.shares,
            engagement_total=eng_total,
            engagement_rate_per_hour=eng_rate,
        )

    return signals


def detect_external_trends(
    signals: list[ExternalSignal],
    state_store: StateStore,
    embedding_engine: EmbeddingEngine | None = None,
    similarity_threshold: float = 0.28,
    top_n: int | None = 12,
) -> list[ExternalTrendCluster]:
    """Enrich external signals with platform-normalized velocity, cluster via UPGMA, and rank."""
    if not signals:
        return []

    enrich_signal_velocities(signals, state_store)

    # Compute within-platform percentile ranks (0.0 -> 1.0) and per-platform median rates
    # so top HF Daily Papers or Lobste.rs threads compete fairly against raw HN/GitHub scales.
    by_platform: dict[str, list[ExternalSignal]] = defaultdict(list)
    for sig in signals:
        by_platform[sig.platform].append(sig)

    platform_pct: dict[str, float] = {}
    platform_sizes: dict[str, int] = {}
    platform_median_rate: dict[str, float] = {}
    for plat, plat_sigs in by_platform.items():
        ordered = sorted(plat_sigs, key=lambda s: s.engagement_rate_per_hour)
        n = len(ordered)
        platform_sizes[plat] = n
        denom = max(1, n - 1)
        for rank, s in enumerate(ordered):
            platform_pct[s.signal_id] = (rank / denom) if n > 1 else 0.5
        mid = n // 2
        if n % 2 == 1:
            med = ordered[mid].engagement_rate_per_hour
        else:
            med = 0.5 * (
                ordered[mid - 1].engagement_rate_per_hour
                + ordered[mid].engagement_rate_per_hour
            )
        platform_median_rate[plat] = max(1.0, float(med))

    # Use focused match_text() so external signal vectors stay cached and directly
    # reusable as cluster centroids in Track 2A without re-embedding.
    texts = [s.match_text() for s in signals]
    tfidf_sparse, idf, _ = compute_tfidf_sparse(texts)

    dense_mat: np.ndarray | None = None
    backend = "tfidf_bm25"
    if embedding_engine is not None:
        dense_mat, backend = embedding_engine.embed_texts(texts)

    # Dense cosine similarity lives on a higher baseline scale (~0.72) than sparse TF-IDF (~0.28)
    if dense_mat is not None and dense_mat.shape[0] == len(signals):
        sim_matrix = np.clip(dense_mat @ dense_mat.T, 0.0, 1.0)
        eff_threshold = max(0.72, similarity_threshold)
    else:
        sim_matrix = sparse_cosine_similarity_matrix(tfidf_sparse, tfidf_sparse)
        eff_threshold = similarity_threshold
        backend = "tfidf_bm25"

    # Order-independent Average-Linkage Agglomerative Clustering (UPGMA)
    cluster_indices = _agglomerative_average_linkage(sim_matrix, eff_threshold)

    clusters: list[ExternalTrendCluster] = []
    for members in cluster_indices:
        member_sigs = [signals[i] for i in members]
        # Rank cluster members by platform-normalized standing so a #1 HF paper or Lobste.rs
        # thread leads the cluster rather than being overwritten by a mediocre HN thread.
        member_sigs.sort(
            key=lambda s: (
                platform_pct.get(s.signal_id, 0.5),
                s.engagement_rate_per_hour / platform_median_rate.get(s.platform, 1.0),
                s.velocity_z_score if s.velocity_z_score is not None else -1e9,
                s.engagement_rate_per_hour,
            ),
            reverse=True,
        )
        lead = member_sigs[0]
        platforms = sorted({s.platform for s in member_sigs})

        total_eng = sum(s.engagement_total for s in member_sigs)
        max_rate = max(s.engagement_rate_per_hour for s in member_sigs)
        delta_rates = [s.delta_rate_per_hour for s in member_sigs if s.delta_rate_per_hour is not None]
        max_delta = max(delta_rates) if delta_rates else None
        z_scores = [s.velocity_z_score for s in member_sigs if s.velocity_z_score is not None]
        avg_z = (sum(z_scores) / len(z_scores)) if z_scores else None

        # Top distinctive corpus-weighted terms across cluster
        term_counts: Counter[str] = Counter()
        for s in member_sigs:
            for tok in set(tokenize_technical(f"{s.title} {' '.join(s.tags)}")):
                term_counts[tok] += 1
        top_terms = sorted(
            term_counts.keys(),
            key=lambda t: (term_counts[t], idf.get(t, 1.0)),
            reverse=True,
        )[:8]

        # Transparent, scale-invariant 0-100 ranking score:
        # 1. Platform-normalized engagement velocity (percentile rank + median-normalized intensity)
        # 2. Cross-platform corroboration bonus
        # 3. Cluster size corroboration bonus
        # 4. Median-normalized snapshot acceleration + historical baseline z-score bonus
        best_vel_pts = 0.0
        for s in member_sigs:
            if platform_sizes.get(s.platform, 0) >= 3:
                rel_rate = s.engagement_rate_per_hour / platform_median_rate.get(s.platform, 1.0)
                pts = 32.0 * platform_pct.get(s.signal_id, 0.5) + min(
                    13.0, 6.5 * math.log1p(rel_rate)
                )
            else:
                pts = min(45.0, 12.0 * math.log1p(s.engagement_rate_per_hour))
            if pts > best_vel_pts:
                best_vel_pts = pts
        velocity_pts = min(45.0, best_vel_pts)

        platform_pts = min(25.0, 12.5 * (len(platforms) - 1))
        volume_pts = min(15.0, 5.0 * math.log1p(len(member_sigs)))

        accel_pts = 0.0
        rel_deltas = [
            s.delta_rate_per_hour / platform_median_rate.get(s.platform, 1.0)
            for s in member_sigs
            if s.delta_rate_per_hour is not None and s.delta_rate_per_hour > 0
        ]
        if rel_deltas:
            accel_pts += min(10.0, 5.0 * math.log1p(max(rel_deltas)))
        if avg_z is not None and avg_z > 0:
            accel_pts += min(10.0, 4.0 * avg_z)
        trend_score = round(min(100.0, velocity_pts + platform_pts + volume_pts + accel_pts), 2)

        # Compute L2-normalized centroid from member dense vectors for zero-cost Track 2A reuse
        centroid_vec: list[float] | None = None
        centroid_backend = ""
        if dense_mat is not None and dense_mat.shape[0] == len(signals):
            mean_vec = np.mean(dense_mat[members], axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 0.0:
                mean_vec = mean_vec / norm
            centroid_vec = mean_vec.tolist()
            centroid_backend = backend

        cid = hashlib.sha1(f"{lead.title}:{','.join(platforms)}".encode("utf-8")).hexdigest()[:12]
        clusters.append(
            ExternalTrendCluster(
                cluster_id=f"ext_{cid}",
                label=lead.title[:120],
                signals=member_sigs,
                platforms=platforms,
                total_engagement=round(total_eng, 2),
                max_engagement_rate_per_hour=round(max_rate, 3),
                max_delta_rate_per_hour=round(max_delta, 3) if max_delta is not None else None,
                avg_velocity_z=round(avg_z, 3) if avg_z is not None else None,
                has_historical_baseline=bool(z_scores),
                trend_score=trend_score,
                top_terms=top_terms,
                similarity_backend=backend,
                centroid_embedding=centroid_vec,
                centroid_backend=centroid_backend,
            )
        )

    clusters.sort(
        key=lambda c: (
            c.trend_score,
            len(c.platforms),
            max((platform_pct.get(s.signal_id, 0.5) for s in c.signals), default=0.0),
            c.avg_velocity_z if c.avg_velocity_z is not None else -1e9,
            c.max_engagement_rate_per_hour,
        ),
        reverse=True,
    )
    return clusters if top_n is None else clusters[:top_n]
