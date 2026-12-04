"""Track 2B: X/Twitter-Specific Pre-Viral Detection Engine (Phoenix-Calibrated).

Replaces naive keyword addition with an X-algorithm-native, multi-signal pre-viral
engine operating strictly on fresh (<=72h fail-closed) upstream bot DB items:

1. Strict Fail-Closed 72h Freshness Gate (`src/time_utils.py`):
   - Parses RFC 2822 RSS dates, ISO-8601, scraped web strings, and Unix epochs.
   - Rejects stale published_at even when created_at is today, fails closed on
     unparseable timestamps, and catches stale URL dates stamped with utc_now().

2. X Phoenix (`xai-org/x-algorithm`) Expected Engagement Model (0-42 pts):
   - Reply, Quote & Mutual-Reply Polarity (0-16): models X Phoenix's heavy reply,
     quote-tweet, and mutual-follow reply multipliers (trade-offs, bottlenecks,
     yield cliffs, vs/replaces, margin shifts).
   - Copy-Link / DM-Share Reference Density (0-14): models X Phoenix's top-weighted
     `share_via_copy_link` (~28x a like) and `share_via_dm` + dwell-time signals
     (hard quantitative deltas, ratios, physical/latency/cost units, visual charts).
   - Out-of-Network X Liquidity Bridge (0-12): maps deep-tech mechanisms onto
     high-liquidity X cashtags & communities ($NVDA, $TSM, $ASML, OpenAI, etc.).
   - Negative-Feedback / PR-Fluff Guard (up to -18): penalizes corporate PR fluff
     that triggers X's `not_interested` / mute / scroll-past suppression.

3. Quantitative Pre-Viral Alpha Signals (0-30 pts, zero extra external API calls):
   - Source Information Asymmetry (0-9): rewards primary engineering/preprints/releases
     and specialist trade press over already-public aggregators or mainstream tech media.
   - Multi-Source / Cross-Bot Convergence (0-8): detects when >=2 independent sources
     or upstream bots converge on the same fresh bottleneck within 72h BEFORE HN/GitHub.
   - Corpus Surprise / Novelty vs. 14-Day Archive (0-7): rewards genuine breakthroughs
     over repetitive coverage echoing last week's DB archive.
   - Macro X-Wave Adjacency (0-6, or -4 if saturated): rewards fresh DB items sitting
     in the Goldilocks adjacency band of a hot Output 1 debate while penalizing topics
     already saturated externally.

4. Steep X-Native Freshness Decay (0-18 pts) + Cooldown Rotation (`StateStore`):
   - Continuous exponential half-life decay (H = 24h) aligned with X's 48h For-You
     age filter across the strict 72h refresh window.
   - Rotates out items already surfaced within `cooldown_hours` whenever unseen fresh
     candidates exist, with graceful fallback if all fresh candidates were surfaced.

5. Calibrated X-Native LLM Synthesis & Score Blending:
   - Passes full quantitative telemetry (age, convergence, novelty, cashtags, adjacent
     live trend) into `DualLLMClient.score_previral_db_items()` and ranks final picks
     by `blended_previral_score = 0.60 * llm_score + 0.40 * quant_score`.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalTrendCluster, PreViralPick
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import parse_timestamp_utc, resolve_item_freshness_utc

log = logging.getLogger(__name__)

# High-liquidity X entities mapped to X cashtags / liquidity anchors
ENTITY_TO_CASHTAG: dict[str, str] = {
    "nvidia": "$NVDA",
    "blackwell": "$NVDA",
    "rubin": "$NVDA",
    "cuda": "$NVDA",
    "nvlink": "$NVDA",
    "tsmc": "$TSM",
    "cowos": "$TSM",
    "cowos-l": "$TSM",
    "cowos-s": "$TSM",
    "a16": "$TSM",
    "asml": "$ASML",
    "high-na": "$ASML",
    "euv": "$ASML",
    "amd": "$AMD",
    "mi350": "$AMD",
    "mi400": "$AMD",
    "broadcom": "$AVGO",
    "micron": "$MU",
    "hbm4": "$MU",
    "hbm3e": "$MU",
    "intel": "$INTC",
    "18a": "$INTC",
    "google": "$GOOG",
    "deepmind": "$GOOG",
    "tpu": "$GOOG",
    "meta": "$META",
    "microsoft": "$MSFT",
    "amazon": "$AMZN",
    "aws": "$AMZN",
    "trainium": "$AMZN",
    "apple": "$AAPL",
    "tesla": "$TSLA",
    "optimus": "$TSLA",
    "arm": "$ARM",
    "qualcomm": "$QCOM",
    "marvell": "$MRVL",
    "astera": "$ALAB",
    "synopsys": "$SNPS",
    "cadence": "$CDNS",
    "applied materials": "$AMAT",
    "lam research": "$LRCX",
    "ionq": "$IONQ",
    "rigetti": "$RGTI",
    "oklo": "$OKLO",
    "constellation": "$CEG",
    "bloom energy": "$BE",
    "nebius": "$NBIS",
}

# Non-ticker flagship X ecosystems that still command massive out-of-network X reach
FLAGSHIP_PRIVATE_ENTITIES: tuple[str, ...] = (
    "openai",
    "anthropic",
    "claude",
    "deepseek",
    "xai",
    "grok",
    "spacex",
    "sk hynix",
    "samsung",
    "huawei",
    "ascend",
    "smic",
    "cerebras",
    "groq",
    "tenstorrent",
    "sglang",
    "vllm",
    "triton",
    "pytorch",
    "quantinuum",
    "psiquantum",
    "helion",
    "commonwealth fusion",
    "figure ai",
    "unitree",
    "crispr",
)

# High-value quantitative deltas & engineering units (excludes bare calendar years)
QUANT_BENCHMARK_RE = re.compile(
    r"(?:"
    r"\$\d+(?:\.\d+)?\s*(?:[bmk]\b|billion\b|million\b|trillion\b|/[a-z]+)"
    r"|\b\d+(?:\.\d+)?\s*(?:%"
    r"|x\b|nm\b|um\b|mm\b|gb\b|tb\b|pb\b|gb/s\b|tb/s\b|gbps\b|tbps\b"
    r"|mw\b|gw\b|kw\b|w\b|kv\b|pj/bit\b|ms\b|us\b|ns\b"
    r"|tflops\b|pflops\b|tops\b|ghz\b|mhz\b|tok/s\b|tokens/s\b|fps\b"
    r"|qubits?\b|reticles?\b|layers?\b|billion\b|million\b)"
    r"|\bphase\s*[123]\b"
    r")",
    re.IGNORECASE,
)

# Debate & reply/quote polarity triggers (models X Phoenix reply/quote/mutual-reply weights)
REPLY_POLARITY_RE = re.compile(
    r"\b(?:"
    r"bottleneck|warpage|yield|cliff|shortage|ceiling|limit|limits|scrap|defect"
    r"|vs\.?|versus|replaces?|obsoletes?|beats?|outperforms?|surpass(?:es)?|kills?"
    r"|cheaper|faster|cuts?|halves?|doubles?|triples?|slashe?s|shrinks?"
    r"|latency|thermal|power wall|memory wall|bandwidth|margin|capex|squeeze"
    r"|ban|tariff|export control|sanction|disaggregated|collapse|failure|delay"
    r"|myth|wrong|misconception|overhyped|underrated|contrarian|trade-?off|breakthrough"
    r")\b",
    re.IGNORECASE,
)

# Copy-link / DM-share & visual-dwell structure markers (models Phoenix copy-link + dwell weights)
SHARE_VISUAL_RE = re.compile(
    r"\b(?:"
    r"benchmark|benchmarks|architecture|ablation|comparison|table|curve|pareto"
    r"|scaling|die|interposer|substrate|breakdown|spec|specs|unit economics"
    r"|latency|throughput|roofline|kernel|quantization|fp4|fp8|int4|kv-?cache"
    r"|error correction|surface code|clinical trial|efficacy|stability"
    r")\b",
    re.IGNORECASE,
)

# Corporate PR fluff patterns that trigger X's `not_interested` / scroll-past penalty
PR_FLUFF_RE = re.compile(
    r"\b(?:"
    r"announces partnership|strategic partnership|joins board|board of directors"
    r"|names new|appoints|appointed as|webinar|podcast|fireside chat|panel discussion"
    r"|wins award|named a leader|magic quadrant|booth at|exhibit at|sponsor(?:ing|s)?"
    r"|press release|opens new office|ribbon cutting|hiring spree|career fair"
    r"|quarterly newsletter|weekly roundup|event recap"
    r")\b",
    re.IGNORECASE,
)

PRIMARY_HIGH_ASYMMETRY_SOURCES: tuple[str, ...] = (
    "arxiv",
    "biorxiv",
    "medrxiv",
    "github",
    "huggingface",
    "hugging face",
    "nature",
    "science",
    "ieee",
    "acm",
    "openreview",
)

SPECIALIST_TRADE_SOURCES: tuple[str, ...] = (
    "semiconductor engineering",
    "semiengineering",
    "semianalysis",
    "servethehome",
    "chips and cheese",
    "trendforce",
    "digitimes",
    "eetimes",
    "tom's hardware",
    "nextplatform",
    "next platform",
    "hpcwire",
    "world nuclear",
    "quantum insider",
    "fierce biotech",
    "endpoints news",
    "therobotreport",
    "robot report",
)

MAINSTREAM_SATURATED_SOURCES: tuple[str, ...] = (
    "the verge",
    "techcrunch",
    "cnet",
    "engadget",
    "zdnet",
    "wired",
    "reuters",
    "bloomberg",
    "cnbc",
    "forbes",
    "business insider",
    "yahoo",
    "mashable",
    "gizmodo",
)

# Already-public social/aggregator feeds (lower pre-HN asymmetry, softly calibrated rather than banned)
AGGREGATOR_PUBLIC_SOURCES: tuple[str, ...] = (
    "hacker news",
    "hackernews",
    "ycombinator",
    "show hn",
    "ask hn",
)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\b", re.IGNORECASE)

FRESHNESS_HALF_LIFE_HOURS = 24.0


@dataclass
class _FreshCandidate:
    item: BotDBItem
    effective_dt: datetime
    age_hours: float
    quant_score: float = 0.0
    drivers: list[str] = field(default_factory=list)
    cashtags: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    polarity_hits: list[str] = field(default_factory=list)
    convergence_count: int = 1
    convergence_bots: int = 1
    corpus_novelty: float = 0.75
    adjacent_trend_label: str = ""
    adjacent_trend_sim: float = 0.0
    archetype: str = "architecture_breakdown"
    recommended_format: str = "single_post_with_chart"
    breakdown: dict[str, float] = field(default_factory=dict)
    surface_count: int = 0
    in_cooldown: bool = False


def _extract_entities_and_cashtags(low_text: str) -> tuple[list[str], list[str]]:
    entities: list[str] = []
    cashtags: list[str] = []
    seen_ent: set[str] = set()
    seen_tag: set[str] = set()

    for ent, tag in ENTITY_TO_CASHTAG.items():
        if re.search(rf"\b{re.escape(ent)}\b", low_text):
            if ent not in seen_ent:
                seen_ent.add(ent)
                entities.append(ent)
            if tag not in seen_tag:
                seen_tag.add(tag)
                cashtags.append(tag)

    for ent in FLAGSHIP_PRIVATE_ENTITIES:
        if re.search(rf"\b{re.escape(ent)}\b", low_text) and ent not in seen_ent:
            seen_ent.add(ent)
            entities.append(ent)

    return entities, cashtags


def _score_source_asymmetry(item: BotDBItem) -> tuple[float, str]:
    src = f"{item.source} {item.source_type} {item.url}".lower()
    src_only = (item.source or "").strip().lower()
    # Softly calibrate HN-sourced DB items (already visible on HN, still allowed to compete on merit)
    if (
        any(k in src for k in AGGREGATOR_PUBLIC_SOURCES)
        or src_only in {"hn", "hn_algolia"}
        or bool(_HN_PREFIX_RE.match((item.title or "").strip()))
    ):
        return 2.5, ""
    if any(k in src for k in PRIMARY_HIGH_ASYMMETRY_SOURCES) or item.source_type.lower() in {
        "research",
        "preprint",
        "github_release",
    }:
        return 9.0, "Primary engineering/research source"
    if any(k in src for k in SPECIALIST_TRADE_SOURCES) or "specialist" in item.source_type.lower():
        return 7.5, "Specialist trade intelligence"
    if any(k in src for k in MAINSTREAM_SATURATED_SOURCES):
        return 1.5, ""
    return 5.0, ""


def _classify_x_archetype(
    metrics: list[str],
    polarity_hits: list[str],
    cashtags: list[str],
    item: BotDBItem,
) -> tuple[str, str]:
    low = f"{item.title} {item.bottleneck_addressed} {item.domain}".lower()
    if any(w in low for w in ("replaces", "beats", "outperforms", "vs", "versus", "kills", "obsolete")):
        return "david_vs_goliath", "single_post_with_chart"
    if cashtags and any(
        w in low for w in ("yield", "warpage", "cowos", "packaging", "wafer", "fab", "shortage", "capex", "margin", "euv", "hbm")
    ):
        return "supply_chain_alpha", "3_post_mini_thread"
    if len(metrics) >= 2:
        return "benchmark_shock", "single_post_with_chart"
    if len(polarity_hits) >= 2 or len(item.bottleneck_addressed.strip()) >= 25:
        return "contrarian_bottleneck", "3_post_mini_thread"
    return "architecture_breakdown", "single_post_with_chart"


def _compute_similarity_blocks(
    fresh_texts: list[str],
    archive_texts: list[str],
    external_trends: list[ExternalTrendCluster] | None,
    embedding_engine: EmbeddingEngine | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    """Compute (fresh_vs_fresh, fresh_vs_archive, fresh_vs_external, is_dense) matrices safely."""
    n_fresh = len(fresh_texts)
    n_arch = len(archive_texts)
    ext_list = external_trends or []
    n_ext = len(ext_list)

    if n_fresh == 0:
        return np.zeros((0, 0), dtype=np.float32), None, None, False

    # Try dense embeddings if configured (typically 100% SQLite cache hits after Track 2A)
    if embedding_engine is not None and embedding_engine.enabled:
        db_texts = fresh_texts + archive_texts
        db_dense, db_backend = embedding_engine.embed_texts(db_texts)
        if db_dense is not None and db_dense.shape[0] == len(db_texts):
            fresh_dense = db_dense[:n_fresh]
            arch_dense = db_dense[n_fresh:] if n_arch > 0 else None

            fresh_vs_fresh = np.clip(fresh_dense @ fresh_dense.T, 0.0, 1.0)
            fresh_vs_arch = (
                np.clip(fresh_dense @ arch_dense.T, 0.0, 1.0)
                if arch_dense is not None and arch_dense.shape[0] > 0
                else None
            )

            fresh_vs_ext: np.ndarray | None = None
            if n_ext > 0:
                centroid_backends = {t.centroid_backend for t in ext_list if t.centroid_embedding}
                if (
                    len(centroid_backends) == 1
                    and next(iter(centroid_backends)) == db_backend
                    and all(bool(t.centroid_embedding) for t in ext_list)
                ):
                    ext_dense = np.asarray([t.centroid_embedding for t in ext_list], dtype=np.float32)
                    if ext_dense.ndim == 2 and ext_dense.shape[1] == fresh_dense.shape[1]:
                        fresh_vs_ext = np.clip(fresh_dense @ ext_dense.T, 0.0, 1.0)
                if fresh_vs_ext is None:
                    ext_texts = [t.match_text() for t in ext_list]
                    ext_dense_try, ext_backend = embedding_engine.embed_texts(ext_texts)
                    if (
                        ext_dense_try is not None
                        and ext_backend == db_backend
                        and ext_dense_try.shape[0] == n_ext
                        and ext_dense_try.shape[1] == fresh_dense.shape[1]
                    ):
                        fresh_vs_ext = np.clip(fresh_dense @ ext_dense_try.T, 0.0, 1.0)

            return fresh_vs_fresh, fresh_vs_arch, fresh_vs_ext, True

    # Low-memory sparse TF-IDF fallback (safe on 1 GB VPS droplets)
    ext_texts = [t.match_text() for t in ext_list]
    all_texts = fresh_texts + archive_texts + ext_texts
    sparse_vecs, _, _ = compute_tfidf_sparse(all_texts)

    fresh_sp = sparse_vecs[:n_fresh]
    arch_sp = sparse_vecs[n_fresh : n_fresh + n_arch]
    ext_sp = sparse_vecs[n_fresh + n_arch :]

    fresh_vs_fresh = sparse_cosine_similarity_matrix(fresh_sp, fresh_sp)
    fresh_vs_arch = (
        sparse_cosine_similarity_matrix(fresh_sp, arch_sp) if n_arch > 0 else None
    )
    fresh_vs_ext = (
        sparse_cosine_similarity_matrix(fresh_sp, ext_sp) if n_ext > 0 else None
    )
    return fresh_vs_fresh, fresh_vs_arch, fresh_vs_ext, False


def _score_candidate(
    cand: _FreshCandidate,
    idx: int,
    all_fresh: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    fresh_vs_arch: np.ndarray | None,
    fresh_vs_ext: np.ndarray | None,
    external_trends: list[ExternalTrendCluster] | None,
    is_dense: bool,
) -> None:
    item = cand.item
    text = f"{item.title} {item.specific_tech} {item.bottleneck_addressed} {item.why_it_matters} {item.thesis}"
    low = text.lower()
    drivers: list[str] = []

    # --- 1. X Phoenix Expected Engagement Utility (0-42 pts) ---
    polarity_hits = list(dict.fromkeys(m.lower() for m in REPLY_POLARITY_RE.findall(text)))
    bottleneck_depth = 3.0 if len(item.bottleneck_addressed.strip()) >= 24 else 0.0
    reply_pts = min(16.0, (5.5 + 3.0 * (len(polarity_hits) - 1) if polarity_hits else 0.0) + bottleneck_depth)
    if polarity_hits:
        drivers.append(f"Reply/QT polarity: {', '.join(polarity_hits[:2])}")

    metrics = list(dict.fromkeys(m.strip() for m in QUANT_BENCHMARK_RE.findall(text)))
    visual_hits = list(dict.fromkeys(m.lower() for m in SHARE_VISUAL_RE.findall(text)))
    metric_pts = min(10.0, 6.0 + 2.0 * (len(metrics) - 1)) if metrics else 0.0
    visual_pts = min(4.0, 2.0 * len(visual_hits)) if visual_hits else 0.0
    share_density_pts = min(14.0, metric_pts + visual_pts)
    if metrics:
        drivers.append(f"Copy-link metric: {', '.join(metrics[:2])}")

    entities, cashtags = _extract_entities_and_cashtags(low)
    bridge_pts = 0.0
    if cashtags:
        bridge_pts = min(12.0, 8.0 + 2.0 * (len(cashtags) - 1))
        drivers.append(f"X liquidity: {' '.join(cashtags[:3])}")
    elif entities:
        bridge_pts = min(10.0, 6.5 + 1.5 * (len(entities) - 1))
        drivers.append(f"Flagship ecosystem: {', '.join(e.upper() for e in entities[:2])}")

    fluff_hits = PR_FLUFF_RE.findall(text)
    fluff_penalty = min(18.0, 12.0 * len(fluff_hits)) if fluff_hits else 0.0
    if not metrics and not polarity_hits:
        fluff_penalty = min(18.0, fluff_penalty + 6.0)

    x_algo_utility = max(0.0, reply_pts + share_density_pts + bridge_pts - fluff_penalty)

    # --- 2. Quantitative Pre-Viral Alpha (0-30 pts) ---
    asym_pts, asym_label = _score_source_asymmetry(item)
    if asym_label:
        drivers.append(asym_label)

    # Multi-source / cross-bot convergence within the 72h fresh pool
    conv_thresh = 0.68 if is_dense else 0.30
    distinct_sources = {item.source.lower() or item.bot_name}
    distinct_bots = {item.bot_name}
    for j, other in enumerate(all_fresh):
        if j == idx:
            continue
        if float(fresh_vs_fresh[idx, j]) >= conv_thresh:
            distinct_sources.add(other.item.source.lower() or other.item.bot_name)
            distinct_bots.add(other.item.bot_name)
    cand.convergence_count = len(distinct_sources)
    cand.convergence_bots = len(distinct_bots)

    if cand.convergence_bots >= 2 or cand.convergence_count >= 3:
        conv_pts = 8.0
        drivers.append(f"{cand.convergence_count}-source convergence (<72h)")
    elif cand.convergence_count == 2:
        conv_pts = 5.0
        drivers.append("2-source convergence (<72h)")
    else:
        conv_pts = 0.0

    # Corpus novelty vs. older (>72h) DB archive
    if fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        max_arch_sim = float(np.max(fresh_vs_arch[idx]))
        if is_dense:
            # Dense cosine baseline sits higher (~0.40-0.95); normalize surprise across [0.45, 0.90]
            novelty = max(0.0, min(1.0, (0.90 - max_arch_sim) / 0.45))
        else:
            novelty = max(0.0, min(1.0, 1.0 - max_arch_sim * 1.4))
    else:
        novelty = 0.75
    cand.corpus_novelty = round(novelty, 3)
    novelty_pts = round(7.0 * novelty, 2)
    if novelty >= 0.78 and fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        drivers.append(f"High novelty ({int(round(novelty * 100))}% vs archive)")

    # Macro X-wave adjacency vs. Output 1 external trends (Goldilocks band vs. saturation)
    wave_pts = 0.0
    if fresh_vs_ext is not None and external_trends and fresh_vs_ext.shape[1] > 0:
        best_ext_idx = int(np.argmax(fresh_vs_ext[idx]))
        best_ext_sim = float(fresh_vs_ext[idx, best_ext_idx])
        best_trend = external_trends[best_ext_idx]
        cand.adjacent_trend_sim = round(best_ext_sim, 3)

        if is_dense:
            if best_ext_sim >= 0.80:
                wave_pts = -4.0
            elif 0.34 <= best_ext_sim <= 0.58:
                trend_mult = max(0.4, min(1.0, best_trend.trend_score / 85.0))
                wave_pts = round(6.0 * trend_mult, 2)
                cand.adjacent_trend_label = best_trend.label[:90]
                drivers.append("Adjacent to active external wave")
        else:
            if best_ext_sim >= 0.55:
                wave_pts = -4.0
            elif 0.07 <= best_ext_sim <= 0.25:
                trend_mult = max(0.4, min(1.0, best_trend.trend_score / 85.0))
                wave_pts = round(6.0 * trend_mult, 2)
                cand.adjacent_trend_label = best_trend.label[:90]
                drivers.append("Adjacent to active external wave")

    previral_alpha = max(0.0, min(30.0, asym_pts + conv_pts + novelty_pts + wave_pts))

    # --- 3. Steep X-Native Freshness Decay (0-18 pts, H = 24h) ---
    decay = math.exp(-math.log(2.0) * (cand.age_hours / FRESHNESS_HALF_LIFE_HOURS))
    freshness_pts = round(18.0 * decay, 2)
    if cand.age_hours <= 12.0:
        drivers.append(f"Ultra-fresh ({max(1, int(round(cand.age_hours)))}h old)")
    elif cand.age_hours <= 24.0:
        drivers.append(f"Fresh ({int(round(cand.age_hours))}h old)")

    # --- 4. Calibrated Upstream DB Conviction (0-10 pts) ---
    db_conv_pts = round(max(0.0, min(10.0, (item.relevance_score - 6.5) * (10.0 / 3.5))), 2)

    raw_total = max(0.0, min(100.0, x_algo_utility + previral_alpha + freshness_pts + db_conv_pts))

    # Apply gentle fatigue penalty when an item has been surfaced repeatedly in prior daemon cycles
    if cand.surface_count > 0:
        fatigue = 0.72 ** min(cand.surface_count, 4)
        raw_total = round(raw_total * fatigue, 1)
    else:
        raw_total = round(raw_total, 1)

    archetype, rec_fmt = _classify_x_archetype(metrics, polarity_hits, cashtags, item)

    cand.quant_score = raw_total
    cand.drivers = drivers[:5]
    cand.cashtags = cashtags[:5]
    cand.entities = entities[:5]
    cand.metrics = metrics[:5]
    cand.polarity_hits = polarity_hits[:5]
    cand.archetype = archetype
    cand.recommended_format = rec_fmt
    cand.breakdown = {
        "reply_polarity": round(reply_pts, 1),
        "copy_link_share_density": round(share_density_pts, 1),
        "x_liquidity_bridge": round(bridge_pts, 1),
        "pr_fluff_penalty": round(-fluff_penalty, 1),
        "source_asymmetry": round(asym_pts, 1),
        "convergence": round(conv_pts, 1),
        "corpus_novelty": round(novelty_pts, 1),
        "wave_adjacency": round(wave_pts, 1),
        "freshness_decay": round(freshness_pts, 1),
        "db_conviction": round(db_conv_pts, 1),
    }


def _deduplicate_fresh_clusters(
    candidates: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    orig_indices: dict[str, int],
    is_dense: bool,
) -> list[_FreshCandidate]:
    """Keep only the highest-scoring representative from each near-duplicate fresh topic cluster."""
    dup_thresh = 0.78 if is_dense else 0.45
    kept: list[_FreshCandidate] = []
    kept_indices: list[int] = []

    ordered = sorted(
        candidates,
        key=lambda c: (c.quant_score, c.item.relevance_score, -c.age_hours),
        reverse=True,
    )
    for cand in ordered:
        ci = orig_indices[cand.item.composite_id]
        if any(float(fresh_vs_fresh[ci, ki]) >= dup_thresh for ki in kept_indices):
            continue
        kept.append(cand)
        kept_indices.append(ci)
    return kept


def _build_diverse_shortlist(candidates: list[_FreshCandidate], limit: int = 15) -> list[_FreshCandidate]:
    """Build a diverse shortlist so no single noisy bot DB starves the other bots."""
    if len(candidates) <= limit:
        return list(candidates)

    by_bot: dict[str, list[_FreshCandidate]] = {}
    for c in candidates:
        by_bot.setdefault(c.item.bot_name, []).append(c)

    selected: list[_FreshCandidate] = []
    seen_ids: set[str] = set()

    # Reserve top 2 per bot first for cross-vertical coverage
    for bot_name in sorted(by_bot.keys()):
        for c in by_bot[bot_name][:2]:
            if c.item.composite_id not in seen_ids and len(selected) < limit:
                selected.append(c)
                seen_ids.add(c.item.composite_id)

    for c in candidates:
        if c.item.composite_id not in seen_ids and len(selected) < limit:
            selected.append(c)
            seen_ids.add(c.item.composite_id)

    selected.sort(key=lambda c: (c.quant_score, c.item.relevance_score, -c.age_hours), reverse=True)
    return selected


def _build_deterministic_x_copy(cand: _FreshCandidate) -> dict[str, str]:
    """Generate crisp, zero-URL, non-generic deterministic X copy for --no-llm fallback."""
    it = cand.item
    bottleneck = it.bottleneck_addressed or it.domain or "this system bottleneck"
    tech = it.specific_tech or it.title[:65]
    metric_tag = f" ({cand.metrics[0]})" if cand.metrics else ""
    cash_prefix = f"{' '.join(cand.cashtags[:2])} — " if cand.cashtags else ""

    if cand.archetype == "benchmark_shock" and cand.metrics:
        x_hook = f"{cash_prefix}{tech} just posted {cand.metrics[0]} on {bottleneck}. {it.why_it_matters}"[:240]
    elif cand.archetype == "supply_chain_alpha":
        x_hook = f"{cash_prefix}Supply-chain check: {bottleneck}{metric_tag}. {tech} — {it.why_it_matters}"[:240]
    elif cand.archetype == "david_vs_goliath":
        x_hook = f"{cash_prefix}{tech} is directly challenging the incumbent stack on {bottleneck}{metric_tag}."[:240]
    else:
        x_hook = f"{cash_prefix}{tech}{metric_tag} targets {bottleneck}. {it.why_it_matters}"[:240]

    sniper_reply = f"Primary data point on {bottleneck}: {it.title[:120]}{metric_tag}"[:220]
    reply_prompt = f"Does {tech[:55]} actually clear {bottleneck[:55]}, or just move the wall downstream?"
    visual_idea = (
        f"Native 3-row spec/delta table highlighting {', '.join(cand.metrics[:2])} from {it.source}."
        if cand.metrics
        else f"Crop the primary architecture/benchmark figure from {it.source} (put link in reply #1)."
    )
    playbook = (
        "Post native chart/table with zero URL in root tweet; put source link in reply #1, space "
        "posts apart for Phoenix Author Diversity, and reply to early pushbacks within 1-2h."
    )
    return {
        "x_hook": x_hook,
        "sniper_reply_angle": sniper_reply,
        "reply_prompt": reply_prompt,
        "visual_idea": visual_idea,
        "first_30m_playbook": playbook,
    }


def select_previral_standalone_picks(
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    llm_client: DualLLMClient | None = None,
    lookback_hours: int = 72,
    min_relevance: float = 7.5,
    max_picks: int = 3,
    external_trends: list[ExternalTrendCluster] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    state_store: StateStore | None = None,
    cooldown_hours: int = 24,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Track 2B: Surface strictly fresh (<=72h) DB items with highest X/Twitter pre-viral breakout potential."""
    if not db_items or max_picks <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded = exclude_urls or set()
    cooldown_cutoff = now - timedelta(hours=max(0, int(cooldown_hours)))

    history = (
        state_store.get_previral_history(lookback_hours=max(168, int(lookback_hours) * 2))
        if state_store is not None
        else {}
    )

    fresh_candidates: list[_FreshCandidate] = []
    archive_items: list[BotDBItem] = []
    seen_fresh_urls: set[str] = set()
    rejected_stale = 0
    rejected_unparseable = 0

    for item in db_items:
        if not item.url:
            continue

        is_fresh, eff_dt, age_h, reason = resolve_item_freshness_utc(
            published_at=item.published_at,
            created_at=item.created_at,
            url=item.url,
            source_type=item.source_type,
            now_utc=now,
            lookback_hours=lookback_hours,
        )

        if not is_fresh or eff_dt is None or age_h is None:
            if reason in {"unparseable_published_at", "missing_timestamp"}:
                rejected_unparseable += 1
            else:
                rejected_stale += 1
                # Valid older DB items serve as the historical baseline for corpus novelty scoring
                if eff_dt is not None and len(archive_items) < 600:
                    archive_items.append(item)
            continue

        if item.url in excluded or item.url in seen_fresh_urls:
            continue
        if item.relevance_score < min_relevance:
            continue

        seen_fresh_urls.add(item.url)
        hist = history.get(item.url)
        surface_count = int(hist["surface_count"]) if hist else 0
        in_cooldown = False
        if hist and cooldown_hours > 0:
            last_dt = parse_timestamp_utc(hist.get("last_surfaced_at_utc"))
            if last_dt is not None and last_dt >= cooldown_cutoff:
                in_cooldown = True

        fresh_candidates.append(
            _FreshCandidate(
                item=item,
                effective_dt=eff_dt,
                age_hours=age_h,
                surface_count=surface_count,
                in_cooldown=in_cooldown,
            )
        )

    if rejected_unparseable or rejected_stale:
        log.info(
            "Track 2B strict %dh gate: %d fresh candidate(s), %d rejected stale, %d rejected unparseable/missing date.",
            lookback_hours,
            len(fresh_candidates),
            rejected_stale,
            rejected_unparseable,
        )

    if not fresh_candidates:
        return []

    # Compute similarity matrices (fresh vs fresh convergence, fresh vs archive novelty, fresh vs external wave)
    fresh_texts = [c.item.match_text() for c in fresh_candidates]
    archive_texts = [it.match_text() for it in archive_items]
    fresh_vs_fresh, fresh_vs_arch, fresh_vs_ext, is_dense = _compute_similarity_blocks(
        fresh_texts=fresh_texts,
        archive_texts=archive_texts,
        external_trends=external_trends,
        embedding_engine=embedding_engine,
    )

    orig_indices = {c.item.composite_id: i for i, c in enumerate(fresh_candidates)}
    for idx, cand in enumerate(fresh_candidates):
        _score_candidate(
            cand=cand,
            idx=idx,
            all_fresh=fresh_candidates,
            fresh_vs_fresh=fresh_vs_fresh,
            fresh_vs_arch=fresh_vs_arch,
            fresh_vs_ext=fresh_vs_ext,
            external_trends=external_trends,
            is_dense=is_dense,
        )

    # Deduplicate near-identical fresh items across feeds/bots so picks stay distinct
    deduped = _deduplicate_fresh_clusters(
        candidates=fresh_candidates,
        fresh_vs_fresh=fresh_vs_fresh,
        orig_indices=orig_indices,
        is_dense=is_dense,
    )

    # Prioritize fresh unseen items over recently surfaced items in cooldown
    unseen_pool = [c for c in deduped if not c.in_cooldown]
    cooldown_pool = [c for c in deduped if c.in_cooldown]
    if len(unseen_pool) >= max_picks:
        active_pool = unseen_pool
    else:
        active_pool = unseen_pool + cooldown_pool

    shortlist = _build_diverse_shortlist(active_pool, limit=15)
    by_cid = {c.item.composite_id: c for c in shortlist}
    shortlist_items = [c.item for c in shortlist]
    candidate_context: dict[str, dict[str, Any]] = {
        c.item.composite_id: {
            "age_hours": c.age_hours,
            "quant_previral_score": c.quant_score,
            "convergence_count": c.convergence_count,
            "corpus_novelty_pct": int(round(c.corpus_novelty * 100)),
            "target_cashtags": c.cashtags,
            "adjacent_external_trend": c.adjacent_trend_label,
            "x_archetype": c.archetype,
            "x_signal_breakdown": c.breakdown,
        }
        for c in shortlist
    }

    picks: list[PreViralPick] = []
    use_llm = llm_client is not None and llm_client.has_available_provider()
    if use_llm:
        llm_picks = llm_client.score_previral_db_items(
            shortlist_items,
            max_picks=max_picks,
            candidate_context=candidate_context,
        )
        for lp in llm_picks:
            cand = by_cid.get(lp["composite_id"])
            if cand is None:
                continue
            it = cand.item
            llm_score = float(lp["x_virality_score"])
            blended = round(0.60 * llm_score + 0.40 * cand.quant_score, 1)
            merged_drivers = list(
                dict.fromkeys(
                    [str(d).strip() for d in (lp.get("virality_drivers") or []) if str(d).strip()]
                    + cand.drivers
                )
            )[:6]
            cashtags = list(
                dict.fromkeys(
                    [str(t).strip() for t in (lp.get("target_cashtags") or []) if str(t).strip()]
                    + cand.cashtags
                )
            )[:5]
            det_copy = _build_deterministic_x_copy(cand)
            picks.append(
                PreViralPick(
                    bot_name=it.bot_name,
                    db_item_id=it.item_id,
                    composite_id=it.composite_id,
                    title=it.title,
                    url=it.url,
                    source=it.source,
                    domain=it.domain,
                    published_at=it.published_at or cand.effective_dt.isoformat(),
                    db_relevance_score=it.relevance_score,
                    specific_tech=it.specific_tech,
                    bottleneck_addressed=it.bottleneck_addressed,
                    x_virality_score=round(llm_score, 1),
                    virality_drivers=merged_drivers,
                    scoring_mode="llm",
                    x_hook=str(lp.get("x_hook") or "").strip() or det_copy["x_hook"],
                    sniper_reply_angle=str(lp.get("sniper_reply_angle") or "").strip() or det_copy["sniper_reply_angle"],
                    reply_prompt=str(lp.get("reply_prompt") or "").strip() or det_copy["reply_prompt"],
                    visual_idea=str(lp.get("visual_idea") or "").strip() or det_copy["visual_idea"],
                    published_age_hours=cand.age_hours,
                    quant_previral_score=cand.quant_score,
                    blended_previral_score=blended,
                    x_archetype=str(lp.get("x_archetype") or "").strip() or cand.archetype,
                    target_cashtags=cashtags,
                    recommended_format=str(lp.get("recommended_format") or "").strip() or cand.recommended_format,
                    first_30m_playbook=str(lp.get("first_30m_playbook") or "").strip() or det_copy["first_30m_playbook"],
                    convergence_count=cand.convergence_count,
                    corpus_novelty=cand.corpus_novelty,
                    adjacent_external_trend=cand.adjacent_trend_label,
                    x_signal_breakdown=cand.breakdown,
                )
            )
        picks.sort(key=lambda p: (p.blended_previral_score, p.x_virality_score), reverse=True)
        picks = picks[:max_picks]

    if not picks:
        for cand in shortlist[:max_picks]:
            if cand.quant_score < 42.0:
                continue
            it = cand.item
            det_copy = _build_deterministic_x_copy(cand)
            picks.append(
                PreViralPick(
                    bot_name=it.bot_name,
                    db_item_id=it.item_id,
                    composite_id=it.composite_id,
                    title=it.title,
                    url=it.url,
                    source=it.source,
                    domain=it.domain,
                    published_at=it.published_at or cand.effective_dt.isoformat(),
                    db_relevance_score=it.relevance_score,
                    specific_tech=it.specific_tech,
                    bottleneck_addressed=it.bottleneck_addressed,
                    x_virality_score=cand.quant_score,
                    virality_drivers=cand.drivers,
                    scoring_mode="deterministic",
                    x_hook=det_copy["x_hook"],
                    sniper_reply_angle=det_copy["sniper_reply_angle"],
                    reply_prompt=det_copy["reply_prompt"],
                    visual_idea=det_copy["visual_idea"],
                    published_age_hours=cand.age_hours,
                    quant_previral_score=cand.quant_score,
                    blended_previral_score=cand.quant_score,
                    x_archetype=cand.archetype,
                    target_cashtags=cand.cashtags,
                    recommended_format=cand.recommended_format,
                    first_30m_playbook=det_copy["first_30m_playbook"],
                    convergence_count=cand.convergence_count,
                    corpus_novelty=cand.corpus_novelty,
                    adjacent_external_trend=cand.adjacent_trend_label,
                    x_signal_breakdown=cand.breakdown,
                )
            )

    result_dicts = [p.to_dict() for p in picks]
    if state_store is not None and result_dicts:
        state_store.record_previral_picks(result_dicts, surfaced_at_utc=now.isoformat())

    return result_dicts
