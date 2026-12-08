"""Track 2B: Tech Breakthrough × X/Twitter Pre-Viral Engine (Dec 2026 Phoenix-Calibrated).

Surfaces genuinely important technological developments from strictly fresh (<=72h fail-closed)
upstream bot DB items that are also primed to travel on X/Twitter (for downstream tweet creation):

1. Strict Fail-Closed 72h Freshness Gate (`src/time_utils.py`):
   - Parses RFC 2822 RSS dates, ISO-8601, scraped web strings, and Unix epochs.
   - Rejects stale published_at even when created_at is today, fails closed on
     unparseable timestamps, and catches stale URL dates stamped with utc_now().

2. Tech Discovery × X Phoenix Quantitative Score (0-100 pts, calibrated to Dec 2026
   `xai-org/x-algorithm` `home-mixer/params/param.rs` weights):
   - Technical Mechanism & Reply/Quote Polarity (0-18): real physical, silicon,
     algorithmic, quantum, energy, or biomedical bottlenecks and concrete trade-offs
     driving Phoenix replies (+5 / +20 mutual) and quote-tweets (+5), without social clickbait.
   - Empirical Proof & Copy-Link / DM-Share Density (0-16): hard quantitative deltas
     (nm, pJ/bit, TB/s, tok/s, GW/MW, %, x, qubits, Phase 1/2/3) + experimental/visual
     rigor driving Phoenix's top-weighted `share_via_copy_link` (+20), `share_via_dm` (+5),
     and click/read-through dwell (+0.385 / +0.05).
   - Upstream Domain-Bot Technical Conviction (0-16): anchors ranking in full-article
     technical grading from the 3 specialized upstream bots.
   - Independent Multi-Source / Cross-Bot Convergence (0-10): detects when >=2
     independent sources or upstream bots converge on the same fresh development (<72h).
   - Corpus Novelty vs. 14-Day Archive (0-9): elevates genuine breakthroughs over
     repetitive coverage echoing last week's archive.
   - Primary Research & Specialist Source Asymmetry (0-9): rewards primary papers/releases
     and specialist trade press ahead of mainstream X saturation.
   - Substance-Gated X Liquidity Bridge (0-10): rewards ties to high-liquidity X tickers
     and flagship ecosystems ($NVDA, $TSM, $ASML, OpenAI, etc.) ONLY when backed by real
     engineering metrics, technical mechanisms, or empirical artifacts with zero PR fluff
     (capped at 2.0 for corporate PR or pure financial dollar announcements), using
     context-aware entity extraction so robotics "arm", electrical "18A", "meta-learning",
     and satellite "constellation" do not produce false cashtag hits.
   - X-Aligned Freshness Decay (0-12, H = 24h) matching X's 48h For-You cutoff +
     Macro Wave Adjacency (+4 / -4) + Strict PR-Fluff Guard (up to -22, protecting
     against Phoenix `not_interested` = -55.72 and `mute` = -58.8) + SQLite Cooldown Rotation.

3. Pure-Merit Topic-Deduplicated Shortlist & Lean Discovery × X LLM Blending:
   - Deduplicates near-identical fresh items across bots (including artifact URL variants),
     selects top 15 strictly on merit (no artificial per-bot quotas), passes full technical
     context + telemetry into `DualLLMClient.score_previral_db_items()`, and ranks final
     picks by `blended_previral_score = 0.60 * llm_score + 0.40 * quant_score`.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.external_collectors import canonicalize_url
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalTrendCluster, PreViralPick
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import parse_timestamp_utc, resolve_item_freshness_utc
from src.trend_detector import _artifact_key

log = logging.getLogger(__name__)

# High-liquidity X entities mapped to ticker labels for out-of-network X reach.
# Ambiguous bare words (`arm`, `18a`, `a16`, `constellation`) use explicit silicon/company forms
# or contextual regexes so robotics arms, electrical currents, and satellite constellations never false-trigger.
ENTITY_TO_CASHTAG: dict[str, str] = {
    "nvidia": "$NVDA",
    "blackwell": "$NVDA",
    "rubin": "$NVDA",
    "cuda": "$NVDA",
    "nvlink": "$NVDA",
    "tsmc": "$TSM",
    "tsmc a16": "$TSM",
    "cowos": "$TSM",
    "cowos-l": "$TSM",
    "cowos-s": "$TSM",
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
    "intel 18a": "$INTC",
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
    "arm holdings": "$ARM",
    "arm cortex": "$ARM",
    "arm neoverse": "$ARM",
    "arm64": "$ARM",
    "aarch64": "$ARM",
    "armv9": "$ARM",
    "armv8": "$ARM",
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
    "constellation energy": "$CEG",
    "bloom energy": "$BE",
    "nebius": "$NBIS",
}

# Contextual Arm Holdings silicon/ISA matcher (avoids humanoid/robotic/clinical "arm")
_ARM_SILICON_RE = re.compile(
    r"(?:(?<![a-z0-9-])arm(?:'s|-based)?\s+(?:cpu|cpus|core|cores|soc|socs|chip|chips|isa|"
    r"architecture|processor|processors|server|servers|silicon|foundry|license|licensing|ipo)\b"
    r"|\b(?:cpu|soc|isa|neoverse|cortex|graviton|grace)\s+arm(?![a-z0-9-]))",
    re.IGNORECASE,
)

# Blocks scientific/ML compound uses of "meta" (`meta-learning`, `meta analysis`, `meta-material`, etc.)
_META_COMPANY_RE = re.compile(
    r"(?<![a-z0-9-])meta(?:'s)?(?![a-z0-9-])(?!\s+(?:learning|analysis|analyses|heuristic|heuristics|"
    r"model|models|surface|surfaces|material|materials|atom|atoms|data|stable|stability|"
    r"bolic|bolism|static|stasis|cognitive|programming|language|study|studies|review|reviews)\b)",
    re.IGNORECASE,
)

# Major private labs, foundries, and open-source frontier ecosystems with high X reach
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

# High-value quantitative metrics & physical/engineering units (excludes bare calendar years & "10k attendees")
QUANT_BENCHMARK_RE = re.compile(
    r"(?:"
    r"\$\d+(?:\.\d+)?\s*(?:[bmk]\b|billion\b|million\b|trillion\b|/[a-z]+)"
    r"|\b\d+(?:\.\d+)?\s*(?:%"
    r"|x\b|nm\b|um\b|mm\b|gb\b|tb\b|pb\b|gb/s\b|tb/s\b|gbps\b|tbps\b"
    r"|mw\b|gw\b|kw\b|w\b|kv\b|pj/bit\b|ms\b|us\b|ns\b|kelvin\b|mk\b|ghz\b|mhz\b"
    r"|tflops\b|pflops\b|tops\b|tok/s\b|tokens/s\b|fps\b"
    r"|qubits?\b|reticles?\b|layers?\b|billion\b|million\b)"
    r"|\b\d+(?:\.\d+)?(?-i:\s+K\b)"
    r"|\bphase\s*[123]\b"
    r")",
    re.IGNORECASE,
)

# Technical bottlenecks, capability leaps & substantive trade-offs driving X replies/quotes (no PR fluff verbs)
TECH_MECHANISM_RE = re.compile(
    r"\b(?:"
    r"bottleneck|warpage|yield|cliff|shortage|ceiling|limit|limits|defect|stochastic"
    r"|vs\.?|versus|replaces?|obsoletes?|beats?|outperforms?|surpass(?:es)?"
    r"|cheaper|faster|cuts?|halves?|doubles?|triples?|slashe?s"
    r"|latency|thermal|power wall|memory wall|bandwidth|interconnect|disaggregated|margin|capex|squeeze"
    r"|fault-?tolerant|error correction|logical qubit|surface code|coherence"
    r"|co-?packaged optics|silicon photonics|glass core|hybrid bonding|backside power"
    r"|solid-?state|superconduct(?:ing|or)|fusion|plasma|cryogenic|tape-?out"
    r"|gene editing|prime editing|clinical efficacy|protein folding|molecular"
    r"|ban|tariff|export control|supply constraint|delay|failure|trade-?off"
    r")\b",
    re.IGNORECASE,
)

# Empirical proof, measurement, and visualizable artifact markers (copy-link, DM-share & dwell drivers)
EMPIRICAL_RIGOR_RE = re.compile(
    r"\b(?:"
    r"benchmark|benchmarks|architecture|ablation|comparison|table|curve|pareto|roofline"
    r"|scaling|die|interposer|substrate|wafer|fab|lithography|packaging|silicon|breakdown|unit economics"
    r"|throughput|kernel|quantization|fp4|fp8|int4|kv-?cache|open-?source|open-?weight"
    r"|weights|codebase|compiler|simulation|finite-?element|experimental|prototype"
    r"|clinical trial|in vivo|in vitro|efficacy|stability|proof|theorem|verified|verification"
    r")\b",
    re.IGNORECASE,
)

# Corporate PR fluff patterns that trigger X's `not_interested` (-55.72) / `mute` (-58.8) suppression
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

# Already-public social/aggregator feeds (lower pre-viral edge, softly calibrated rather than banned)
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
    mechanism_hits: list[str] = field(default_factory=list)
    convergence_count: int = 1
    convergence_bots: int = 1
    corpus_novelty: float = 0.75
    adjacent_trend_label: str = ""
    adjacent_trend_sim: float = 0.0
    breakdown: dict[str, float] = field(default_factory=dict)
    surface_count: int = 0
    in_cooldown: bool = False


def _url_dedup_key(url: str) -> str:
    """Canonical artifact key for cross-track exclusion, cross-bot dedup, and cooldown lookups."""
    raw = (url or "").strip()
    if not raw:
        return ""
    return _artifact_key(raw) or canonicalize_url(raw) or raw


def _extract_entities_and_cashtags(low_text: str) -> tuple[list[str], list[str]]:
    entities: list[str] = []
    cashtags: list[str] = []
    seen_ent: set[str] = set()
    seen_tag: set[str] = set()

    for ent, tag in ENTITY_TO_CASHTAG.items():
        if ent == "meta":
            matched = bool(_META_COMPANY_RE.search(low_text))
        else:
            matched = bool(re.search(rf"(?<![a-z0-9-]){re.escape(ent)}(?![a-z0-9-])", low_text))
        if matched:
            if ent not in seen_ent:
                seen_ent.add(ent)
                entities.append(ent)
            if tag not in seen_tag:
                seen_tag.add(tag)
                cashtags.append(tag)

    if "$ARM" not in seen_tag and _ARM_SILICON_RE.search(low_text):
        seen_ent.add("arm")
        entities.append("arm")
        seen_tag.add("$ARM")
        cashtags.append("$ARM")

    for ent in FLAGSHIP_PRIVATE_ENTITIES:
        if (
            re.search(rf"(?<![a-z0-9-]){re.escape(ent)}(?![a-z0-9-])", low_text)
            and ent not in seen_ent
        ):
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

    # --- 1. Technical Mechanism & Reply/Quote Polarity (0-18 pts) ---
    mech_hits = list(dict.fromkeys(m.lower() for m in TECH_MECHANISM_RE.findall(text)))
    bottleneck_depth = 3.0 if len(item.bottleneck_addressed.strip()) >= 24 else 0.0
    tech_depth = 1.5 if len(item.specific_tech.strip()) >= 12 else 0.0
    mech_pts = min(
        18.0,
        (6.0 + 2.5 * (len(mech_hits) - 1) if mech_hits else 0.0) + bottleneck_depth + tech_depth,
    )
    if mech_hits:
        drivers.append(f"Mechanism/debate: {', '.join(mech_hits[:2])}")

    # --- 2. Empirical Proof & Copy-Link / DM-Share Density (0-16 pts) ---
    metrics = list(dict.fromkeys(m.strip() for m in QUANT_BENCHMARK_RE.findall(text)))
    rigor_hits = list(dict.fromkeys(m.lower() for m in EMPIRICAL_RIGOR_RE.findall(text)))
    metric_pts = min(10.0, 6.5 + 2.0 * (len(metrics) - 1)) if metrics else 0.0
    rigor_pts = min(6.0, 2.0 * len(rigor_hits)) if rigor_hits else 0.0
    evidence_pts = min(16.0, metric_pts + rigor_pts)
    if metrics:
        drivers.append(f"Copy-link metric: {', '.join(metrics[:2])}")

    # --- 3. Upstream Domain-Bot Technical Conviction (0-16 pts) ---
    db_conv_pts = round(max(0.0, min(16.0, (item.relevance_score - 6.5) * (16.0 / 3.5))), 2)

    # --- 4. Independent Multi-Source / Cross-Bot Convergence (0-10 pts) ---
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
        conv_pts = 10.0
        drivers.append(f"{cand.convergence_count}-source convergence (<72h)")
    elif cand.convergence_count == 2:
        conv_pts = 6.0
        drivers.append("2-source convergence (<72h)")
    else:
        conv_pts = 0.0

    # --- 5. Corpus Novelty vs. 14-Day Archive (0-9 pts) ---
    if fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        max_arch_sim = float(np.max(fresh_vs_arch[idx]))
        if is_dense:
            novelty = max(0.0, min(1.0, (0.90 - max_arch_sim) / 0.45))
        else:
            novelty = max(0.0, min(1.0, 1.0 - max_arch_sim * 1.4))
    else:
        novelty = 0.75
    cand.corpus_novelty = round(novelty, 3)
    novelty_pts = round(9.0 * novelty, 2)
    if novelty >= 0.78 and fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        drivers.append(f"High novelty ({int(round(novelty * 100))}% vs archive)")

    # --- 6. Primary Research & Specialist Source Asymmetry (0-9 pts) ---
    asym_pts, asym_label = _score_source_asymmetry(item)
    if asym_label:
        drivers.append(asym_label)

    # --- 7. Substance-Gated X Liquidity / Ecosystem Bridge (0-10 pts) ---
    # Rewards X-relevant entities/cashtags ONLY when free of corporate PR fluff AND backed
    # by non-dollar engineering metrics, technical mechanisms, >=2 empirical rigor artifacts,
    # or dollar unit-economics paired with empirical rigor (blocking "$50M partnership" PR
    # and pure corporate-finance headlines while allowing non-numeric technical releases).
    fluff_hits = PR_FLUFF_RE.findall(text)
    entities, cashtags = _extract_entities_and_cashtags(low)
    has_engineering_metric = any(not m.lstrip().startswith("$") for m in metrics)
    has_tech_substance = (not fluff_hits) and bool(
        has_engineering_metric
        or mech_hits
        or len(rigor_hits) >= 2
        or (bool(metrics) and bool(rigor_hits))
    )
    bridge_pts = 0.0
    if cashtags:
        raw_bridge = min(10.0, 7.0 + 1.5 * (len(cashtags) - 1))
        bridge_pts = raw_bridge if has_tech_substance else 2.0
        if has_tech_substance:
            drivers.append(f"X liquidity: {' '.join(cashtags[:3])}")
    elif entities:
        raw_bridge = min(8.0, 5.5 + 1.25 * (len(entities) - 1))
        bridge_pts = raw_bridge if has_tech_substance else 1.5
        if has_tech_substance:
            drivers.append(f"Flagship ecosystem: {', '.join(e.upper() for e in entities[:2])}")

    # --- 8. X-Aligned Freshness Decay (0-12 pts, H = 24h for X's 48h For-You cutoff) ---
    decay = math.exp(-math.log(2.0) * (cand.age_hours / FRESHNESS_HALF_LIFE_HOURS))
    freshness_pts = round(12.0 * decay, 2)
    if cand.age_hours <= 12.0:
        drivers.append(f"Ultra-fresh ({max(1, int(round(cand.age_hours)))}h old)")
    elif cand.age_hours <= 24.0:
        drivers.append(f"Fresh ({int(round(cand.age_hours))}h old)")

    # --- 9. Macro Wave Adjacency (+4 / -4) & Strict PR-Fluff Guard (up to -22) ---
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
                wave_pts = round(4.0 * trend_mult, 2)
                cand.adjacent_trend_label = best_trend.label[:90]
                drivers.append("Adjacent to active external wave")
        else:
            if best_ext_sim >= 0.55:
                wave_pts = -4.0
            elif 0.07 <= best_ext_sim <= 0.25:
                trend_mult = max(0.4, min(1.0, best_trend.trend_score / 85.0))
                wave_pts = round(4.0 * trend_mult, 2)
                cand.adjacent_trend_label = best_trend.label[:90]
                drivers.append("Adjacent to active external wave")

    fluff_penalty = min(22.0, 14.0 * len(fluff_hits)) if fluff_hits else 0.0
    if not has_tech_substance:
        fluff_penalty = min(22.0, fluff_penalty + 8.0)

    raw_total = max(
        0.0,
        min(
            100.0,
            mech_pts
            + evidence_pts
            + db_conv_pts
            + conv_pts
            + novelty_pts
            + asym_pts
            + bridge_pts
            + freshness_pts
            + wave_pts
            - fluff_penalty,
        ),
    )

    # Apply gentle fatigue penalty when an item has been surfaced repeatedly in prior daemon cycles
    if cand.surface_count > 0:
        fatigue = 0.72 ** min(cand.surface_count, 4)
        raw_total = round(raw_total * fatigue, 1)
    else:
        raw_total = round(raw_total, 1)

    cand.quant_score = raw_total
    cand.drivers = drivers[:5]
    cand.cashtags = cashtags[:5]
    cand.entities = entities[:5]
    cand.metrics = metrics[:5]
    cand.mechanism_hits = mech_hits[:5]
    cand.breakdown = {
        "technical_mechanism_polarity": round(mech_pts, 1),
        "copy_link_empirical_density": round(evidence_pts, 1),
        "db_conviction": round(db_conv_pts, 1),
        "convergence": round(conv_pts, 1),
        "corpus_novelty": round(novelty_pts, 1),
        "source_asymmetry": round(asym_pts, 1),
        "x_liquidity_bridge": round(bridge_pts, 1),
        "freshness_decay": round(freshness_pts, 1),
        "wave_adjacency": round(wave_pts, 1),
        "pr_fluff_penalty": round(-fluff_penalty, 1),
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


def _build_merit_shortlist(candidates: list[_FreshCandidate], limit: int = 15) -> list[_FreshCandidate]:
    """Select the top distinct fresh technological developments strictly on merit (no artificial quotas)."""
    ordered = sorted(
        candidates,
        key=lambda c: (c.quant_score, c.item.relevance_score, -c.age_hours),
        reverse=True,
    )
    return ordered[:limit]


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
    """Track 2B: Surface strictly fresh (<=72h) DB items combining high technical impact with X pre-viral potential."""
    if not db_items or max_picks <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded = exclude_urls or set()
    excluded_keys = {_url_dedup_key(u) for u in excluded if u}
    cooldown_cutoff = now - timedelta(hours=max(0, int(cooldown_hours)))

    history = (
        state_store.get_previral_history(lookback_hours=max(168, int(lookback_hours) * 2))
        if state_store is not None
        else {}
    )
    history_by_key: dict[str, dict[str, Any]] = {}
    for h_url, h_rec in history.items():
        hk = _url_dedup_key(h_url)
        if hk and hk not in history_by_key:
            history_by_key[hk] = h_rec

    fresh_by_key: dict[str, _FreshCandidate] = {}
    archive_items: list[BotDBItem] = []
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

        dedup_key = _url_dedup_key(item.url)
        if not dedup_key or item.url in excluded or dedup_key in excluded_keys:
            continue
        if item.relevance_score < min_relevance:
            continue

        hist = history.get(item.url) or history_by_key.get(dedup_key)
        surface_count = int(hist["surface_count"]) if hist else 0
        in_cooldown = False
        if hist and cooldown_hours > 0:
            last_dt = parse_timestamp_utc(hist.get("last_surfaced_at_utc"))
            if last_dt is not None and last_dt >= cooldown_cutoff:
                in_cooldown = True

        cand = _FreshCandidate(
            item=item,
            effective_dt=eff_dt,
            age_hours=age_h,
            surface_count=surface_count,
            in_cooldown=in_cooldown,
        )
        prev = fresh_by_key.get(dedup_key)
        if prev is None or (item.relevance_score, -age_h) > (prev.item.relevance_score, -prev.age_hours):
            fresh_by_key[dedup_key] = cand

    fresh_candidates = list(fresh_by_key.values())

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

    shortlist = _build_merit_shortlist(active_pool, limit=15)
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
                    why_it_matters=it.why_it_matters,
                    virality_drivers=merged_drivers,
                    scoring_mode="llm",
                    published_age_hours=cand.age_hours,
                    quant_previral_score=cand.quant_score,
                    blended_previral_score=blended,
                    target_cashtags=cashtags,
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
                    why_it_matters=it.why_it_matters,
                    virality_drivers=cand.drivers,
                    scoring_mode="deterministic",
                    published_age_hours=cand.age_hours,
                    quant_previral_score=cand.quant_score,
                    blended_previral_score=cand.quant_score,
                    target_cashtags=cand.cashtags,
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
