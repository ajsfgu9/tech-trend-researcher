"""Track 2B: Silence-by-Default Dense-Semantic Outlier Breakthrough × X/Twitter Pre-Viral Engine.

Surfaces ONLY genuine outlier technological developments from strictly fresh (<=72h fail-closed)
upstream bot DB items that are primed to travel organically on X/Twitter—returning 0 picks on
quiet cycles instead of padding up to `max_picks` with mediocre leftovers:

1. Strict Fail-Closed 72h Freshness Gate & Noise-URL Hygiene (`src/time_utils.py`):
   - Parses RFC 2822 RSS dates, ISO-8601, scraped web strings, and Unix epochs.
   - Rejects stale published_at even when created_at is today, rejects future-dated timestamps,
     fails closed on unparseable timestamps, and catches stale URL dates (Nature DOIs, DIGITIMES IDs,
     Techmeme dates, arXiv IDs, `/YYYY/MM/DD/` paths).
   - Filters automated GitHub CI/nightly/commit-counter tags (`ciflow/*`, `viable/strict/*`,
     `trunk/*`, `b130xx`, `-rc2`) and already-live `x.com`/`twitter.com` status links.
   - Admits upstream items with `relevance_score >= 7.0` (`PREVIRAL_MIN_RELEVANCE=7.0`).

2. Pure-Merit Primary-Fact Dense-Semantic Breakthrough × X Phoenix Quantitative Score (0-100 pts, zero cashtag/ticker or corporate-allowlist bias):
   - Evaluates regex mechanisms, hard metrics, empirical rigor, and PR fluff strictly on
     **primary factual fields** (`title`, `specific_tech`, substantive `bottleneck_addressed`,
     feed-prefix-cleaned `raw_summary`) — never allowing upstream bots' subjective
     `why_it_matters`/`thesis` commentary, bare category enum labels, or public stock tickers
     to fabricate evidence or swing scores. When a feed stores only a metadata stub (`Newest
     Hacker News story. Points: ... Text: `), semantic prototype scoring falls back cleanly to
     `why_it_matters` rather than embedding feed boilerplate.
   - Semantic Breakthrough & Technical Depth (0-24): projects each fresh candidate (raw
     primary document text) onto cached, instruction-prefixed (`Instruct:/Query:`) dense
     contrastive prototype banks (6 multi-vertical breakthrough anchors vs. PR-fluff and
     routine-survey negative anchors) with symmetric hardware/systems bottleneck vocabulary.
   - Empirical Proof & Copy-Link / DM-Share Density (0-19): hard numeric/unit step-change
     extraction (`>=20%`, `>=2x`, `TB/s`, `GW/MW`, `Phase 2/3`, `qubits`, `sub-2nm`) paired
     with contrastive dense semantic empirical/open-artifact proof scoring (`proof_sim - neg_sim`).
   - Empirically Calibrated Upstream Domain-Bot Conviction (0-16): calibrated to the observed
     4-tier upstream integer distribution (`7.0`: ~47%, `8.0`: ~45%, `9.0`: ~9.4%, `10.0`: ~0.2%):
     `7.0 -> 0.0`, `8.0 -> 3.0`, `9.0 -> 11.0`, `10.0 -> 16.0` (piecewise-linear interpolation).
   - Model-Calibrated Dense Pairwise Thresholds: reuses Track 2A's persisted `similarity_calibration`
     (plus empirical off-diagonal `fresh_vs_fresh` MAD calibration on pools >= 15) across ALL
     dense similarity gates — convergence (`>=0.78`), topic cooldown (`>=0.84`), fresh-cluster
     dedup (`>=0.86`), archive novelty, and external saturation — keeping topic cooldown and
     dedup strictly above convergence so distinct breakthroughs in narrow verticals are never
     silenced while Stage 2 LLM avoids duplicate-story picks. One publisher counts as one source,
     and a confirmation between two outlets is paid once, to the stronger item.
   - Structural Host-Aware Source Asymmetry (0-9): primary research, code/model release venues,
     peer-reviewed journals, and public standards/academic institutions (`9.0`), specialist trade
     press (`7.5`), independent blogs (`5.0`), public aggregators (`2.5`), mainstream press (`1.5`)
     — strictly structural venue classes with zero hardcoded corporate favoritism.
   - X-Aligned Freshness Decay (0-11, H = 24h) + External-Saturation Disqualification
     (drops stories already viral in Output 1; no inverted `0.34-0.58` adjacent-wave bonus) +
     Smooth Hybrid Semantic & Lexical PR-Fluff Guard (up to -22, scoped to the headline and to a
     partnership announced in the story's first sentence; the lack-of-substance surcharge applies
     only when a PR/financing fluff signal is present, never penalizing terse real releases) +
     Routine Academic/Survey Dampener (-12 unless converged or refuted by dense breakthrough margin).

3. Fixed-Reference 72h Statistical Outlier Gate + Publisher-Blind Semantic MMR Shortlist + Cooldown & Optional Pacing:
   - Computes robust cohort median + MAD z-scores across the FULL deduplicated 72h pool
     before removing surfaced/rejected items.
   - When more qualifying items exist than `shortlist_size`, selects the Stage 2 shortlist using
     publisher-blind, model-calibrated semantic MMR (`mmr_lambda = 0.80`) so a flood of closely
     related sub-topic papers cannot crowd out distinct breakthroughs in other verticals without
     penalizing any venue's merit score or adding rigid quotas.
   - Never backfills from already-surfaced cooldown items; enforces calibrated topic-level
     cooldown dedup and `previral_evaluations` rejection memory.
   - Optional cap-free rolling 24h dynamic conviction pacing (`PREVIRAL_DAILY_PACING_TARGET`, off by
     default) holds picks back rather than marking them permanently rejected.

4. LLM-Led Stage 2 Qualification + Silence-by-Default:
   - Stage 1 quant acts as a fast objective shortlist/outlier filter (top 12); Stage 2 LLM
     evaluates the shortlist and leads the post-blend conviction score (`PREVIRAL_LLM_BLEND_WEIGHT=0.85`
     in pipeline runs, `0.85 * LLM + 0.15 * Quant`) so brittle regex fluctuations cannot override
     editorial LLM judgment.
   - Respects intentional LLM silence (`{"picks": []}`) — deterministic fallback runs ONLY
     when the LLM is disabled, unavailable, or errors, never to override an editorial reject.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from src.external_collectors import canonicalize_url
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalTrendCluster, PreViralPick
from src.security_utils import strip_html
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import parse_timestamp_utc, resolve_item_freshness_utc
from src.trend_detector import _artifact_key, _publisher_origin_key

log = logging.getLogger(__name__)

# Qwen3-Embedding asymmetric query instruction applied strictly to the 13 static prototypes
# (candidate DB articles remain raw documents, matching Qwen3-Embedding's official format with
# zero extra per-article token overhead).
SEMANTIC_PROTOTYPE_INSTRUCT = (
    "Instruct: Given a technical editorial category description, retrieve news and research "
    "articles that belong to this specific editorial category rather than merely sharing a topic.\n"
    "Query: "
)

# Static contrastive dense semantic prototype banks (embedded once and cached permanently in SQLite).
# Contrastive projection (`pos_sim - max(pr_sim, survey_sim)`) cancels shared tech-domain anisotropy.
SEMANTIC_BREAKTHROUGH_PROTOTYPES: tuple[str, ...] = (
    (
        "Silicon fabrication, advanced packaging, or hardware interconnect breakthrough overcoming "
        "physical lithography, interposer warpage, memory bandwidth, thermal, or power-wall limits "
        "with measured chip or wafer performance leaps."
    ),
    (
        "Novel AI model architecture, inference serving engine, quantization kernel, compiler, or "
        "training algorithm delivering major latency, throughput, memory-efficiency, or capability "
        "step-changes over incumbent baselines."
    ),
    (
        "Experimental quantum error correction threshold, fault-tolerant logical qubit, silicon "
        "photonics co-packaged optics, superconductor, or engineered material breaking fundamental "
        "physical scaling limits."
    ),
    (
        "Clinical trial or experimental biomedical breakthrough demonstrating verified therapeutic "
        "efficacy, precision gene editing, protein engineering, or disease-reversing biological "
        "mechanisms with quantitative outcomes."
    ),
    (
        "Physical hardware prototype or engineering milestone in fusion plasma confinement, next-"
        "generation nuclear or battery energy density, autonomous robotics, or aerospace propulsion "
        "verified by real-world test data."
    ),
    (
        "Verifiable open-weight model release, open-source systems codebase, hardware tape-out "
        "measurement, or technical teardown exposing major engineering trade-offs and unit economics."
    ),
)

SEMANTIC_EMPIRICAL_PROOF_PROTOTYPES: tuple[str, ...] = (
    (
        "Experimental silicon tape-out measurements, wafer yield data, controlled benchmark ablation "
        "curves, physical roofline numbers, or verified clinical trial efficacy measurements."
    ),
    (
        "Reproducible open-source codebase, open-weight model checkpoint, public compiler kernel "
        "implementation, formal mathematical proof, or verifiable engineering benchmark artifact."
    ),
)

SEMANTIC_PR_FLUFF_PROTOTYPES: tuple[str, ...] = (
    (
        "Corporate press release announcing a strategic business partnership, commercial pilot, "
        "memorandum of understanding, executive appointment, board member hire, or enterprise "
        "collaboration without technical proof."
    ),
    (
        "Marketing event announcement, industry award, Gartner Magic Quadrant leader recognition, "
        "webinar, podcast, fireside chat, conference booth sponsorship, or annual ecosystem roadmap "
        "commentary."
    ),
    (
        "Routine corporate financing, debt bond offering, office opening, hiring initiative, "
        "quarterly newsletter, or weekly industry news roundup with no new technological discovery."
    ),
)

SEMANTIC_ROUTINE_SURVEY_PROTOTYPES: tuple[str, ...] = (
    (
        "Comprehensive academic literature survey, systematic review, taxonomy, tutorial, or broad "
        "overview summarizing existing prior work without introducing a new breakthrough mechanism "
        "or experimental leap."
    ),
    (
        "Position paper, opinion commentary, preliminary case study, or minor empirical comparison "
        "reporting small incremental variance on standard benchmarks."
    ),
)

# High-value quantitative metrics & physical/engineering units (excludes bare calendar years & "10k attendees")
QUANT_BENCHMARK_RE = re.compile(
    r"(?:"
    r"\$\d+(?:\.\d+)?\s*(?:[bmk]\b|billion\b|million\b|trillion\b|/[a-z]+)"
    r"|\b\d+(?:\.\d+)?\s*(?:%"
    r"|x\b|nm\b|um\b|mm\b|gb\b|tb\b|pb\b|gb/s\b|tb/s\b|gbps\b|tbps\b"
    r"|mw\b|gw\b|kw\b|w\b|kv\b|pj/bit\b|(?-i:ms|us|µs|μs|ns)\b|kelvin\b|mk\b|ghz\b|mhz\b"
    r"|tflops\b|pflops\b|tops\b|tok/s\b|tokens/s\b|fps\b"
    r"|qubits?\b|reticles?\b|layers?\b|billion\b|million\b)"
    r"|\b\d+(?:\.\d+)?(?-i:\s+K\b)"
    r"|\bphase\s*[123]\b"
    r")",
    re.IGNORECASE,
)

# Step-change proof magnitude detector (separates shock deltas from routine 1-3% tweaks)
STEP_CHANGE_METRIC_RE = re.compile(
    r"(?:"
    r"\b(?:[2-9]\d|\d{3,})(?:\.\d+)?\s*%"
    r"|\b(?:[2-9]|\d{2,})(?:\.\d+)?\s*x\b"
    r"|\b0?\.\d+\s*%\s*(?:logical\s+)?error\b"
    r"|\b\d+(?:\.\d+)?\s*(?:tb/s\b|tbps\b|gw\b|mw\b|pj/bit\b|pflops\b|tflops\b|qubits?\b|reticles?\b)"
    r"|\b(?:1\.\d|2(?:\.0)?)\s*nm\b"
    r"|\bphase\s*[23]\b"
    r")",
    re.IGNORECASE,
)

# Reproducible open-artifact proof markers (lets non-numeric open-weight/compiler releases qualify)
OPEN_ARTIFACT_PROOF_RE = re.compile(
    r"\b(?:open-?source|open-?weight|codebase|weights|tape-?out|clinical\s+trial|verified)\b",
    re.IGNORECASE,
)

# Technical bottlenecks, capability leaps & substantive trade-offs (symmetric across hardware/software enums)
TECH_MECHANISM_RE = re.compile(
    r"\b(?:"
    r"bottlenecks?|warpage|yields?|cliff|shortage|ceiling|limit|limits|defect|stochastic"
    r"|vs\.?|versus|replaces?|obsoletes?|beats?|outperforms?|surpass(?:es)?"
    r"|cheaper|faster|cuts?|halves?|doubles?|triples?|slashe?s"
    r"|latency|thermal|cooling|power(?:\s+wall)?|energy|voltage|wattage|efficiency"
    r"|memory(?:\s+wall)?|bandwidth|throughput|interconnect|disaggregated|packaging|lithography"
    r"|scaling|reliability|degradation|capacit(?:y|ance)|density|utilization|overhead|congestion|fragmentation"
    r"|cost|margin|capex|squeeze"
    r"|fault-?tolerant|error correction|logical qubit|surface code|coherence"
    r"|co-?packaged optics|silicon photonics|glass core|hybrid bonding|backside power"
    r"|solid-?state|superconduct(?:ing|or)|fusion|plasma|cryogenic|tape-?out"
    r"|gene editing|prime editing|clinical efficacy|protein folding|molecular"
    r"|ban|tariff|export control|supply constraint|delay|failure|trade-?off"
    r")\b",
    re.IGNORECASE,
)

# Empirical proof, measurement, and visualizable artifact markers (sparse fallback & hybrid proof)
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

# A sentence that announces a partnership outright
_PARTNERSHIP_NEWS = (
    r"strategic partnership"
    r"|(?:announc|expand|extend|deepen|form|strengthen)\w*\s+(?:(?:an?|its|our|their|the|new|strategic|global)\s+){0,3}"
    r"(?:partnership|collaboration|alliance)"
)
PARTNERSHIP_NEWS_RE = re.compile(rf"\b(?:{_PARTNERSHIP_NEWS})\b", re.IGNORECASE)

# Corporate PR fluff patterns that trigger X's `not_interested` (-61.8) / `mute` (-58.8) suppression
PR_FLUFF_RE = re.compile(
    rf"\b(?:{_PARTNERSHIP_NEWS}|"
    r"partner(?:s|ed|ing)?\s+with|team(?:s|ed|ing)?\s+up\s+with|collaborates?\s+with"
    r"|signs\s+(?:mou|memorandum|agreement|deal)"
    r"|joins board|board of directors"
    r"|names new|appoints|appointed as|webinar|podcast|fireside chat|panel discussion"
    r"|wins award|named a leader|magic quadrant|booth at|exhibit at|sponsor(?:ing|s)?"
    r"|press release|opens new office|ribbon cutting|hiring spree|career fair"
    r"|quarterly newsletter|weekly roundup|event recap"
    r")\b",
    re.IGNORECASE,
)

# What the upstream bots store in front of the article text: `Tags: .. | Author: .. | Summary: ..`,
# `Author: J. Smith. Tags: a, b. ..` or `Newest Hacker News story. Points: 5. Comments: 2. Text: ..`.
_FEED_PREFIX_RE = re.compile(
    r"(?:Tags:[^|]*\|\s*)?(?:Author:[^|]*\|\s*)?Summary:\s*"
    r"|\w+ Hacker News story\. Points: \d+\. Comments: \d+\.(?:\s*Text:\s*)?"
    r"|(?:Author:(?:[^.]|(?<=\b[A-Z])\.)*\.\s+)?(?:Tags:(?:[^.]|(?<=\b[A-Z])\.|\.(?=\w))*\.\s+)?"
)
_BARE_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
# A capital must follow, so `Inc. today` and `Dec. 30` do not end a sentence.
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]”’]*\s+(?=[\"'“(\[]?[A-Z])|\n")

# Routine academic surveys, literature reviews, and incremental empirical studies (dampened unless converged)
ROUTINE_ACADEMIC_NOISE_RE = re.compile(
    r"\b(?:"
    r"a\s+survey\s+of|survey\s+on|comprehensive\s+survey|literature\s+review|systematic\s+review"
    r"|position\s+paper|revisiting\b|towards?\s+understanding|a\s+case\s+study|preliminary\s+study"
    r"|an\s+empirical\s+study|comparative\s+study|tutorial\s+on|taxonomy\s+of|overview\s+of"
    r")\b",
    re.IGNORECASE,
)

# Automated GitHub CI/nightly/commit-counter/RC tags that are not milestone releases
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

_ALREADY_ON_X_HOSTS = frozenset({"x.com", "twitter.com", "mobile.twitter.com", "mobile.x.com"})

# Bare upstream taxonomy enum labels stored in `bottleneck_addressed` (e.g. "compute", "power",
# "memory bandwidth"). Excluding ONLY these bare enum labels prevents "memory bandwidth" from
# outscoring "compute" on identical articles while preserving concise real bottlenecks such as
# "CoWoS-L warpage" or "HBM4 yield cliff".
_GENERIC_BOTTLENECK_ENUMS = frozenset(
    {
        "compute",
        "memory",
        "memory bandwidth",
        "interconnect",
        "power",
        "thermal",
        "cooling",
        "energy",
        "quantization",
        "packaging",
        "latency",
        "throughput",
        "scaling",
        "networking",
        "storage",
        "software",
        "hardware",
        "general",
        "other",
    }
)

# Structural primary research, code/model release, and peer-reviewed journal venues (9.0 pts).
# Strictly venue classes — zero hardcoded corporate/lab allowlists.
PRIMARY_HIGH_ASYMMETRY_SOURCES: tuple[str, ...] = (
    "arxiv",
    "biorxiv",
    "medrxiv",
    "eprint",
    "github",
    "huggingface",
    "hugging face",
    "nature",
    "science",
    "ieee",
    "acm",
    "openreview",
)
PRIMARY_HIGH_ASYMMETRY_DOMAINS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "biorxiv.org",
        "medrxiv.org",
        "eprint.iacr.org",
        "github.com",
        "huggingface.co",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "openreview.net",
    }
)
# Structural public-institution TLDs (government standards/regulatory agencies & universities)
_PRIMARY_INSTITUTION_TLD_RE = re.compile(r"(?:\.gov|\.edu|\.ac\.[a-z]{2})$", re.IGNORECASE)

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
    "quantum computing report",
    "fierce biotech",
    "endpoints news",
    "therobotreport",
    "robot report",
    "spacenews",
    "payload",
    "blocks and files",
    "ieee spectrum",
)
SPECIALIST_TRADE_DOMAINS: frozenset[str] = frozenset(
    {
        "semiengineering.com",
        "semianalysis.com",
        "servethehome.com",
        "chipsandcheese.com",
        "trendforce.com",
        "digitimes.com",
        "eetimes.com",
        "tomshardware.com",
        "nextplatform.com",
        "hpcwire.com",
        "world-nuclear-news.org",
        "thequantuminsider.com",
        "quantumcomputingreport.com",
        "fiercebiotech.com",
        "endpts.com",
        "therobotreport.com",
        "spacenews.com",
        "payloadspace.com",
        "blocksandfiles.com",
        "spectrum.ieee.org",
    }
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
MAINSTREAM_SATURATED_DOMAINS: frozenset[str] = frozenset(
    {
        "theverge.com",
        "techcrunch.com",
        "cnet.com",
        "engadget.com",
        "zdnet.com",
        "wired.com",
        "reuters.com",
        "bloomberg.com",
        "cnbc.com",
        "forbes.com",
        "businessinsider.com",
        "yahoo.com",
        "mashable.com",
        "gizmodo.com",
    }
)

# Already-public social/aggregator feeds (lower pre-viral edge, softly calibrated rather than banned)
AGGREGATOR_PUBLIC_SOURCES: tuple[str, ...] = (
    "hacker news",
    "hackernews",
    "ycombinator",
    "show hn",
    "ask hn",
    "techmeme",
)
AGGREGATOR_PUBLIC_DOMAINS: frozenset[str] = frozenset(
    {
        "news.ycombinator.com",
        "ycombinator.com",
        "techmeme.com",
    }
)

_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\b", re.IGNORECASE)

FRESHNESS_HALF_LIFE_HOURS = 24.0
MIN_BOTTLENECK_FINDING_CHARS = 24
MIN_SUBSTANTIVE_SUMMARY_CHARS = 30
COHORT_OUTLIER_MIN_POOL = 8
COHORT_FLOOR_CAP = 68.0
REEVAL_QUANT_JUMP_DELTA = 8.0
DEFAULT_SEMANTIC_MARGIN_SCALE = 0.15
MIN_SEMANTIC_MARGIN_SCALE = 0.10
MAX_SEMANTIC_MARGIN_SCALE = 0.22
MAX_ARCHIVE_NOVELTY_ITEMS = 3000
DEFAULT_DENSE_CONVERGENCE_THRESHOLD = 0.78
SPARSE_CONVERGENCE_THRESHOLD = 0.30
DEFAULT_DENSE_TOPIC_COOLDOWN_THRESHOLD = 0.84
DEFAULT_DENSE_DEDUP_THRESHOLD = 0.86
DEFAULT_DENSE_NOVELTY_LOW = 0.55
DEFAULT_DENSE_NOVELTY_HIGH = 0.92
DEFAULT_DENSE_EXT_SAT_SOFT = 0.80
DEFAULT_DENSE_EXT_SAT_HARD = 0.84
TRACK2B_BATCH_CALIBRATION_MIN_ITEMS = 15
SHORTLIST_MMR_LAMBDA = 0.80
DEFAULT_LLM_BLEND_WEIGHT = 0.60  # Legacy direct-call fallback; `run_pipeline()` and `.env.example` default to 0.85

# Empirically calibrated Track 2B upstream conviction curve (0-16 pts) anchored on the live
# 17.5k-row multi-bot distribution (7.0: 47.2%, 8.0: 45.5%, 9.0: 9.4%, 10.0: 0.17%).
_RELEVANCE_CONVICTION_ANCHORS: tuple[tuple[float, float], ...] = (
    (7.0, 0.0),
    (8.0, 3.0),
    (9.0, 11.0),
    (10.0, 16.0),
)


@dataclass(frozen=True)
class _Track2BDenseThresholds:
    """Unified dense cosine thresholds for Track 2B calibrated against Track 2A & batch MAD."""

    convergence: float
    dedup: float
    topic_cooldown: float
    novelty_low: float
    novelty_high: float
    ext_sat_soft: float
    ext_sat_hard: float
    source: str = "default"


@dataclass
class _FreshCandidate:
    item: BotDBItem
    dedup_key: str
    effective_dt: datetime
    age_hours: float
    quant_score: float = 0.0
    cohort_z_score: float | None = None
    semantic_breakthrough_margin: float | None = None
    drivers: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    mechanism_hits: list[str] = field(default_factory=list)
    convergence_count: int = 1
    convergence_bots: int = 1
    corpus_novelty: float = 0.75
    adjacent_trend_label: str = ""
    adjacent_trend_sim: float = 0.0
    is_externally_saturated: bool = False
    breakdown: dict[str, float] = field(default_factory=dict)
    surface_count: int = 0
    in_cooldown: bool = False
    prev_eval_record: dict[str, Any] | None = None


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _ramp(val: float, lo: float, hi: float) -> float:
    """Continuous clamped linear ramp mapping `lo -> 0.0` and `hi -> 1.0`."""
    if hi <= lo:
        return 1.0 if val >= hi else 0.0
    return max(0.0, min(1.0, (val - lo) / (hi - lo)))


def _score_db_conviction(relevance_score: float) -> float:
    """Map upstream bot `relevance_score` onto 0-16 pts calibrated to empirical rarity.

    Live multi-bot distributions contain exclusively integer scores >= 7.0 where ~92.7%
    sit at 7.0 or 8.0 and only ~9.6% reach 9.0+. Piecewise-linear interpolation across
    `(7.0 -> 0.0, 8.0 -> 3.0, 9.0 -> 11.0, 10.0 -> 16.0)` gives 7.0 baseline admission
    with zero free points while cleanly separating true top-decile 9.0+ items (+8.0 pts
    above 8.0) and preserving strict monotonicity for fractional scores.
    """
    rel = float(relevance_score)
    if rel <= _RELEVANCE_CONVICTION_ANCHORS[0][0]:
        return _RELEVANCE_CONVICTION_ANCHORS[0][1]
    for (x0, y0), (x1, y1) in zip(
        _RELEVANCE_CONVICTION_ANCHORS,
        _RELEVANCE_CONVICTION_ANCHORS[1:],
    ):
        if rel <= x1:
            t = (rel - x0) / (x1 - x0)
            return round(y0 + t * (y1 - y0), 2)
    return _RELEVANCE_CONVICTION_ANCHORS[-1][1]


def _url_dedup_key(url: str) -> str:
    """Canonical artifact key for cross-track exclusion, cross-bot dedup, and cooldown lookups."""
    raw = (url or "").strip()
    if not raw:
        return ""
    return _artifact_key(raw) or canonicalize_url(raw) or raw


def _is_automated_release_tag_url(url: str) -> bool:
    """Return True for automated GitHub CI/nightly/commit-counter/RC tags (not milestone releases)."""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw)
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        return False
    path = unquote(parsed.path or "")
    m = re.search(r"/releases/tag/(.+)$", path, re.IGNORECASE)
    if not m:
        return False
    tag = m.group(1).strip("/")
    return bool(_AUTO_GH_TAG_RE.search(tag))


def _is_already_on_x_url(url: str) -> bool:
    """Return True when a DB item points directly to an already-live X/Twitter post."""
    host = urlsplit((url or "").strip()).netloc.lower().removeprefix("www.")
    return host in _ALREADY_ON_X_HOSTS


def _publisher_key(item: BotDBItem) -> str:
    """One key per publisher: its website, or the feed name on shared hosts (`arXiv / cs.AR` -> `arxiv`)."""
    kind, _, label = (item.source or "").strip().lower().partition(" / ")
    feed = (label if label and kind in {"rss", "web"} else kind) or item.bot_name
    return _publisher_origin_key(item.url) or feed


def _host_matches_domains(host: str, domains: frozenset[str]) -> bool:
    if not host:
        return False
    return host in domains or any(host.endswith(f".{d}") for d in domains)


def _text_matches_source_names(src_meta: str, names: tuple[str, ...]) -> bool:
    if not src_meta:
        return False
    for name in names:
        # Journal names double as common words: `Science Robotics` counts, `Ars Technica Science` does not.
        start = r"(?:^|/ )" if name in {"nature", "science"} else r"(?<![a-z0-9])"
        if re.search(rf"{start}{re.escape(name)}(?![a-z0-9])", src_meta):
            return True
    return False


def _score_source_asymmetry(item: BotDBItem) -> tuple[float, str]:
    """Score source information asymmetry strictly on structural venue classes (never corporate allowlists).

    - Public social aggregators (`2.5`) and mainstream saturated press (`1.5`) sit below
      independent engineering outlets (`5.0`), specialist trade press (`7.5`, including
      `spectrum.ieee.org`), and primary research/code/model/journal/public-institution
      venues (`9.0`, treating arXiv, IACR ePrint, IEEE/ACM, Nature/Science, GitHub,
      Hugging Face, `.gov`, `.edu`, and `.ac.*` on equal footing).
    """
    host = urlsplit((item.url or "").strip()).netloc.lower().removeprefix("www.")
    src_only = (item.source or "").strip().lower()
    src_type = (item.source_type or "").strip().lower()
    src_meta = f"{src_only} {src_type}".strip()

    # Softly calibrate HN/Techmeme-sourced DB items (already visible on aggregators, still allowed on merit)
    if (
        _host_matches_domains(host, AGGREGATOR_PUBLIC_DOMAINS)
        or _text_matches_source_names(src_meta, AGGREGATOR_PUBLIC_SOURCES)
        or src_only in {"hn", "hn_algolia"}
        or bool(_HN_PREFIX_RE.match((item.title or "").strip()))
    ):
        return 2.5, ""
    # Check explicit trade press before `ieee.org` so `spectrum.ieee.org` scores 7.5 while IEEE papers score 9.0.
    if (
        _host_matches_domains(host, SPECIALIST_TRADE_DOMAINS)
        or _text_matches_source_names(src_meta, SPECIALIST_TRADE_SOURCES)
    ):
        return 7.5, "Specialist trade intelligence"
    if (
        _host_matches_domains(host, PRIMARY_HIGH_ASYMMETRY_DOMAINS)
        or _text_matches_source_names(src_meta, PRIMARY_HIGH_ASYMMETRY_SOURCES)
        or bool(_PRIMARY_INSTITUTION_TLD_RE.search(host))
        or src_type in {"research", "preprint", "github_release", "official_blog", "lab_blog"}
    ):
        return 9.0, "Primary engineering/research source"
    if "specialist" in src_type:
        return 7.5, "Specialist trade intelligence"
    if (
        _host_matches_domains(host, MAINSTREAM_SATURATED_DOMAINS)
        or _text_matches_source_names(src_meta, MAINSTREAM_SATURATED_SOURCES)
    ):
        return 1.5, ""
    return 5.0, ""


def _select_balanced_archive_items(
    raw_archive: list[tuple[datetime, BotDBItem]],
    max_items: int = MAX_ARCHIVE_NOVELTY_ITEMS,
) -> list[BotDBItem]:
    """Select historical archive items evenly across all bots (newest-first round-robin)
    so high-volume bots can never crowd out other bots from novelty comparison."""
    if not raw_archive or max_items <= 0:
        return []

    by_bot: dict[str, list[tuple[datetime, BotDBItem]]] = defaultdict(list)
    seen_keys: set[str] = set()
    for eff_dt, item in sorted(raw_archive, key=lambda pair: pair[0], reverse=True):
        dk = _url_dedup_key(item.url)
        if dk and dk in seen_keys:
            continue
        if dk:
            seen_keys.add(dk)
        by_bot[item.bot_name or "default"].append((eff_dt, item))

    bot_names = sorted(by_bot.keys())
    selected: list[BotDBItem] = []
    idx = 0
    while len(selected) < max_items:
        added_any = False
        for bname in bot_names:
            bucket = by_bot[bname]
            if idx < len(bucket):
                selected.append(bucket[idx][1])
                added_any = True
                if len(selected) >= max_items:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _resolve_track2b_dense_thresholds(
    base_conv_threshold: float,
    state_store: StateStore | None,
    model_id: str,
    dimensions: int,
    fresh_vs_fresh: np.ndarray | None = None,
) -> _Track2BDenseThresholds:
    """Resolve all Track 2B dense similarity cut-offs from Track 2A's persisted calibration
    and (when `n_fresh >= 15`) the empirical off-diagonal `fresh_vs_fresh` background.

    Reuses Track 2A's `_calibration_from_stats` and `_estimate_dense_background` so every
    Track 2B dense gate — convergence, topic cooldown, fresh-cluster dedup, archive novelty,
    and external saturation — scales consistently with the active embedding model (e.g.
    `qwen/qwen3-embedding-8b`) and preserves strict ordering:
        `novelty_low < convergence < topic_cooldown <= dedup <= novelty_high`
    so distinct breakthroughs in narrow micro-niches are never silently suppressed by
    72h topic cooldown or over-merged in Stage 1 dedup (while Stage 2 LLM avoids duplicate
    story selection across the 12-item shortlist).
    """
    from src.matcher import _calibration_from_stats, _estimate_dense_background

    conv_floor = max(0.50, min(0.90, float(base_conv_threshold)))

    cal_2a = None
    if state_store is not None and model_id and dimensions > 0:
        persisted = state_store.get_similarity_calibration(model_id, dimensions)
        if persisted is not None:
            cal_2a = _calibration_from_stats(
                bg_median=persisted["bg_median"],
                bg_sigma=persisted["bg_sigma"],
                source="persisted_2a",
                sample_count=persisted["sample_count"],
            )

    cal_ff = None
    if (
        fresh_vs_fresh is not None
        and fresh_vs_fresh.ndim == 2
        and fresh_vs_fresh.shape[0] >= TRACK2B_BATCH_CALIBRATION_MIN_ITEMS
        and fresh_vs_fresh.shape[0] == fresh_vs_fresh.shape[1]
    ):
        n_f = int(fresh_vs_fresh.shape[0])
        tri_i, tri_j = np.triu_indices(n_f, k=1)
        off_diag = fresh_vs_fresh[tri_i, tri_j]
        if off_diag.size > 0:
            obs_med, obs_sig, n_pairs = _estimate_dense_background(off_diag)
            cal_ff = _calibration_from_stats(
                bg_median=obs_med,
                bg_sigma=obs_sig,
                source="batch_fresh_mad",
                sample_count=n_pairs,
            )

    # DB-vs-DB gates (convergence, topic cooldown, dedup, archive novelty) adopt the stricter
    # of Track 2A's persisted calibration and the live fresh_vs_fresh off-diagonal distribution
    # so higher within-domain background similarity cannot trigger false convergence or over-dedup.
    cal_db = cal_2a
    if cal_ff is not None and (cal_db is None or cal_ff.drift_guard > cal_db.drift_guard):
        cal_db = cal_ff

    if cal_db is not None:
        convergence = min(0.90, max(conv_floor, cal_db.drift_guard))
        topic_cooldown = min(
            0.93,
            max(
                DEFAULT_DENSE_TOPIC_COOLDOWN_THRESHOLD,
                convergence + 0.04,
                cal_db.drift_guard + 0.75 * cal_db.bg_sigma,
            ),
        )
        dedup = min(
            0.94,
            max(
                DEFAULT_DENSE_DEDUP_THRESHOLD,
                convergence + 0.06,
                cal_db.drift_guard + cal_db.bg_sigma,
            ),
        )
        novelty_high = min(0.96, max(DEFAULT_DENSE_NOVELTY_HIGH, dedup + 0.06))
        novelty_low = min(novelty_high - 0.10, max(0.45, cal_db.entry_threshold))
        source = cal_db.source
    else:
        convergence = conv_floor
        topic_cooldown = min(0.93, max(DEFAULT_DENSE_TOPIC_COOLDOWN_THRESHOLD, convergence + 0.04))
        dedup = min(0.94, max(DEFAULT_DENSE_DEDUP_THRESHOLD, convergence + 0.06))
        novelty_high = min(0.96, max(DEFAULT_DENSE_NOVELTY_HIGH, dedup + 0.06))
        novelty_low = min(novelty_high - 0.10, DEFAULT_DENSE_NOVELTY_LOW)
        source = "default"

    # External saturation compares DB items against external Output 1 centroids — the exact same
    # cross-distribution calibrated by Track 2A (`cal_2a`).
    if cal_2a is not None:
        ext_sat_soft = min(
            0.92,
            max(DEFAULT_DENSE_EXT_SAT_SOFT, cal_2a.drift_guard + 0.5 * cal_2a.bg_sigma),
        )
        ext_sat_hard = min(
            0.95,
            max(
                DEFAULT_DENSE_EXT_SAT_HARD,
                ext_sat_soft + 0.04,
                cal_2a.drift_guard + cal_2a.bg_sigma,
            ),
        )
    else:
        ext_sat_soft = DEFAULT_DENSE_EXT_SAT_SOFT
        ext_sat_hard = DEFAULT_DENSE_EXT_SAT_HARD

    return _Track2BDenseThresholds(
        convergence=round(convergence, 4),
        dedup=round(dedup, 4),
        topic_cooldown=round(topic_cooldown, 4),
        novelty_low=round(novelty_low, 4),
        novelty_high=round(novelty_high, 4),
        ext_sat_soft=round(ext_sat_soft, 4),
        ext_sat_hard=round(ext_sat_hard, 4),
        source=source,
    )


def _resolve_dense_convergence_threshold(
    base_threshold: float,
    state_store: StateStore | None,
    model_id: str,
    dimensions: int,
) -> float:
    """Resolve Track 2B dense convergence threshold (default 0.78, aligned with Track 2C).

    Delegates to `_resolve_track2b_dense_thresholds()` so convergence stays synchronized
    with Track 2A's persisted `similarity_calibration`.
    """
    return _resolve_track2b_dense_thresholds(
        base_conv_threshold=base_threshold,
        state_store=state_store,
        model_id=model_id,
        dimensions=dimensions,
    ).convergence


def _clean_raw_summary_body(raw_summary: str) -> str:
    """Strip HTML and upstream feed metadata wrappers (`Newest Hacker News story. Points: ...`,
    `Tags: ... | Author: ... | Summary: `) so stub summaries are detected cleanly."""
    text = strip_html(raw_summary).strip()
    if not text:
        return ""
    for _ in range(3):
        m = _FEED_PREFIX_RE.match(text)
        if m is None or m.end() == 0:
            break
        text = text[m.end() :].strip()
    if not text:
        return ""
    if text.lower() in {"comments", "comment", "n/a", "none", "-"} or _BARE_URL_ONLY_RE.fullmatch(text):
        return ""
    return text


def _story_lead(raw_summary: str) -> str:
    """First sentence of the story itself, without the byline and tags stored in front of it."""
    text = _clean_raw_summary_body(raw_summary)
    if not text:
        return ""
    # Anything shorter than 30 characters is a dateline or an abbreviation (`SAN JOSE, Calif. Acme ..`).
    end = next((m.end() for m in _SENTENCE_END_RE.finditer(text) if m.start() >= 30), len(text))
    return text[: min(end, 400)]


def _build_primary_evidence_text(item: BotDBItem) -> str:
    """Build primary factual text strictly from source/structured fields (never upstream bot notes).

    Excludes `why_it_matters`, `thesis`, and bare upstream category enum labels (`compute`,
    `power`, `memory bandwidth`, etc.) while keeping concise substantive bottlenecks
    (e.g. `CoWoS-L warpage`, `HBM4 yield cliff`).
    """
    bottleneck = (item.bottleneck_addressed or "").strip()
    substantive_bottleneck = (
        bottleneck if bottleneck and bottleneck.lower() not in _GENERIC_BOTTLENECK_ENUMS else ""
    )
    parts = [
        item.title,
        item.specific_tech,
        substantive_bottleneck,
        _clean_raw_summary_body(item.raw_summary),
    ]
    return " ".join(p.strip() for p in parts if p and p.strip())


def _build_semantic_eval_text(item: BotDBItem) -> str:
    """Compact primary-fact technical representation for dense contrastive prototype scoring.

    Prefers the source article's cleaned `raw_summary` over upstream bot editorial notes
    (`why_it_matters`, `thesis`) whenever a real summary body exists (`>= 30` chars), falling
    back to `why_it_matters` only when the feed provided no summary or a link-only HN stub.
    """
    raw_sum = _clean_raw_summary_body(item.raw_summary)
    body = raw_sum[:400] if len(raw_sum) >= MIN_SUBSTANTIVE_SUMMARY_CHARS else (item.why_it_matters or "")[:240]
    parts = [
        item.title,
        item.domain,
        item.specific_tech,
        item.bottleneck_addressed,
        body,
    ]
    joined = " ".join(p.strip() for p in parts if p and p.strip())
    if joined:
        return joined
    fallback = ((item.raw_summary or "")[:200] or (item.url or "")).strip()
    return fallback or "untitled"


def _compute_semantic_quality_scores(
    fresh_candidates: list[_FreshCandidate],
    embedding_engine: EmbeddingEngine | None,
) -> list[tuple[float, float, float, float]] | None:
    """Project fresh items onto cached, instruction-prefixed dense prototype banks in one call.

    Candidate articles are embedded as raw document texts while the 13 static prototypes carry
    Qwen3-Embedding's asymmetric `Instruct:/Query:` framing (cached permanently in SQLite).
    Returns per-candidate `(pos_sim, proof_sim, pr_sim, survey_sim)` tuples when dense
    embeddings are active, or `None` when embeddings are disabled/unavailable.
    """
    if not fresh_candidates or embedding_engine is None or not embedding_engine.enabled:
        return None

    eval_texts = [_build_semantic_eval_text(c.item) for c in fresh_candidates]
    raw_protos = (
        list(SEMANTIC_BREAKTHROUGH_PROTOTYPES)
        + list(SEMANTIC_EMPIRICAL_PROOF_PROTOTYPES)
        + list(SEMANTIC_PR_FLUFF_PROTOTYPES)
        + list(SEMANTIC_ROUTINE_SURVEY_PROTOTYPES)
    )
    all_protos = [f"{SEMANTIC_PROTOTYPE_INSTRUCT}{p}" for p in raw_protos]
    n_eval = len(eval_texts)
    n_pos = len(SEMANTIC_BREAKTHROUGH_PROTOTYPES)
    n_proof = len(SEMANTIC_EMPIRICAL_PROOF_PROTOTYPES)
    n_pr = len(SEMANTIC_PR_FLUFF_PROTOTYPES)

    dense_mat, _ = embedding_engine.embed_texts(eval_texts + all_protos)
    if (
        dense_mat is None
        or dense_mat.ndim != 2
        or dense_mat.shape[0] != n_eval + len(all_protos)
        or dense_mat.shape[1] == 0
    ):
        return None

    item_vecs = dense_mat[:n_eval]
    proto_vecs = dense_mat[n_eval:]
    pos_vecs = proto_vecs[:n_pos]
    proof_vecs = proto_vecs[n_pos : n_pos + n_proof]
    pr_vecs = proto_vecs[n_pos + n_proof : n_pos + n_proof + n_pr]
    survey_vecs = proto_vecs[n_pos + n_proof + n_pr :]

    pos_sims = np.clip(item_vecs @ pos_vecs.T, 0.0, 1.0)
    proof_sims = np.clip(item_vecs @ proof_vecs.T, 0.0, 1.0)
    pr_sims = np.clip(item_vecs @ pr_vecs.T, 0.0, 1.0)
    survey_sims = np.clip(item_vecs @ survey_vecs.T, 0.0, 1.0)

    results: list[tuple[float, float, float, float]] = []
    for i in range(n_eval):
        results.append(
            (
                float(np.max(pos_sims[i])),
                float(np.max(proof_sims[i])),
                float(np.max(pr_sims[i])),
                float(np.max(survey_sims[i])),
            )
        )
    return results


def _compute_semantic_margin_scale(
    proto_score_rows: list[tuple[float, float, float, float]] | None,
) -> float:
    """Compute a bounded, cohort-adaptive full-credit margin scale in [0.10, 0.22].

    When >= 8 fresh candidates exist, adapts the full-credit denominator to `2 * 1.4826 * MAD`
    of the pool's contrastive margins so tight real-world embedding spaces are neither starved
    by an oversized divisor nor hyper-amplified on flat noise pools (0.10 floor). Always keeps
    the class boundary anchored at margin = 0.0 (never shifts by batch median).
    """
    if not proto_score_rows or len(proto_score_rows) < COHORT_OUTLIER_MIN_POOL:
        return DEFAULT_SEMANTIC_MARGIN_SCALE
    margins = [pos - max(pr, surv) for pos, _, pr, surv in proto_score_rows]
    med_m = _median(margins)
    mad_m = _median([abs(m - med_m) for m in margins])
    robust_sigma = 1.4826 * mad_m
    return round(
        max(MIN_SEMANTIC_MARGIN_SCALE, min(MAX_SEMANTIC_MARGIN_SCALE, 2.0 * robust_sigma)),
        4,
    )


def _compute_similarity_blocks(
    fresh_texts: list[str],
    archive_texts: list[str],
    surfaced_texts: list[str],
    external_trends: list[ExternalTrendCluster] | None,
    embedding_engine: EmbeddingEngine | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, bool, str, int]:
    """Compute (fresh_vs_fresh, fresh_vs_archive, fresh_vs_surfaced, fresh_vs_external, is_dense, model_id, dims)."""
    n_fresh = len(fresh_texts)
    n_arch = len(archive_texts)
    n_surf = len(surfaced_texts)
    ext_list = external_trends or []
    n_ext = len(ext_list)

    if n_fresh == 0:
        return np.zeros((0, 0), dtype=np.float32), None, None, None, False, "", 0

    # Try dense embeddings if configured (typically 100% SQLite cache hits after Track 2A)
    if embedding_engine is not None and embedding_engine.enabled:
        db_texts = fresh_texts + archive_texts + surfaced_texts
        db_dense, db_backend = embedding_engine.embed_texts(db_texts)
        if (
            db_dense is not None
            and db_dense.ndim == 2
            and db_dense.shape[0] == len(db_texts)
            and db_dense.shape[1] > 0
        ):
            dense_dims = int(db_dense.shape[1])
            fresh_dense = db_dense[:n_fresh]
            arch_dense = db_dense[n_fresh : n_fresh + n_arch] if n_arch > 0 else None
            surf_dense = db_dense[n_fresh + n_arch :] if n_surf > 0 else None

            fresh_vs_fresh = np.clip(fresh_dense @ fresh_dense.T, 0.0, 1.0)
            fresh_vs_arch = (
                np.clip(fresh_dense @ arch_dense.T, 0.0, 1.0)
                if arch_dense is not None and arch_dense.shape[0] > 0
                else None
            )
            fresh_vs_surf = (
                np.clip(fresh_dense @ surf_dense.T, 0.0, 1.0)
                if surf_dense is not None and surf_dense.shape[0] > 0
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
                        and ext_dense_try.ndim == 2
                        and ext_backend == db_backend
                        and ext_dense_try.shape[0] == n_ext
                        and ext_dense_try.shape[1] == fresh_dense.shape[1]
                    ):
                        fresh_vs_ext = np.clip(fresh_dense @ ext_dense_try.T, 0.0, 1.0)

            return fresh_vs_fresh, fresh_vs_arch, fresh_vs_surf, fresh_vs_ext, True, db_backend, dense_dims

    # Low-memory sparse TF-IDF fallback (safe on 1 GB VPS droplets)
    ext_texts = [t.match_text() for t in ext_list]
    all_texts = fresh_texts + archive_texts + surfaced_texts + ext_texts
    sparse_vecs, _, _ = compute_tfidf_sparse(all_texts)

    fresh_sp = sparse_vecs[:n_fresh]
    arch_sp = sparse_vecs[n_fresh : n_fresh + n_arch]
    surf_sp = sparse_vecs[n_fresh + n_arch : n_fresh + n_arch + n_surf]
    ext_sp = sparse_vecs[n_fresh + n_arch + n_surf :]

    fresh_vs_fresh = sparse_cosine_similarity_matrix(fresh_sp, fresh_sp)
    fresh_vs_arch = (
        sparse_cosine_similarity_matrix(fresh_sp, arch_sp) if n_arch > 0 else None
    )
    fresh_vs_surf = (
        sparse_cosine_similarity_matrix(fresh_sp, surf_sp) if n_surf > 0 else None
    )
    fresh_vs_ext = (
        sparse_cosine_similarity_matrix(fresh_sp, ext_sp) if n_ext > 0 else None
    )
    return fresh_vs_fresh, fresh_vs_arch, fresh_vs_surf, fresh_vs_ext, False, "tfidf_bm25", 0


def _score_candidate(
    cand: _FreshCandidate,
    idx: int,
    all_fresh: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    fresh_vs_arch: np.ndarray | None,
    fresh_vs_ext: np.ndarray | None,
    external_trends: list[ExternalTrendCluster] | None,
    is_dense: bool,
    proto_scores: tuple[float, float, float, float] | None = None,
    margin_scale: float = DEFAULT_SEMANTIC_MARGIN_SCALE,
    dense_conv_thresh: float = DEFAULT_DENSE_CONVERGENCE_THRESHOLD,
    dense_thresholds: _Track2BDenseThresholds | None = None,
    credit_convergence: bool = True,
) -> None:
    item = cand.item
    # Score strictly on primary factual fields (title, specific_tech, substantive bottleneck,
    # feed-prefix-cleaned raw_summary) so upstream bot commentary cannot fabricate evidence.
    text = _build_primary_evidence_text(item)
    drivers: list[str] = []

    dt = dense_thresholds or _Track2BDenseThresholds(
        convergence=float(dense_conv_thresh),
        dedup=DEFAULT_DENSE_DEDUP_THRESHOLD,
        topic_cooldown=DEFAULT_DENSE_TOPIC_COOLDOWN_THRESHOLD,
        novelty_low=DEFAULT_DENSE_NOVELTY_LOW,
        novelty_high=DEFAULT_DENSE_NOVELTY_HIGH,
        ext_sat_soft=DEFAULT_DENSE_EXT_SAT_SOFT,
        ext_sat_hard=DEFAULT_DENSE_EXT_SAT_HARD,
    )

    # Precompute independent multi-source / cross-bot convergence so survey gating stays consistent
    conv_thresh = dt.convergence if is_dense else SPARSE_CONVERGENCE_THRESHOLD
    distinct_sources = {_publisher_key(item)}
    distinct_bots = {item.bot_name}
    for j in np.flatnonzero(fresh_vs_fresh[idx] >= conv_thresh):
        if j != idx:
            distinct_sources.add(_publisher_key(all_fresh[j].item))
            distinct_bots.add(all_fresh[j].item.bot_name)
    cand.convergence_count = len(distinct_sources)
    cand.convergence_bots = len(distinct_bots)

    pos_sim = 0.0
    proof_sim = 0.0
    pr_sim = 0.0
    survey_sim = 0.0
    neg_sim = 0.0
    sem_breakthrough_margin = 0.0
    sem_pr_margin = 0.0
    sem_survey_margin = 0.0
    pr_neg_conf = 0.0
    survey_neg_conf = 0.0
    sem_neg_conf = 0.0
    eff_margin_scale = max(MIN_SEMANTIC_MARGIN_SCALE, float(margin_scale))
    has_proto = proto_scores is not None
    if proto_scores is not None:
        pos_sim, proof_sim, pr_sim, survey_sim = proto_scores
        neg_sim = max(pr_sim, survey_sim)
        sem_breakthrough_margin = pos_sim - neg_sim
        sem_pr_margin = pr_sim - pos_sim
        sem_survey_margin = survey_sim - pos_sim
        pr_neg_conf = _ramp(sem_pr_margin, 0.03, 0.14)
        survey_neg_conf = _ramp(sem_survey_margin, 0.03, 0.14) if cand.convergence_count < 2 else 0.0
        sem_neg_conf = max(pr_neg_conf, survey_neg_conf)

    # --- 1. Semantic Breakthrough & Technical Depth (0-24 pts) ---
    mech_hits = list(dict.fromkeys(m.lower() for m in TECH_MECHANISM_RE.findall(text)))
    bottleneck_depth = (
        3.0 if len((item.bottleneck_addressed or "").strip()) >= MIN_BOTTLENECK_FINDING_CHARS else 0.0
    )
    tech_depth = 1.5 if len((item.specific_tech or "").strip()) >= 12 else 0.0
    lex_mech_pts = (
        (7.5 + 2.5 * (len(mech_hits) - 1) + (1.0 if len(mech_hits) >= 2 else 0.0))
        if mech_hits
        else 0.0
    )
    if has_proto:
        abs_norm = _ramp(pos_sim, 0.30, 0.70)
        margin_norm = _ramp(sem_breakthrough_margin, 0.0, eff_margin_scale)
        sem_pts = 20.0 * margin_norm * (0.55 + 0.45 * abs_norm) * (1.0 - sem_neg_conf)
        retention = _ramp(sem_breakthrough_margin, -0.10, 0.04) * (1.0 - sem_neg_conf)
        combined_mech = max(sem_pts, 0.55 * sem_pts + 0.45 * (lex_mech_pts * retention))
        mech_pts = min(24.0, combined_mech + (bottleneck_depth + tech_depth) * retention)
        if sem_breakthrough_margin >= 0.06 and pos_sim >= 0.42:
            drivers.append(f"Semantic breakthrough (+{sem_breakthrough_margin:.2f} margin)")
        elif mech_hits and retention > 0.2:
            drivers.append(f"Mechanism/debate: {', '.join(mech_hits[:2])}")
    else:
        mech_pts = min(24.0, lex_mech_pts + bottleneck_depth + tech_depth)
        if mech_hits:
            drivers.append(f"Mechanism/debate: {', '.join(mech_hits[:2])}")

    # --- 2. Empirical Proof & Copy-Link / DM-Share Density (0-19 pts) ---
    metrics = list(dict.fromkeys(m.strip() for m in QUANT_BENCHMARK_RE.findall(text)))
    rigor_hits = list(dict.fromkeys(m.lower() for m in EMPIRICAL_RIGOR_RE.findall(text)))
    metric_pts = min(11.0, 6.5 + 2.25 * (len(metrics) - 1)) if metrics else 0.0
    step_change_bonus = (
        2.0
        if (bool(STEP_CHANGE_METRIC_RE.search(text)) or len(metrics) >= 2)
        else 0.0
    )
    lex_rigor_pts = min(6.5, 2.2 * len(rigor_hits)) if rigor_hits else 0.0
    if has_proto:
        proof_margin = proof_sim - neg_sim
        proof_abs = _ramp(proof_sim, 0.35, 0.75)
        proof_margin_norm = _ramp(proof_margin, 0.0, max(0.14, eff_margin_scale))
        sem_proof_pts = 6.5 * proof_margin_norm * (0.55 + 0.45 * proof_abs) * (1.0 - sem_neg_conf)
        lex_rigor_eff = lex_rigor_pts * (1.0 - 0.70 * sem_neg_conf)
        rigor_pts = min(6.5, max(sem_proof_pts, lex_rigor_eff))
        has_open_artifact = (not metrics) and (
            (proof_margin >= 0.05 and sem_breakthrough_margin >= 0.05)
            or (len(rigor_hits) >= 3 and bool(OPEN_ARTIFACT_PROOF_RE.search(text)))
        )
        artifact_bonus = round(2.5 * (1.0 - sem_neg_conf), 2) if has_open_artifact else 0.0
    else:
        rigor_pts = lex_rigor_pts
        artifact_bonus = (
            2.5
            if (not metrics and len(rigor_hits) >= 3 and bool(OPEN_ARTIFACT_PROOF_RE.search(text)))
            else 0.0
        )
    evidence_pts = min(19.0, metric_pts + step_change_bonus + rigor_pts + artifact_bonus)
    if metrics:
        drivers.append(f"Copy-link metric: {', '.join(metrics[:2])}")

    # --- 3. Empirically Calibrated Upstream Domain-Bot Technical Conviction (0-16 pts) ---
    db_conv_pts = _score_db_conviction(item.relevance_score)

    # --- 4. Independent Multi-Source / Cross-Bot Convergence (0-11 pts) ---
    conv_pts = 0.0
    if cand.convergence_count >= 2 and credit_convergence:
        conv_pts = 11.0 if cand.convergence_bots >= 2 or cand.convergence_count >= 3 else 6.5
        drivers.append(f"{cand.convergence_count}-source convergence (<72h)")

    # --- 5. Corpus Novelty vs. 14-Day Archive (0-10 pts) ---
    if fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        max_arch_sim = float(np.max(fresh_vs_arch[idx]))
        if is_dense:
            span = max(0.10, dt.novelty_high - dt.novelty_low)
            novelty = max(0.0, min(1.0, (dt.novelty_high - max_arch_sim) / span))
        else:
            novelty = max(0.0, min(1.0, 1.0 - max_arch_sim * 1.4))
    else:
        novelty = 0.75
    cand.corpus_novelty = round(novelty, 3)
    novelty_pts = round(10.0 * novelty, 2)
    if novelty >= 0.78 and fresh_vs_arch is not None and fresh_vs_arch.shape[1] > 0:
        drivers.append(f"High novelty ({int(round(novelty * 100))}% vs archive)")

    # --- 6. Structural Source Asymmetry (0-9 pts) ---
    asym_pts, asym_label = _score_source_asymmetry(item)
    if asym_label:
        drivers.append(asym_label)

    # --- 7. X-Aligned Freshness Decay (0-11 pts, H = 24h for X's 48h For-You cutoff) ---
    decay = math.exp(-math.log(2.0) * (cand.age_hours / FRESHNESS_HALF_LIFE_HOURS))
    freshness_pts = round(11.0 * decay, 2)
    if cand.age_hours <= 12.0:
        drivers.append(f"Ultra-fresh ({max(1, int(round(cand.age_hours)))}h old)")
    elif cand.age_hours <= 24.0:
        drivers.append(f"Fresh ({int(round(cand.age_hours))}h old)")

    # --- 8. Hard External Saturation Guard (inverted 0.34-0.58 adjacent-wave bonus removed) ---
    wave_pts = 0.0
    cand.is_externally_saturated = False
    if fresh_vs_ext is not None and external_trends and fresh_vs_ext.shape[1] > 0:
        best_ext_idx = int(np.argmax(fresh_vs_ext[idx]))
        best_ext_sim = float(fresh_vs_ext[idx, best_ext_idx])
        best_trend = external_trends[best_ext_idx]
        cand.adjacent_trend_sim = round(best_ext_sim, 3)

        if is_dense:
            if best_ext_sim >= dt.ext_sat_hard and best_trend.trend_score >= 45.0:
                cand.is_externally_saturated = True
                wave_pts = -18.0
            elif best_ext_sim >= dt.ext_sat_soft:
                wave_pts = -4.0
        else:
            if best_ext_sim >= 0.62 and best_trend.trend_score >= 45.0:
                cand.is_externally_saturated = True
                wave_pts = -18.0
            elif best_ext_sim >= 0.55:
                wave_pts = -4.0

    # --- 9. Smooth Hybrid Semantic + Lexical PR-Fluff Guard (up to -22) & Survey Dampener (-12) ---
    # PR wording counts in the headline fields. In the story's first sentence only an outright partnership
    # announcement does: real releases also say "we collaborate with X" or "according to a press release",
    # and later sentences are often feed boilerplate ("Register for our webinar").
    fluff_hits = PR_FLUFF_RE.findall(f"{item.title} {item.specific_tech} {item.bottleneck_addressed}")
    fluff_hits += PARTNERSHIP_NEWS_RE.findall(_story_lead(item.raw_summary))
    has_engineering_metric = any(not m.lstrip().startswith("$") for m in metrics)
    survey_text = f"{item.title} {item.specific_tech}"
    lex_survey_hit = bool(ROUTINE_ACADEMIC_NOISE_RE.search(survey_text))
    lex_survey_weight = (
        1.0 - _ramp(sem_breakthrough_margin, 0.02, 0.08) if has_proto else 1.0
    )
    lex_survey_active = (
        lex_survey_weight if (cand.convergence_count < 2 and lex_survey_hit) else 0.0
    )
    has_semantic_substance = has_proto and sem_breakthrough_margin >= 0.06 and pos_sim >= 0.42
    has_core_evidence = bool(
        has_semantic_substance
        or has_engineering_metric
        or mech_hits
        or len(rigor_hits) >= 2
        or (bool(metrics) and bool(rigor_hits))
    )
    if fluff_hits or not has_core_evidence:
        substance_confidence = 0.0
    else:
        substance_confidence = round(max(0.0, 1.0 - max(sem_neg_conf, lex_survey_active)), 3)

    lex_fluff_pen = min(22.0, 14.0 * len(fluff_hits)) if fluff_hits else 0.0
    sem_fluff_pen = round(18.0 * _ramp(sem_pr_margin, 0.03, 0.21), 2) if has_proto else 0.0
    # Only apply the lack-of-substance surcharge when a PR/financing fluff signal actually fired
    # (prevents clean terse releases like "GLM-5.4 Weights Released" or "NSA PQC Statement" from
    # receiving a phantom -8.0 PR penalty when no PR wording or semantic fluff exists).
    has_dollar_only_metrics = (
        bool(metrics) and not has_engineering_metric and not mech_hits and len(rigor_hits) < 2
    )
    has_fluff_signal = bool(fluff_hits) or sem_fluff_pen > 0.0 or has_dollar_only_metrics
    no_substance_surcharge = round(8.0 * (1.0 - substance_confidence), 2) if has_fluff_signal else 0.0
    fluff_penalty = min(22.0, max(lex_fluff_pen, sem_fluff_pen) + no_substance_surcharge)

    survey_penalty = 0.0
    if cand.convergence_count < 2:
        sem_survey_pen = (
            round(12.0 * _ramp(sem_survey_margin, 0.03, 0.19), 2) if has_proto else 0.0
        )
        lex_survey_pen = round(12.0 * lex_survey_active, 2)
        survey_penalty = max(sem_survey_pen, lex_survey_pen)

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
            + freshness_pts
            + wave_pts
            - fluff_penalty
            - survey_penalty,
        ),
    )

    # Apply gentle fatigue penalty when an item has been surfaced in an older window
    if cand.surface_count > 0:
        fatigue = 0.72 ** min(cand.surface_count, 4)
        raw_total = round(raw_total * fatigue, 1)
    else:
        raw_total = round(raw_total, 1)

    cand.quant_score = raw_total
    cand.semantic_breakthrough_margin = round(sem_breakthrough_margin, 3) if has_proto else None
    cand.drivers = drivers[:5]
    cand.metrics = metrics[:5]
    cand.mechanism_hits = mech_hits[:5]
    cand.breakdown = {
        "semantic_breakthrough_depth": round(mech_pts, 1),
        "copy_link_empirical_density": round(evidence_pts, 1),
        "db_conviction": round(db_conv_pts, 1),
        "convergence": round(conv_pts, 1),
        "corpus_novelty": round(novelty_pts, 1),
        "source_asymmetry": round(asym_pts, 1),
        "freshness_decay": round(freshness_pts, 1),
        "wave_adjacency": round(wave_pts, 1),
        "pr_fluff_penalty": round(-fluff_penalty, 1),
        "routine_academic_penalty": round(-survey_penalty, 1),
    }


def _merit_key(cand: _FreshCandidate) -> tuple[float, float, float]:
    return (cand.quant_score, cand.item.relevance_score, -cand.age_hours)


def _score_all_candidates(
    candidates: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    same_story_thresh: float,
    proto_score_rows: list[tuple[float, float, float, float] | None] | None = None,
    **score_args: Any,
) -> None:
    """Score every candidate, then pay each confirmation once.

    Two outlets that confirm each other are one confirmation, so only the stronger item keeps the points.
    The other stays in the pool on its own merit: below the dedup cut-off it may be a distinct story.
    """

    def score(idx: int, credit_convergence: bool) -> None:
        _score_candidate(
            cand=candidates[idx],
            idx=idx,
            all_fresh=candidates,
            fresh_vs_fresh=fresh_vs_fresh,
            proto_scores=proto_score_rows[idx] if proto_score_rows is not None else None,
            credit_convergence=credit_convergence,
            **score_args,
        )

    for idx in range(len(candidates)):
        score(idx, credit_convergence=True)
    paid: list[int] = []
    confirmed = [i for i, c in enumerate(candidates) if c.convergence_count >= 2]
    for idx in sorted(confirmed, key=lambda i: _merit_key(candidates[i]), reverse=True):
        if any(float(fresh_vs_fresh[idx, j]) >= same_story_thresh for j in paid):
            score(idx, credit_convergence=False)
        else:
            paid.append(idx)


def _deduplicate_fresh_clusters(
    candidates: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    orig_indices: dict[str, int],
    is_dense: bool,
    dense_dup_thresh: float = DEFAULT_DENSE_DEDUP_THRESHOLD,
) -> list[_FreshCandidate]:
    """Keep only the highest-scoring representative from each near-duplicate fresh topic cluster."""
    dup_thresh = float(dense_dup_thresh) if is_dense else 0.45
    kept: list[_FreshCandidate] = []
    kept_indices: list[int] = []

    ordered = sorted(candidates, key=_merit_key, reverse=True)
    for cand in ordered:
        ci = orig_indices[cand.item.composite_id]
        if any(float(fresh_vs_fresh[ci, ki]) >= dup_thresh for ki in kept_indices):
            continue
        kept.append(cand)
        kept_indices.append(ci)
    return kept


def _compute_cohort_outlier_gate(
    deduped_all: list[_FreshCandidate],
    min_quant_score: float,
    cohort_z_min: float,
) -> float:
    """Compute robust median+MAD cohort z-scores across the FULL 72h fresh pool.

    Anchored on the full deduplicated 72h pool BEFORE filtering out cooldown or rejected
    items so the outlier bar never drifts downward as strong items exit the pool.
    """
    if not deduped_all:
        return float(min_quant_score)

    scores = [c.quant_score for c in deduped_all]
    med = _median(scores)
    mad = _median([abs(s - med) for s in scores])
    sigma = max(4.0, 1.4826 * mad)

    for cand in deduped_all:
        cand.cohort_z_score = round((cand.quant_score - med) / sigma, 2)

    if len(deduped_all) >= COHORT_OUTLIER_MIN_POOL and cohort_z_min > 0.0:
        cohort_floor = min(COHORT_FLOOR_CAP, med + float(cohort_z_min) * sigma)
        return round(max(float(min_quant_score), cohort_floor), 1)
    return round(float(min_quant_score), 1)


def _should_skip_previously_evaluated(cand: _FreshCandidate) -> bool:
    """Skip leftovers already rejected by the LLM unless material new evidence arrived."""
    prev = cand.prev_eval_record
    if not prev or prev.get("outcome") != "rejected":
        return False
    prev_conv = int(prev.get("convergence_count") or 1)
    prev_quant = float(prev.get("quant_score") or 0.0)
    if cand.convergence_count > prev_conv:
        return False
    if cand.quant_score >= prev_quant + REEVAL_QUANT_JUMP_DELTA:
        return False
    return True


def _build_merit_shortlist(candidates: list[_FreshCandidate], limit: int = 12) -> list[_FreshCandidate]:
    """Select the top distinct fresh technological developments strictly on merit (no artificial quotas)."""
    ordered = sorted(candidates, key=_merit_key, reverse=True)
    return ordered[:limit]


_DEFAULT_BUILD_MERIT_SHORTLIST = _build_merit_shortlist


def _build_diverse_merit_shortlist(
    candidates: list[_FreshCandidate],
    fresh_vs_fresh: np.ndarray,
    orig_indices: dict[str, int],
    is_dense: bool,
    dense_thresholds: _Track2BDenseThresholds | None = None,
    limit: int = 12,
    mmr_lambda: float = SHORTLIST_MMR_LAMBDA,
) -> list[_FreshCandidate]:
    """Select up to `limit` Stage 2 shortlist items via publisher-blind, model-calibrated semantic MMR.

    Slot #1 is always the highest-merit candidate overall. Subsequent slots lightly discount
    candidates that are semantically close (above the model's calibrated background) to items
    already in the shortlist, preventing a burst of near-redundant sub-topic papers from crowding
    out distinct breakthroughs in other verticals — with zero venue penalties or hard quotas.
    """
    ordered = sorted(candidates, key=_merit_key, reverse=True)
    if len(ordered) <= limit or limit <= 1:
        return ordered[: max(0, int(limit))]

    lam = max(0.50, min(1.0, float(mmr_lambda)))
    if is_dense:
        red_lo = dense_thresholds.novelty_low if dense_thresholds is not None else DEFAULT_DENSE_NOVELTY_LOW
        red_hi = dense_thresholds.dedup if dense_thresholds is not None else DEFAULT_DENSE_DEDUP_THRESHOLD
    else:
        red_lo = 0.05
        red_hi = 0.45

    selected: list[_FreshCandidate] = [ordered[0]]
    selected_idx = [orig_indices[ordered[0].item.composite_id]]
    remaining = ordered[1:]
    max_red: list[float] = [
        _ramp(float(fresh_vs_fresh[orig_indices[c.item.composite_id], selected_idx[0]]), red_lo, red_hi)
        for c in remaining
    ]

    while remaining and len(selected) < limit:
        best_pos = max(
            range(len(remaining)),
            key=lambda pos: (
                lam * (remaining[pos].quant_score / 100.0) - (1.0 - lam) * max_red[pos],
                _merit_key(remaining[pos]),
            ),
        )
        chosen = remaining.pop(best_pos)
        max_red.pop(best_pos)
        chosen_orig = orig_indices[chosen.item.composite_id]
        selected.append(chosen)
        selected_idx.append(chosen_orig)
        if remaining and len(selected) < limit:
            for pos, cand in enumerate(remaining):
                ci = orig_indices[cand.item.composite_id]
                r = _ramp(float(fresh_vs_fresh[ci, chosen_orig]), red_lo, red_hi)
                if r > max_red[pos]:
                    max_red[pos] = r

    return selected


def select_previral_standalone_picks(
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    llm_client: DualLLMClient | None = None,
    lookback_hours: int = 72,
    min_relevance: float = 7.0,
    max_picks: int = 3,
    external_trends: list[ExternalTrendCluster] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    state_store: StateStore | None = None,
    cooldown_hours: int = 72,
    min_quant_score: float = 48.0,
    min_llm_score: float = 72.0,
    min_blended_score: float = 65.0,
    cohort_z_min: float = 1.0,
    dense_convergence_threshold: float | None = None,
    llm_blend_weight: float | None = None,
    daily_pacing_target: int | None = None,
    shortlist_size: int = 12,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Track 2B: Surface ONLY genuine outlier fresh (<=72h) tech breakthroughs primed for X.

    Silence-by-default: returns 0 items on quiet cycles rather than padding to `max_picks`.
    """
    if not db_items or max_picks <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded = exclude_urls or set()
    excluded_keys = {_url_dedup_key(u) for u in excluded if u}
    cooldown_cutoff = now - timedelta(hours=max(0, int(cooldown_hours)))

    if dense_convergence_threshold is None:
        try:
            base_dense_conv = float(
                os.getenv(
                    "PREVIRAL_DENSE_CONVERGENCE_THRESHOLD",
                    str(DEFAULT_DENSE_CONVERGENCE_THRESHOLD),
                )
            )
        except ValueError:
            base_dense_conv = DEFAULT_DENSE_CONVERGENCE_THRESHOLD
    else:
        base_dense_conv = float(dense_convergence_threshold)

    if llm_blend_weight is None:
        raw_bw = os.getenv("PREVIRAL_LLM_BLEND_WEIGHT", "").strip()
        if raw_bw:
            try:
                eff_llm_weight = float(raw_bw)
            except ValueError:
                eff_llm_weight = DEFAULT_LLM_BLEND_WEIGHT
        else:
            eff_llm_weight = DEFAULT_LLM_BLEND_WEIGHT
    else:
        eff_llm_weight = float(llm_blend_weight)
    eff_llm_weight = max(0.50, min(1.0, eff_llm_weight))

    if daily_pacing_target is None:
        raw_pt = os.getenv("PREVIRAL_DAILY_PACING_TARGET", "").strip()
        if raw_pt:
            try:
                eff_pacing_target = max(0, int(raw_pt))
            except ValueError:
                eff_pacing_target = 0
        else:
            eff_pacing_target = 0
    else:
        eff_pacing_target = max(0, int(daily_pacing_target))

    history = (
        state_store.get_previral_history(
            lookback_hours=max(168, int(lookback_hours) * 2),
            now_utc=now,
        )
        if state_store is not None
        else {}
    )
    history_by_key: dict[str, dict[str, Any]] = {}
    active_surfaced_records: list[dict[str, Any]] = []
    for h_url, h_rec in history.items():
        hk = str(h_rec.get("dedup_key") or "").strip() or _url_dedup_key(h_url)
        if hk and hk not in history_by_key:
            history_by_key[hk] = h_rec
        if cooldown_hours > 0:
            last_dt = parse_timestamp_utc(h_rec.get("last_surfaced_at_utc"))
            if last_dt is not None and last_dt >= cooldown_cutoff:
                mtxt = str(h_rec.get("match_text") or h_rec.get("title") or "").strip()
                if mtxt:
                    active_surfaced_records.append(
                        {
                            "match_text": mtxt,
                            "title": str(h_rec.get("title") or mtxt),
                            "convergence_count": int(h_rec.get("convergence_count") or 1),
                        }
                    )

    prev_evaluations = (
        state_store.get_previral_evaluations(
            lookback_hours=max(24, int(lookback_hours)),
            now_utc=now,
        )
        if state_store is not None
        else {}
    )

    fresh_by_key: dict[str, _FreshCandidate] = {}
    raw_archive_items: list[tuple[datetime, BotDBItem]] = []
    rejected_stale = 0
    rejected_unparseable = 0
    rejected_future = 0
    rejected_automated_tag = 0
    rejected_already_on_x = 0

    for item in db_items:
        if not item.url:
            continue

        if _is_automated_release_tag_url(item.url):
            rejected_automated_tag += 1
            continue
        if _is_already_on_x_url(item.url):
            rejected_already_on_x += 1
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
            elif reason in {"future_published_at", "future_created_at"}:
                rejected_future += 1
            else:
                rejected_stale += 1
                # Valid older DB items serve as the balanced multi-bot archive baseline for novelty
                if eff_dt is not None:
                    raw_archive_items.append((eff_dt, item))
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
            dedup_key=dedup_key,
            effective_dt=eff_dt,
            age_hours=age_h,
            surface_count=surface_count,
            in_cooldown=in_cooldown,
            prev_eval_record=prev_evaluations.get(dedup_key),
        )
        prev = fresh_by_key.get(dedup_key)
        if prev is None or (item.relevance_score, -age_h) > (prev.item.relevance_score, -prev.age_hours):
            fresh_by_key[dedup_key] = cand

    fresh_candidates = list(fresh_by_key.values())
    archive_items = _select_balanced_archive_items(raw_archive_items, max_items=MAX_ARCHIVE_NOVELTY_ITEMS)

    if (
        rejected_unparseable
        or rejected_stale
        or rejected_future
        or rejected_automated_tag
        or rejected_already_on_x
    ):
        log.info(
            "Track 2B strict %dh gate: %d fresh candidate(s), %d rejected stale, "
            "%d rejected future-dated, %d rejected unparseable/missing date, "
            "%d automated CI/build tags, %d already-on-X URLs (archive=%d).",
            lookback_hours,
            len(fresh_candidates),
            rejected_stale,
            rejected_future,
            rejected_unparseable,
            rejected_automated_tag,
            rejected_already_on_x,
            len(archive_items),
        )

    if not fresh_candidates:
        return []

    # Compute similarity matrices (convergence, archive novelty, topic cooldown, external wave)
    fresh_texts = [c.item.match_text() or c.item.url or "untitled" for c in fresh_candidates]
    archive_texts = [it.match_text() or it.url or "untitled" for it in archive_items]
    surfaced_texts = [r["match_text"] for r in active_surfaced_records]
    (
        fresh_vs_fresh,
        fresh_vs_arch,
        fresh_vs_surf,
        fresh_vs_ext,
        is_dense,
        dense_backend,
        dense_dims,
    ) = _compute_similarity_blocks(
        fresh_texts=fresh_texts,
        archive_texts=archive_texts,
        surfaced_texts=surfaced_texts,
        external_trends=external_trends,
        embedding_engine=embedding_engine,
    )

    dense_thresholds: _Track2BDenseThresholds | None = None
    if is_dense:
        dense_thresholds = _resolve_track2b_dense_thresholds(
            base_conv_threshold=base_dense_conv,
            state_store=state_store,
            model_id=dense_backend,
            dimensions=dense_dims,
            fresh_vs_fresh=fresh_vs_fresh,
        )
        log.info(
            "Track 2B dense thresholds [%s @ %dd | %s]: conv=%.3f dedup=%.3f "
            "topic_cd=%.3f novelty=[%.3f, %.3f] ext_sat=(%.3f/%.3f).",
            dense_backend,
            dense_dims,
            dense_thresholds.source,
            dense_thresholds.convergence,
            dense_thresholds.dedup,
            dense_thresholds.topic_cooldown,
            dense_thresholds.novelty_low,
            dense_thresholds.novelty_high,
            dense_thresholds.ext_sat_soft,
            dense_thresholds.ext_sat_hard,
        )

    # Dense contrastive semantic quality projection (breakthrough vs. PR fluff / routine surveys)
    proto_score_rows = _compute_semantic_quality_scores(
        fresh_candidates=fresh_candidates,
        embedding_engine=embedding_engine,
    )
    margin_scale = _compute_semantic_margin_scale(proto_score_rows)

    orig_indices = {c.item.composite_id: i for i, c in enumerate(fresh_candidates)}
    same_story_thresh = dense_thresholds.convergence if dense_thresholds is not None else SPARSE_CONVERGENCE_THRESHOLD
    _score_all_candidates(
        fresh_candidates,
        fresh_vs_fresh,
        same_story_thresh,
        fresh_vs_arch=fresh_vs_arch,
        fresh_vs_ext=fresh_vs_ext,
        external_trends=external_trends,
        is_dense=is_dense,
        proto_score_rows=proto_score_rows,
        margin_scale=margin_scale,
        dense_thresholds=dense_thresholds,
    )

    # Topic-level cooldown suppression against recently surfaced picks (unless convergence grew)
    if fresh_vs_surf is not None and fresh_vs_surf.shape[1] > 0:
        topic_cd_thresh = (
            dense_thresholds.topic_cooldown
            if (is_dense and dense_thresholds is not None)
            else (DEFAULT_DENSE_TOPIC_COOLDOWN_THRESHOLD if is_dense else 0.48)
        )
        for idx, cand in enumerate(fresh_candidates):
            if cand.in_cooldown:
                continue
            for s_idx, s_rec in enumerate(active_surfaced_records):
                if float(fresh_vs_surf[idx, s_idx]) >= topic_cd_thresh:
                    if cand.convergence_count <= int(s_rec["convergence_count"]):
                        cand.in_cooldown = True
                    break

    # Deduplicate near-identical fresh items across feeds/bots so picks stay distinct
    deduped = _deduplicate_fresh_clusters(
        candidates=fresh_candidates,
        fresh_vs_fresh=fresh_vs_fresh,
        orig_indices=orig_indices,
        is_dense=is_dense,
        dense_dup_thresh=(
            dense_thresholds.dedup
            if dense_thresholds is not None
            else DEFAULT_DENSE_DEDUP_THRESHOLD
        ),
    )

    # Fixed-reference 72h statistical outlier floor (computed BEFORE removing cooldown/rejected items)
    effective_quant_floor = _compute_cohort_outlier_gate(
        deduped_all=deduped,
        min_quant_score=min_quant_score,
        cohort_z_min=cohort_z_min,
    )

    # Strictly unseen, non-saturated, non-previously-rejected candidates clearing the outlier gate.
    # NEVER backfill from cooldown_pool just to fill max_picks.
    qualifying_pool: list[_FreshCandidate] = []
    skipped_cooldown = 0
    skipped_saturated = 0
    skipped_prev_eval = 0
    skipped_below_floor = 0

    for cand in deduped:
        if cand.in_cooldown:
            skipped_cooldown += 1
            continue
        if cand.is_externally_saturated:
            skipped_saturated += 1
            continue
        if _should_skip_previously_evaluated(cand):
            skipped_prev_eval += 1
            continue
        if cand.quant_score < effective_quant_floor:
            skipped_below_floor += 1
            continue
        qualifying_pool.append(cand)

    if not qualifying_pool:
        log.info(
            "Track 2B silent cycle: 0/%d fresh topics cleared gates (floor=%.1f; cooldown=%d, saturated=%d, prev_rejected=%d, below_floor=%d).",
            len(deduped),
            effective_quant_floor,
            skipped_cooldown,
            skipped_saturated,
            skipped_prev_eval,
            skipped_below_floor,
        )
        return []

    eff_min_llm = base_min_llm = round(float(min_llm_score), 1)
    eff_min_blended = base_min_blended = round(float(min_blended_score), 1)
    eff_fallback_quant = round(float(effective_quant_floor), 1)

    # Optional rolling 24h pacing (off unless `PREVIRAL_DAILY_PACING_TARGET` > 0): raises the Stage 2 bars
    # after many picks. The LLM still judges by the normal bar, so items that miss only the raised one are
    # held back for a later cycle instead of being remembered as rejected.
    if state_store is not None and eff_pacing_target > 0 and hasattr(state_store, "count_recent_previral_picks"):
        recent_24h = state_store.count_recent_previral_picks(hours=24, now_utc=now)
        if recent_24h >= eff_pacing_target:
            pacing_bump = min(8.0, 2.0 * float(recent_24h - eff_pacing_target + 1))
            eff_min_llm = min(92.0, round(eff_min_llm + pacing_bump, 1))
            eff_min_blended = min(88.0, round(eff_min_blended + pacing_bump, 1))
            log.info(
                "Track 2B rolling 24h pacing active (%d/%d picks in 24h): raising bars by +%.1f "
                "-> min_llm=%.1f, min_blended=%.1f.",
                recent_24h,
                eff_pacing_target,
                pacing_bump,
                eff_min_llm,
                eff_min_blended,
            )

    if _build_merit_shortlist is _DEFAULT_BUILD_MERIT_SHORTLIST and len(qualifying_pool) > shortlist_size:
        shortlist = _build_diverse_merit_shortlist(
            qualifying_pool,
            fresh_vs_fresh=fresh_vs_fresh,
            orig_indices=orig_indices,
            is_dense=is_dense,
            dense_thresholds=dense_thresholds,
            limit=shortlist_size,
        )
    else:
        shortlist = _build_merit_shortlist(qualifying_pool, limit=shortlist_size)
    by_cid = {c.item.composite_id: c for c in shortlist}
    shortlist_items = [c.item for c in shortlist]
    candidate_context: dict[str, dict[str, Any]] = {
        c.item.composite_id: {
            "age_hours": c.age_hours,
            "quant_previral_score": c.quant_score,
            "cohort_z_score": c.cohort_z_score,
            "semantic_breakthrough_margin": c.semantic_breakthrough_margin,
            "convergence_count": c.convergence_count,
            "corpus_novelty_pct": int(round(c.corpus_novelty * 100)),
            "adjacent_external_trend": c.adjacent_trend_label,
        }
        for c in shortlist
    }

    picks: list[PreViralPick] = []
    use_llm = llm_client is not None and llm_client.has_available_provider()
    llm_succeeded = False

    if use_llm and llm_client is not None:
        llm_picks, llm_succeeded = llm_client.score_previral_db_items_with_status(
            shortlist_items,
            max_picks=max_picks,
            candidate_context=candidate_context,
            min_llm_score=base_min_llm,
        )
        if llm_succeeded:
            accepted_cids: set[str] = set()
            held_cids: set[str] = set()
            rejected_eval_records: list[dict[str, Any]] = []

            for lp in llm_picks:
                cand = by_cid.get(lp["composite_id"])
                if cand is None:
                    continue
                it = cand.item
                llm_score = float(lp["x_virality_score"])
                blended = round(
                    eff_llm_weight * llm_score + (1.0 - eff_llm_weight) * cand.quant_score,
                    1,
                )
                if llm_score < base_min_llm or blended < base_min_blended:
                    rejected_eval_records.append(
                        {
                            "dedup_key": cand.dedup_key,
                            "url": it.url,
                            "outcome": "rejected",
                            "quant_score": cand.quant_score,
                            "convergence_count": cand.convergence_count,
                        }
                    )
                    continue
                if llm_score < eff_min_llm or blended < eff_min_blended:
                    held_cids.add(it.composite_id)
                    continue

                accepted_cids.add(it.composite_id)
                merged_drivers = list(
                    dict.fromkeys(
                        [str(d).strip() for d in (lp.get("virality_drivers") or []) if str(d).strip()]
                        + cand.drivers
                    )
                )[:6]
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
                        convergence_count=cand.convergence_count,
                        corpus_novelty=cand.corpus_novelty,
                        adjacent_external_trend=cand.adjacent_trend_label,
                        x_signal_breakdown=cand.breakdown,
                        cohort_z_score=cand.cohort_z_score,
                        selection_threshold_used=eff_min_blended,
                        semantic_breakthrough_margin=cand.semantic_breakthrough_margin,
                    )
                )

            picks.sort(key=lambda p: (p.blended_previral_score, p.x_virality_score), reverse=True)
            picks = picks[:max_picks]

            # If the LLM had open slots (returned fewer than max_picks), every unpicked shortlist
            # item was intentionally rejected — persist rejection memory so cycles stop re-testing them.
            if len(llm_picks) < max_picks:
                for cand in shortlist:
                    if cand.item.composite_id not in accepted_cids | held_cids:
                        rejected_eval_records.append(
                            {
                                "dedup_key": cand.dedup_key,
                                "url": cand.item.url,
                                "outcome": "rejected",
                                "quant_score": cand.quant_score,
                                "convergence_count": cand.convergence_count,
                            }
                        )

            if state_store is not None and rejected_eval_records:
                state_store.record_previral_evaluations(
                    rejected_eval_records,
                    evaluated_at_utc=now.isoformat(),
                )

            if not picks:
                log.info(
                    "Track 2B LLM silence: 0/%d shortlisted candidate(s) cleared conviction bars "
                    "(min_llm=%.1f, min_blended=%.1f, llm_weight=%.2f).",
                    len(shortlist),
                    eff_min_llm,
                    eff_min_blended,
                    eff_llm_weight,
                )

    # Deterministic fallback runs STRICTLY when LLM is disabled or errored — NEVER to override LLM silence.
    if not use_llm or not llm_succeeded:
        for cand in shortlist[:max_picks]:
            if cand.quant_score < eff_fallback_quant:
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
                    convergence_count=cand.convergence_count,
                    corpus_novelty=cand.corpus_novelty,
                    adjacent_external_trend=cand.adjacent_trend_label,
                    x_signal_breakdown=cand.breakdown,
                    cohort_z_score=cand.cohort_z_score,
                    selection_threshold_used=eff_fallback_quant,
                    semantic_breakthrough_margin=cand.semantic_breakthrough_margin,
                )
            )

    result_dicts = [p.to_dict() for p in picks]
    if state_store is not None and result_dicts:
        persist_rows = []
        for p_dict in result_dicts:
            cand_obj = by_cid.get(str(p_dict.get("composite_id") or ""))
            row = dict(p_dict)
            if cand_obj is not None:
                row["match_text"] = cand_obj.item.match_text()
                row["dedup_key"] = cand_obj.dedup_key
            persist_rows.append(row)
        state_store.record_previral_picks(persist_rows, surfaced_at_utc=now.isoformat())

    return result_dicts
