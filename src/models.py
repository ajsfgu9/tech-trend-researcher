"""Core typed data models for Tech Trend Researcher."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.security_utils import strip_html

# Causal propagation layer mapping for Output 1 external platforms:
# - L1 (Artifact Ignition): freshly shipped models, Spaces, infra releases, new repos, and research papers
# - L2 (Builder & Curated Social): engineer/researcher discussions on HN, Lobste.rs, Bluesky, Mastodon
# - L3 (Media, Market & Real-Money Shocks): Techmeme clusters, ticker anomalies, Polymarket odds shocks
PLATFORM_CAUSAL_LAYER: dict[str, str] = {
    "hf_trending_models": "L1",
    "hf_trending_spaces": "L1",
    "hf_daily_papers": "L1",
    "github": "L1",
    "github_releases": "L1",
    "hacker_news": "L2",
    "lobsters": "L2",
    "bluesky": "L2",
    "mastodon": "L2",
    "techmeme": "L3",
    "market_anomaly": "L3",
    "polymarket": "L3",
    "x_twitter": "L3",
    "reddit": "L3",
}


def get_platform_causal_layer(platform: str) -> str:
    """Return canonical causal propagation layer (`L1` | `L2` | `L3`) for an external platform."""
    return PLATFORM_CAUSAL_LAYER.get((platform or "").strip().lower(), "L2")


# What feeds put in front of the text: tags and bylines, or the counters Hacker News shows. A story stored minutes after
# it was posted always has 1 point, so these counters say nothing about it.
_FEED_PREFIX_RE = re.compile(
    r"(?:Tags:[^|]*\|\s*)?(?:Author:[^|]*\|\s*)?Summary:\s*"
    r"|\w+ Hacker News story\. Points: \d+\. Comments: \d+\.(?:\s*Text:\s*)?"
    r"|(?:Author:(?:[^.]|(?<=\b[A-Z])\.)*\.\s+)?(?:Tags:(?:[^.]|(?<=\b[A-Z])\.|\.(?=\w))*\.\s+)?"
)
_BARE_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)


@dataclass(frozen=True)
class SourceDBConfig:
    """Configuration pointing to one upstream intelligence bot SQLite database."""

    name: str
    db_path: str


@dataclass
class BotDBItem:
    """Normalized LLM-classified record loaded from any of the 3 upstream bot databases."""

    bot_name: str
    item_id: int
    composite_id: str
    url: str
    title: str
    source: str
    source_type: str
    published_at: str
    domain: str
    bottleneck_addressed: str
    specific_tech: str
    relevance_score: float
    why_it_matters: str
    thesis: str
    raw_summary: str
    created_at: str = ""

    def summary_text(self) -> str:
        """The source's own words, without HTML and feed boilerplate; empty when the feed delivered only a link."""
        text = strip_html(self.raw_summary).strip()
        for _ in range(3):
            m = _FEED_PREFIX_RE.match(text)
            if m is None or m.end() == 0:
                break
            text = text[m.end() :].strip()
        if text.lower() in {"comments", "comment", "n/a", "none", "-"} or _BARE_URL_ONLY_RE.fullmatch(text):
            return ""
        return text

    def semantic_text(self) -> str:
        parts = [
            self.title,
            self.domain,
            self.bottleneck_addressed,
            self.specific_tech,
            self.why_it_matters,
            self.thesis,
            self.raw_summary[:500],
        ]
        return " ".join(p.strip() for p in parts if p and p.strip())

    def match_text(self) -> str:
        """Compact entity/technology representation for cross-source similarity matching.

        Omits verbose editorial thesis/summary boilerplate so dense vectors and
        lexical overlap stay anchored on concrete entities, technologies, and bottlenecks.
        A title that is only a version number (`v1.108.34`) says nothing, and the topic labels alone would fit
        any broad trend, so the note on what changed is added.
        """
        parts = [
            self.title,
            self.specific_tech,
            self.why_it_matters if not re.search(r"[^\W\d_]{4}", self.title or "") else "",
            self.bottleneck_addressed,
            self.domain,
        ]
        return " ".join(p.strip() for p in parts if p and p.strip())


@dataclass
class ExternalSignal:
    """Single item collected strictly from an external live developer/social/market platform."""

    signal_id: str
    platform: str
    source_name: str
    url: str
    title: str
    summary: str
    published_at_utc: str
    fetched_at_utc: str
    score: float = 0.0
    comments: float = 0.0
    shares: float = 0.0
    tags: list[str] = field(default_factory=list)
    age_hours: float = 1.0
    engagement_total: float = 0.0
    engagement_rate_per_hour: float = 0.0
    delta_engagement: float = 0.0
    delta_rate_per_hour: float | None = None
    velocity_z_score: float | None = None
    has_historical_baseline: bool = False

    def semantic_text(self) -> str:
        tags_str = " ".join(self.tags)
        return f"{self.title} {tags_str} {self.summary[:500]}".strip()

    def match_text(self) -> str:
        tags_str = " ".join(self.tags)
        return f"{self.title} {tags_str} {self.summary[:220]}".strip()


@dataclass
class CollectorStatus:
    """Observability record for each external source collector."""

    collector: str
    enabled: bool
    status: str  # ok | error | skipped_no_credentials | disabled
    items_collected: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExternalTrendCluster:
    """Dynamically clustered external trend built strictly from live external signals."""

    cluster_id: str
    label: str
    signals: list[ExternalSignal] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    total_engagement: float = 0.0
    max_engagement_rate_per_hour: float = 0.0
    max_delta_rate_per_hour: float | None = None
    avg_velocity_z: float | None = None
    has_historical_baseline: bool = False
    evidence_confidence: float = 1.0
    effective_evidence_count: float = 1.0
    causal_layers: list[str] = field(default_factory=list)
    propagation_stage: str = ""
    trend_score: float = 0.0
    top_terms: list[str] = field(default_factory=list)
    similarity_backend: str = "tfidf_bm25"
    llm_analysis: dict[str, Any] = field(default_factory=dict)
    centroid_embedding: list[float] | None = field(default=None, repr=False)
    centroid_backend: str = ""

    def semantic_text(self) -> str:
        parts = [self.label] + [s.semantic_text() for s in self.signals[:6]]
        return " ".join(p for p in parts if p)

    def match_text(self) -> str:
        """Compact cluster text focused on titles, tags, and top distinctive terms."""
        parts = [self.label]
        if self.top_terms:
            parts.append(" ".join(self.top_terms))
        parts.extend(s.match_text() for s in self.signals[:5])
        return " ".join(p for p in parts if p)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "trend_score": round(self.trend_score, 2),
            "evidence_confidence": round(self.evidence_confidence, 3),
            "effective_evidence_count": round(self.effective_evidence_count, 2),
            "causal_layers": self.causal_layers,
            "propagation_stage": self.propagation_stage,
            "signal_count": len(self.signals),
            "platforms": self.platforms,
            "cross_platform_count": len(self.platforms),
            "total_engagement": round(self.total_engagement, 1),
            "max_engagement_rate_per_hour": round(self.max_engagement_rate_per_hour, 2),
            "max_delta_rate_per_hour": (
                round(self.max_delta_rate_per_hour, 2)
                if self.max_delta_rate_per_hour is not None
                else None
            ),
            "avg_velocity_z": (
                round(self.avg_velocity_z, 2)
                if self.avg_velocity_z is not None
                else None
            ),
            "has_historical_baseline": self.has_historical_baseline,
            "similarity_backend": self.similarity_backend,
            "top_terms": self.top_terms,
            "llm_analysis": self.llm_analysis,
            "sources": [
                {
                    "platform": s.platform,
                    "source_name": s.source_name,
                    "title": s.title,
                    "url": s.url,
                    "published_at_utc": s.published_at_utc,
                    "score": s.score,
                    "comments": s.comments,
                    "engagement_rate_per_hour": round(s.engagement_rate_per_hour, 2),
                }
                for s in self.signals[:8]
            ],
        }


@dataclass
class MarketCatalyst:
    """Layer L3 real-money market anomaly (bellwether ticker move or Polymarket odds shock)."""

    catalyst_id: str
    catalyst_type: str  # ticker_anomaly | polymarket_shock
    platform: str  # market_anomaly | polymarket
    label: str
    url: str
    observed_at_utc: str
    ticker: str = ""
    company_name: str = ""
    entity_aliases: list[str] = field(default_factory=list)
    domain_keywords: list[str] = field(default_factory=list)
    pct_change: float | None = None
    return_z_score: float | None = None
    rel_volume: float | None = None
    prob_now: float | None = None
    prob_delta_24h: float | None = None
    volume_24h_usd: float | None = None
    catalyst_strength: float = 0.0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CatalystContextMatch:
    """Reverse entity-retrieved bot DB record providing technical context for an L3 market catalyst."""

    catalyst_id: str
    catalyst_type: str
    catalyst_label: str
    catalyst_url: str
    catalyst_metric: str
    catalyst_strength: float
    bot_name: str
    db_item_id: int
    composite_id: str
    title: str
    url: str
    source: str
    domain: str
    published_at: str
    published_age_hours: float | None
    db_relevance_score: float
    specific_tech: str
    bottleneck_addressed: str
    why_it_matters: str
    matched_entities: list[str]
    semantic_similarity: float
    context_score: float
    llm_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpecialistConvergenceCluster:
    """Isolated cross-bot specialist convergence cluster (>=2 independent venues within 48h)."""

    cluster_id: str
    label: str
    convergence_score: float
    independent_publishers: int
    publishers: list[str]
    bots: list[str]
    item_count: int
    max_relevance_score: float
    avg_relevance_score: float
    newest_age_hours: float
    already_in_output1: bool
    matched_external_trend: str
    lead_url: str
    lead_bot_name: str
    lead_item_id: int
    lead_why_it_matters: str
    top_terms: list[str] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DBViralMatch:
    """Track 2A: Verified direct or adjacent match connecting a bot DB item to a live external trend."""

    bot_name: str
    db_item_id: int
    composite_id: str
    title: str
    url: str
    source: str
    domain: str
    published_at: str
    db_relevance_score: float
    bottleneck_addressed: str
    specific_tech: str
    why_it_matters: str
    thesis: str
    matched_cluster_id: str
    matched_trend_label: str
    matched_platforms: list[str]
    matched_trend_score: float
    combined_match_score: float
    semantic_similarity: float
    lexical_overlap: float
    similarity_backend: str
    shared_terms: list[str]
    match_utility_score: float = 0.0
    information_gain: float = 1.0
    corroboration_type: str = "cross_source"  # cross_source | same_platform_related | paper_mirror | self_echo
    match_type: str = "direct"  # direct | adjacent
    llm_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreViralPick:
    """Track 2B: Fresh high-conviction bot DB item scored strictly on technological breakthrough merit."""

    bot_name: str
    db_item_id: int
    composite_id: str
    title: str
    url: str
    source: str
    domain: str
    published_at: str
    db_relevance_score: float
    specific_tech: str
    bottleneck_addressed: str
    x_virality_score: float
    why_it_matters: str = ""
    virality_drivers: list[str] = field(default_factory=list)
    scoring_mode: str = "deterministic"  # llm | deterministic
    published_age_hours: float | None = None
    quant_previral_score: float = 0.0
    blended_previral_score: float = 0.0
    convergence_count: int = 1
    corpus_novelty: float = 1.0
    adjacent_external_trend: str = ""
    x_signal_breakdown: dict[str, float] = field(default_factory=dict)
    cohort_z_score: float | None = None
    selection_threshold_used: float | None = None
    semantic_breakthrough_margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
