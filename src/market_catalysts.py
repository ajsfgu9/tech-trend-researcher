"""Phase 2 Layer L3 Dynamic Market-Wide Valuation Shock & Polymarket Catalyst Engine.

Zero extra pip dependencies (pure `requests` + stdlib + `numpy` — safe for 1 vCPU / 1 GB VPS)
and strictly external (zero circular leakage from upstream bot SQLite databases):

1. Dynamic Market-Wide Equity Valuation-Shock Detector (`collect_market_ticker_anomalies`):
   - Discovers movers dynamically across the ENTIRE equity market via Yahoo Finance public
     screeners (`day_gainers`, `day_losers`, `most_actives`, `growth_technology_stocks`) and
     trending tickers (`v1/finance/trending/US`) instead of relying on a hardcoded 24-stock
     watchlist (while optionally merging user-pinned `MARKET_TICKERS`, e.g. non-US symbols).
   - Pre-filters confirmed non-tech screener movers (restaurants, retail, banks, REITs, etc.)
     at discovery time and prioritizes confirmed tech/deep-tech equities ahead of unclassified
     trending symbols so the chart-check budget is never burned on non-tech noise.
   - Automatically merges `FALLBACK_BELLWETHER_TICKERS` whenever ALL predefined Yahoo screeners
     fail (e.g. HTTP 401/403 auth block), even if `trending/US` still returned retail tickers.
   - Enforces an institutional market-cap floor (`MARKET_MIN_MARKET_CAP`, default $1B), a
     price/liquidity guard (`>= $5`, `>= $5M` median daily dollar volume when marketCap is
     absent on `trending/US`), and `quoteType == "EQUITY"` to block penny stocks, ETFs, and
     warrants.
   - Fetches sector benchmarks (`QQQ` broad tech, `SMH` semiconductors) once per cycle,
     short-circuits cleanly on weekends/holidays when US bars are stale, computes beta-adjusted
     idiosyncratic excess return (`stock_pct - bench_pct`) + trailing 20-day excess-return
     z-score (strictly excluding the latest bar from its own baseline), and normalizes intraday
     partial-day `rel_vol` against a U-curve session volume-progress floor (`[0.20, 1.00]`) so
     early-session institutional shocks are neither suppressed nor inflated by opening auctions.
   - Enriches confirmed movers via Yahoo Finance `v1/finance/search` (company metadata,
     sector/industry, and live news headlines), dynamically filters to AI/semiconductor/
     hardware/photonics/power/robotics/quantum/space/biotech equities, derives safe entity
     aliases (never falling back to ambiguous/short ticker tokens like `ai`, `on`, `be`, or
     `block`), and puts live headlines FIRST in `ExternalSignal.summary` so `summary[:220]` in
     Output 1 `match_text()` clusters valuation shocks directly with HN, GitHub, and Techmeme.
2. Polymarket Tech/AI Odds-Shock Detector (`collect_polymarket_shocks`):
   - Queries Polymarket public Gamma `/events` endpoint (`https://gamma-api.polymarket.com/events`)
     using targeted tag-filtered lanes (`POLYMARKET_TAG_SLUGS`, default `tech,ai,science`) plus
     a global `/events` sweep (1 event per sports game instead of 5–10 sub-markets), avoiding
     sports sub-market pagination bloat so $15k–$80k AI/chip contracts are never pushed past the
     pagination window on busy sports days.
   - Unpacks nested open sub-markets (`closed=false`, `active=true`, `archived=false`), skips
     sports/crypto-price tagged events early, filters strictly to AI, semiconductors, space,
     energy, robotics, quantum, and biotech contracts, fires ONLY on genuine 24h odds repricing
     shocks (|prob_delta_24h| >= 8pp AND volume24hr >= $15k), deduplicates per sub-market
     slug/id, and leads `ExternalSignal.summary` with the market description before repricing
     stats so `summary[:220]` preserves semantic text.
3. Entity-Catalyst Reverse Retrieval (`retrieve_catalyst_db_context`):
   - Matches active L3 market/Polymarket shocks against fresh high-conviction DB research
     (default <=72h for daily equity shocks with 24h recency half-life; <=168h for Polymarket),
     using context-aware entity boundaries, cache-stable semantic embedding queries, SQLite
     `StateStore` cooldown persistence, and a dedicated catalyst-causality LLM verifier that
     inspects live Yahoo headlines / Polymarket resolution context before approving.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests

from src.external_collectors import canonicalize_url
from src.models import (
    BotDBItem,
    CatalystContextMatch,
    CollectorStatus,
    ExternalSignal,
    ExternalTrendCluster,
    MarketCatalyst,
)
from src.security_utils import is_safe_http_url, redact_secrets, validate_ticker_symbol
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import _artifact_key

log = logging.getLogger(__name__)

# Browser-like UA used on dedicated no-429-retry Yahoo Finance session to avoid instant bot-UA blocks
YAHOO_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# No hardcoded watchlist by default: market-wide dynamic discovery runs automatically.
# Callers or users may still pass optional extra pinned tickers (e.g. non-US `2330.TW,6857.T`).
DEFAULT_MARKET_TICKERS: tuple[str, ...] = ()

# Public Yahoo Finance predefined screeners used for market-wide mover discovery
DEFAULT_YAHOO_SCREENERS: tuple[str, ...] = (
    "day_gainers",
    "day_losers",
    "most_actives",
    "growth_technology_stocks",
)

# Safety-net fallback bellwethers merged ONLY when ALL Yahoo screener endpoints fail
# (e.g. HTTP 401/403 crumb/auth block or network outage) and no custom pinned tickers are set.
FALLBACK_BELLWETHER_TICKERS: tuple[str, ...] = (
    "NVDA",
    "TSM",
    "ASML",
    "MU",
    "AVGO",
    "AMD",
    "INTC",
    "ARM",
    "ALAB",
    "COHR",
    "VRT",
    "BE",
    "GOOG",
    "MSFT",
    "META",
    "RKLB",
)

# Optional technical product-alias enrichment for well-known tickers (NOT a discovery filter:
# any dynamically discovered public company derives aliases automatically from its Yahoo name
# and industry, and gets extra product codenames here when available).
TICKER_ENTITY_PROFILES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "NVDA": ("NVIDIA", ("nvidia", "blackwell", "rubin", "cuda", "nvlink", "gb200", "gb300"), ("gpu", "accelerator", "inference", "packaging")),
    "TSM": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
    "ASML": ("ASML", ("asml", "high-na", "euv", "exe:5000", "exe:5200"), ("lithography", "pellicle", "wafer", "scanner")),
    "MU": ("Micron", ("micron", "hbm4", "hbm3e"), ("hbm", "dram", "memory", "bandwidth")),
    "AVGO": ("Broadcom", ("broadcom", "tomahawk", "xpu"), ("asic", "custom silicon", "networking", "co-packaged optics")),
    "AMD": ("AMD", ("amd", "mi350", "mi355", "mi400", "rocm", "epyc"), ("gpu", "accelerator", "inference", "cpu")),
    "INTC": ("Intel", ("intel", "intel 18a", "intel 14a", "panther lake", "clearwater forest"), ("foundry", "backside power", "packaging", "foveros")),
    "ARM": ("Arm Holdings", ("arm holdings", "arm neoverse", "arm cortex", "arm64", "armv9"), ("cpu", "isa", "silicon", "server")),
    "ALAB": ("Astera Labs", ("astera", "astera labs", "scorpio", "aries"), ("retimer", "pcie", "ualink", "interconnect")),
    "CRDO": ("Credo Technology", ("credo", "credo technology", "hiwire"), ("aec", "serdes", "interconnect", "networking")),
    "COHR": ("Coherent", ("coherent",), ("silicon photonics", "optical transceiver", "inp laser", "co-packaged optics")),
    "LITE": ("Lumentum", ("lumentum",), ("optical transceiver", "eml laser", "photonics", "vcsel")),
    "AAOI": ("Applied Optoelectronics", ("applied optoelectronics",), ("optical transceiver", "laser", "photonics")),
    "FN": ("Fabrinet", ("fabrinet",), ("optical packaging", "transceiver", "photonics")),
    "MRVL": ("Marvell", ("marvell",), ("asic", "optical", "dsp", "co-packaged optics", "interconnect")),
    "SMCI": ("Supermicro", ("supermicro", "super micro"), ("liquid cooling", "rack", "server")),
    "VRT": ("Vertiv", ("vertiv",), ("liquid cooling", "thermal", "800v", "datacenter power")),
    "BE": ("Bloom Energy", ("bloom energy",), ("solid-oxide fuel cell", "sofc", "off-grid power", "datacenter power")),
    "GEV": ("GE Vernova", ("ge vernova",), ("gas turbine", "smr", "grid", "datacenter power")),
    "CEG": ("Constellation Energy", ("constellation energy",), ("nuclear", "datacenter power", "baseload")),
    "AMAT": ("Applied Materials", ("applied materials",), ("deposition", "etch", "wafer", "packaging")),
    "LRCX": ("Lam Research", ("lam research",), ("etch", "deposition", "wafer", "hbm")),
    "KLAC": ("KLA", ("kla",), ("metrology", "inspection", "yield", "wafer")),
    "SNPS": ("Synopsys", ("synopsys",), ("eda", "chiplet", "verification", "tape-out")),
    "CDNS": ("Cadence", ("cadence",), ("eda", "verification", "simulation", "chiplet")),
    "GOOG": ("Google", ("google", "deepmind", "tpu", "gemini", "trillium", "ironwood"), ("tpu", "ai", "quantum", "willow")),
    "GOOGL": ("Google", ("google", "deepmind", "tpu", "gemini", "trillium", "ironwood"), ("tpu", "ai", "quantum", "willow")),
    "MSFT": ("Microsoft", ("microsoft", "azure", "maia", "majorana"), ("cloud", "datacenter", "quantum", "ai")),
    "META": ("Meta", ("meta", "llama", "mtia"), ("open-weight", "ai", "datacenter", "training")),
    "AMZN": ("Amazon", ("amazon", "aws", "trainium", "inferentia", "graviton"), ("cloud", "asic", "datacenter", "inference")),
    "TSLA": ("Tesla", ("tesla", "optimus", "dojo"), ("humanoid", "robotics", "fsd", "battery")),
    "OKLO": ("Oklo", ("oklo",), ("nuclear", "smr", "reactor", "datacenter power")),
    "IONQ": ("IonQ", ("ionq",), ("quantum", "trapped-ion", "qubit")),
    "RGTI": ("Rigetti Computing", ("rigetti",), ("quantum", "superconducting", "qubit")),
    "QBTS": ("D-Wave Quantum", ("d-wave", "d-wave quantum"), ("quantum", "annealing", "qubit")),
    "RKLB": ("Rocket Lab", ("rocket lab", "neutron"), ("launch", "aerospace", "satellite", "space")),
    "CRSP": ("CRISPR Therapeutics", ("crispr therapeutics",), ("crispr", "gene editing", "biotech")),
}

# Curated short (<4 char) technical acronyms safe for entity boundary matching
_SAFE_SHORT_TECH_ALIASES = frozenset(
    {"amd", "tsm", "kla", "euv", "tpu", "aws", "hbm", "n2", "xpu", "smr"}
)

# Targeted Polymarket Gamma `/events` tag slugs queried ahead of the global `/events` sweep
# so $15k-$80k AI/tech/science contracts are never drowned out by NBA/NFL/soccer sub-markets.
DEFAULT_POLYMARKET_TAG_SLUGS: tuple[str, ...] = ("tech", "ai", "science")
_POLYMARKET_TAG_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,48}$")
_POLYMARKET_SPORTS_TAG_SLUGS = frozenset(
    {
        "sports", "nba", "nfl", "mlb", "nhl", "ufc", "mma", "soccer", "football",
        "tennis", "golf", "cricket", "boxing", "esports", "ncaa", "college-basketball",
        "college-football", "premier-league", "champions-league", "la-liga", "serie-a",
        "bundesliga", "f1", "formula-1", "nascar", "olympics", "baseball", "basketball",
        "hockey", "crypto-prices",
    }
)

# Yahoo Finance industries that directly map to core AI/hardware/deep-tech verticals
_DIRECT_TECH_INDUSTRIES = frozenset(
    {
        "semiconductors",
        "semiconductor equipment & materials",
        "communication equipment",
        "computer hardware",
        "electronic components",
        "software - infrastructure",
        "scientific & technical instruments",
        "biotechnology",
        "diagnostics & research",
        "aerospace & defense",
        "electrical equipment & parts",
        "solar",
    }
)

# Broader industries accepted dynamically when company name or live Yahoo news shows deep-tech context
_CONDITIONAL_TECH_INDUSTRIES = frozenset(
    {
        "software - application",
        "information technology services",
        "internet content & information",
        "medical devices",
        "medical instruments & supplies",
        "specialty industrial machinery",
        "utilities - independent power producers",
        "utilities - regulated electric",
        "utilities - renewable",
        "auto manufacturers",
        "electronic gaming & multimedia",
        "telecom services",
        "specialty chemicals",
    }
)

_SEMI_HARDWARE_INDUSTRIES = frozenset(
    {
        "semiconductors",
        "semiconductor equipment & materials",
        "electronic components",
        "computer hardware",
        "communication equipment",
    }
)

_SEMI_BENCHMARK_KNOWN_TICKERS = frozenset(
    {
        "NVDA", "TSM", "ASML", "MU", "AVGO", "AMD", "INTC", "ARM", "ALAB", "CRDO",
        "COHR", "LITE", "AAOI", "FN", "MRVL", "AMAT", "LRCX", "KLAC", "SNPS", "CDNS",
        "TXN", "QCOM", "ADI", "NXPI", "ON", "MCHP", "MPWR", "TER", "ONTO", "CAMT",
        "ACLS", "AMKR", "ASX", "SMCI", "ANET", "CIEN", "CLS", "WDC", "STX", "SNDK",
    }
)

_EXCLUDED_NON_TECH_SECTORS = frozenset(
    {
        "real estate",
        "consumer defensive",
        "financial services",
    }
)

_NON_EQUITY_SYMBOL_RE = re.compile(
    r"(?:[=^]|-(?:USD|EUR|GBP|CAD|AUD|JPY|WT|WS|UN|RT|P[A-Z]?)$|\.(?:WS|WT|RT|U)$)",
    re.IGNORECASE,
)

# Corporate legal/share-class suffixes stripped when deriving entity aliases from Yahoo names
_CORP_SUFFIX_RE = re.compile(
    r"(?:,?\s+|\s+)(?:"
    r"inc\.?|incorporated|corp\.?|corporation|ltd\.?|limited|plc|n\.?v\.?|s\.?a\.?|s\.?e\.?|a\.?g\.?"
    r"|co\.?|company|holdings?|group|international|enterprises?|industries?"
    r"|class\s+[a-z]|common\s+stock|ordinary\s+shares?|depositary\s+shares?|adr|ads"
    r")\.?$",
    re.IGNORECASE,
)

# Short or overly generic single English words that must NEVER stand alone as entity aliases
_AMBIGUOUS_SINGLE_WORD_ALIASES = frozenset(
    {
        "arm", "meta", "core", "box", "block", "now", "bill", "work", "best", "open",
        "next", "first", "one", "two", "sun", "star", "fast", "pure", "real", "true",
        "tech", "data", "bio", "energy", "power", "global", "united", "american",
        "national", "general", "digital", "smart", "cloud", "space", "quantum",
        "micro", "nano", "cyber", "logic", "vision", "pulse", "wave", "peak", "edge",
        "link", "grid", "nova", "apex", "atlas", "titan", "orbit", "forge", "spark",
        "shift", "scale", "applied", "advanced", "universal", "integrated", "silicon",
        "optical", "network", "networks", "systems", "technologies", "technology",
        "semiconductor", "semiconductors", "therapeutics", "biosciences", "sciences",
        "scientific", "electronics", "electric", "computing", "research", "labs",
        "communications", "devices", "materials", "instruments", "photon", "photonics",
        "constellation", "rocket", "bloom", "super", "western", "eastern", "southern",
        "northern", "pacific", "atlantic", "standard", "premier", "prime", "select",
    }
)

# Deep-tech/AI/hardware/energy/biotech/space text check for dynamic Yahoo mover qualification
_TECH_DEEPTECH_TEXT_RE = re.compile(
    r"\b(?:"
    r"semiconductor|foundry|wafer|lithography|euv|cowos|interposer|hbm\d?|dram|nand|flash"
    r"|gpu|tpu|npu|asic|xpu|fpga|chiplet|silicon\s+photonics|co-?packaged\s+optics|optical\s+transceiver|laser|vcsel|serdes"
    r"|ai\s+(?:chip|chips|server|servers|cluster|datacenter|data\s+center|infrastructure|inference|training|model|accelerator|cloud)"
    r"|data\s*center|hyperscaler|liquid\s+cooling|immersion\s+cooling|fuel\s+cell|sofc|smr|small\s+modular\s+reactor|nuclear\s+(?:power|reactor)|fusion"
    r"|quantum\s+(?:computing|computer|qubit|chip|processor)|humanoid|robotics?|autonomous\s+(?:driving|vehicle)|lidar"
    r"|crispr|gene\s+(?:editing|therapy)|mrna|biotech|fda\s+(?:approv|breakthrough|clearance)|phase\s*[23]\s+trial|clinical\s+trial"
    r"|aerospace|satellite|orbital\s+launch|rocket|spacecraft|hypersonic|defense\s+tech|drone"
    r"|llm|open-?weight|cuda|rocm|triton|compiler|kernel|quantization"
    r")\b",
    re.IGNORECASE,
)

# Context-aware guards mirroring Track 2B so robotics "arm", "meta-learning", etc. never false-match
_ARM_SILICON_CTX_RE = re.compile(
    r"(?:(?<![a-z0-9-])arm(?:'s|-based)?\s+(?:cpu|cpus|core|cores|soc|socs|chip|chips|isa|"
    r"architecture|processor|processors|server|servers|silicon|foundry|license|licensing|ipo)\b"
    r"|\b(?:cpu|soc|isa|neoverse|cortex|graviton|grace)\s+arm(?![a-z0-9-]))",
    re.IGNORECASE,
)
_META_COMPANY_CTX_RE = re.compile(
    r"(?<![a-z0-9-])meta(?:'s)?(?![a-z0-9-])(?!\s+(?:learning|analysis|analyses|heuristic|heuristics|"
    r"model|models|surface|surfaces|material|materials|atom|atoms|data|stable|stability|"
    r"bolic|bolism|static|stasis|cognitive|programming|language|study|studies|review|reviews)\b)",
    re.IGNORECASE,
)

# Tech/AI/Deep-Tech domain filter for Polymarket contracts
_POLYMARKET_TECH_RE = re.compile(
    r"\b(?:"
    r"openai|anthropic|claude|gpt-?\d|gemini|deepseek|xai|grok|llama|mistral|qwen|agi|superintelligence"
    r"|ai\s+(?:model|lab|chip|chips|agent|safety|regulation|benchmark|frontier|datacenter)"
    r"|nvidia|tsmc|asml|semiconductor|chip\s+(?:ban|tariff|export)|hbm4|blackwell|rubin|foundry|lithography"
    r"|spacex|starship|blue\s+origin|rocket\s+lab|humanoid|robotics?|optimus|waymo|robotaxi"
    r"|quantum\s+(?:computer|computing|supremacy|qubit)|fusion\s+(?:energy|reactor|ignition)|smr|nuclear\s+reactor"
    r"|fda\s+approv|crispr|gene\s+therapy|clinical\s+trial|biotech|neuralink|brain-computer"
    r"|apple\s+(?:ai|intelligence|vision|chip)|tesla\s+(?:fsd|optimus|robotaxi)|tiktok\s+ban|antitrust.*(?:google|nvidia|apple|meta)"
    r")\b",
    re.IGNORECASE,
)

# Excludes bare crypto price-level bets & sports/entertainment noise that occasionally mention tech words
_POLYMARKET_EXCLUDE_RE = re.compile(
    r"\b(?:"
    r"bitcoin|btc|ethereum|eth|solana|sol|dogecoin|xrp|memecoin|airdrop|fdv|market\s+cap\s+of\s+.*coin"
    r"|nba|nfl|mlb|nhl|ufc|premier\s+league|champions\s+league|world\s+cup|super\s+bowl|oscar|grammy|box\s+office"
    r")\b",
    re.IGNORECASE,
)

_POLY_STOPWORDS = frozenset(
    {
        "will", "what", "when", "where", "which", "before", "after", "above", "below",
        "reach", "release", "launch", "announce", "first", "next", "best", "most",
        "market", "price", "stock", "stocks", "share", "shares", "year", "month", "week", "quarter",
        "2025", "2026", "2027", "2028", "january", "february", "march", "april",
        "june", "july", "august", "september", "october", "november", "december",
        "yes", "no", "true", "false", "over", "under", "more", "than", "from", "with",
        "have", "does", "into", "this", "that", "their", "company", "model",
        "today", "surge", "surges", "surging", "jump", "jumps", "drop", "drops", "fall", "falls",
        "rise", "rises", "rally", "rallies", "plunge", "plunges", "soar", "soars",
        "why", "here", "could", "should", "would", "about", "after", "says", "said",
        "report", "reports", "earnings", "wall", "street", "analyst", "analysts", "rating",
        "target", "buy", "sell", "hold", "upgrade", "downgrade", "nasdaq", "nyse",
    }
)

_EXCESS_METRIC_RE = re.compile(r"\(([+-]?\d+(?:\.\d+)?%\s+vs\s+[A-Z0-9.-]+)")
_VOLATILE_LABEL_PREFIX_RE = re.compile(
    r"^(?:Polymarket\s*\([^)]*\)\s*:\s*|\$[A-Z0-9.-]+\s*\([^)]*\)\s*(?:surges|drops)\s+[^:]*)",
    re.IGNORECASE,
)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _make_catalyst_id(platform: str, key: str) -> str:
    return hashlib.sha1(f"{platform}:{key}".encode("utf-8")).hexdigest()[:16]


def _format_market_cap(mcap: float | None) -> str:
    if mcap is None or mcap <= 0:
        return ""
    if mcap >= 1e12:
        return f"${mcap / 1e12:.2f}T"
    if mcap >= 1e9:
        return f"${mcap / 1e9:.1f}B"
    if mcap >= 1e6:
        return f"${mcap / 1e6:.0f}M"
    return f"${mcap:,.0f}"


def _is_candidate_equity_symbol(raw_sym: str | None) -> str | None:
    """Validate and filter candidate equity symbols (blocking indices, crypto, FX, and warrants)."""
    raw = str(raw_sym or "").strip().upper()
    if not raw or _NON_EQUITY_SYMBOL_RE.search(raw):
        return None
    return validate_ticker_symbol(raw)


def _derive_dynamic_company_aliases(
    sym: str,
    company_name: str,
    industry: str = "",
    news_titles: list[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Dynamically build `(display_name, entity_aliases, domain_keywords)` for ANY public company.

    Works with zero hardcoded watchlist entries while still merging optional curated product
    codenames when the discovered ticker exists in `TICKER_ENTITY_PROFILES`. Never emits
    short (<4 char) or ambiguous single-word English tokens as bare aliases (ticker cashtag
    matching `$SYM` still runs safely in `_match_catalyst_entities_in_item`).
    """
    profile = TICKER_ENTITY_PROFILES.get(sym)
    clean_name = " ".join((company_name or "").split()).strip()
    if not clean_name and profile is not None:
        clean_name = profile[0]
    if not clean_name:
        clean_name = sym

    aliases: list[str] = []
    seen_alias: set[str] = set()

    def _add_alias(candidate: str) -> bool:
        a = " ".join(candidate.lower().split()).strip(" ,.-")
        if not a or a in seen_alias:
            return False
        words = a.split()
        if len(words) == 1:
            if len(a) < 4 or a in _AMBIGUOUS_SINGLE_WORD_ALIASES:
                return False
        seen_alias.add(a)
        aliases.append(a)
        return True

    # 1. Derive clean company aliases by iteratively stripping legal/share-class suffixes
    base = clean_name
    for _ in range(3):
        stripped = _CORP_SUFFIX_RE.sub("", base).strip(" ,.-")
        if not stripped or stripped == base:
            break
        base = stripped

    base_accepted = False
    if base and base.lower() != sym.lower():
        base_accepted = _add_alias(base)
        parts = base.split()
        if len(parts) >= 2 and parts[-1].lower() in _AMBIGUOUS_SINGLE_WORD_ALIASES:
            _add_alias(" ".join(parts[:-1]))

    # Only include the full legal name if the stripped base itself was non-ambiguous
    if base_accepted and clean_name.lower() != base.lower() and clean_name.lower() != sym.lower():
        _add_alias(clean_name)

    # 2. Merge optional curated product codenames (e.g., NVDA -> blackwell/cuda, TSM -> cowos)
    domain_kws: list[str] = []
    seen_kw: set[str] = set()

    def _add_kw(kw: str) -> None:
        k = " ".join(kw.lower().split()).strip(" ,.-")
        if not k or len(k) < 2 or k in seen_kw or k in _POLY_STOPWORDS:
            return
        seen_kw.add(k)
        domain_kws.append(k)

    if profile is not None:
        for pa in profile[1]:
            if pa.lower() not in seen_alias:
                seen_alias.add(pa.lower())
                aliases.append(pa.lower())
        for pk in profile[2]:
            _add_kw(pk)

    # 3. Extract domain keywords from Yahoo industry & live news headlines
    if industry:
        for chunk in re.split(r"[/,&-]+", industry):
            c = chunk.strip().lower()
            if len(c) >= 3 and c not in _POLY_STOPWORDS:
                _add_kw(c)

    if news_titles:
        joined_news = " ".join(news_titles[:4]).lower()
        for m in _TECH_DEEPTECH_TEXT_RE.findall(joined_news):
            _add_kw(m)
        for tok in re.findall(r"[a-z0-9][a-z0-9.-]{2,}", joined_news):
            t = tok.strip(".-")
            if len(t) >= 4 and t not in _POLY_STOPWORDS and not t.isdigit() and t not in seen_alias:
                _add_kw(t)
            if len(domain_kws) >= 10:
                break

    return clean_name, aliases[:10], domain_kws[:10]


def _screener_tech_tier(
    sym: str,
    company_name: str,
    sector: str,
    industry: str,
    sources: set[str] | None = None,
) -> int:
    """Classify a discovery candidate into priority tiers before spending `/v8/finance/chart` calls.

    Returns:
    - `2`: Confirmed direct tech/semiconductor/deep-tech equity (highest chart-check priority)
    - `1`: Conditional-tech industry or unclassified metadata (e.g. `trending_us`; needs lookup)
    - `0`: Confirmed non-tech sector/industry (dropped immediately without burning chart budget)
    """
    src_set = sources or set()
    if sym in TICKER_ENTITY_PROFILES or sym in _SEMI_BENCHMARK_KNOWN_TICKERS:
        return 2
    if "growth_technology_stocks" in src_set or "fallback_bellwether" in src_set:
        return 2

    ind_low = (industry or "").strip().lower()
    sec_low = (sector or "").strip().lower()
    text = f"{company_name} {industry}"

    if ind_low in _DIRECT_TECH_INDUSTRIES or sec_low == "technology":
        return 2
    if _TECH_DEEPTECH_TEXT_RE.search(text):
        return 2
    if ind_low in _CONDITIONAL_TECH_INDUSTRIES:
        return 1
    if not ind_low and not sec_low:
        return 1
    return 0


def _is_tech_or_deeptech_equity(
    sym: str,
    company_name: str,
    sector: str,
    industry: str,
    news_titles: list[str],
) -> bool:
    """Determine dynamically whether a market-wide equity mover belongs to our tech/deep-tech radar."""
    if sym in TICKER_ENTITY_PROFILES or sym in _SEMI_BENCHMARK_KNOWN_TICKERS:
        return True

    ind_low = (industry or "").strip().lower()
    sec_low = (sector or "").strip().lower()
    combined_text = f"{company_name} {industry} {' '.join(news_titles[:5])}"

    if ind_low in _DIRECT_TECH_INDUSTRIES:
        return True

    if ind_low in _CONDITIONAL_TECH_INDUSTRIES:
        if _TECH_DEEPTECH_TEXT_RE.search(combined_text):
            return True
        if sec_low == "technology":
            return True
        return False

    if sec_low == "technology":
        return True

    if sec_low in _EXCLUDED_NON_TECH_SECTORS:
        return False

    return bool(_TECH_DEEPTECH_TEXT_RE.search(combined_text))


def _fetch_yahoo_chart_bars(
    session: requests.Session,
    sym: str,
) -> tuple[list[tuple[int, str, float, float]], dict[str, Any], int | None, str]:
    """Fetch 1-month daily OHLCV bars from Yahoo Finance v8 chart JSON.

    Returns `(bars, meta, http_status, error_msg)` where each bar is
    `(timestamp_unix, utc_date_yyyy_mm_dd, close, volume)`.
    """
    try:
        resp = session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            params={"range": "1mo", "interval": "1d"},
            timeout=10,
        )
        if resp.status_code != 200:
            return [], {}, resp.status_code, redact_secrets(f"{sym} HTTP {resp.status_code}")

        raw_json = resp.json()
        chart = raw_json.get("chart") if isinstance(raw_json, dict) else {}
        results = chart.get("result") if isinstance(chart, dict) else None
        if not results or not isinstance(results[0], dict):
            return [], {}, 200, ""

        res0 = results[0]
        meta = res0.get("meta") if isinstance(res0.get("meta"), dict) else {}
        timestamps = res0.get("timestamp") or []
        quotes = ((res0.get("indicators") or {}).get("quote") or [{}])[0] or {}
        closes_raw = quotes.get("close") or []
        vols_raw = quotes.get("volume") or []
        vols_padded = list(vols_raw) + [0.0] * max(0, len(timestamps) - len(vols_raw))

        bars: list[tuple[int, str, float, float]] = []
        for ts_v, c_v, v_v in zip(timestamps, closes_raw, vols_padded):
            if ts_v is None or c_v is None:
                continue
            try:
                c_f = float(c_v)
                v_f = max(0.0, float(v_v or 0.0))
                ts_i = int(ts_v)
            except (TypeError, ValueError):
                continue
            if c_f > 0.0:
                dt_str = datetime.fromtimestamp(ts_i, tz=timezone.utc).strftime("%Y-%m-%d")
                bars.append((ts_i, dt_str, c_f, v_f))

        return bars, meta, 200, ""
    except Exception as exc:
        return [], {}, None, redact_secrets(repr(exc))


def _bars_to_daily_return_map(bars: list[tuple[int, str, float, float]]) -> dict[str, float]:
    """Convert `(ts, date_str, close, vol)` bars into `{date_str: pct_return}`."""
    out: dict[str, float] = {}
    for idx in range(1, len(bars)):
        prev_c = bars[idx - 1][2]
        curr_c = bars[idx][2]
        if prev_c > 0.0:
            out[bars[idx][1]] = ((curr_c - prev_c) / prev_c) * 100.0
    return out


def _estimate_intraday_volume_fraction(
    chart_meta: dict[str, Any],
    latest_bar_ts: int,
    now_utc: datetime,
) -> float:
    """Estimate expected cumulative daily volume fraction `[0.20, 1.00]` for in-progress intraday bars.

    When Yahoo `/v8/finance/chart` is queried mid-session (e.g. 10:30 AM ET), `bars[-1]` contains
    partial-day cumulative volume against full-day historical medians. Uses `currentTradingPeriod.regular`
    with an empirical U-curve floor (`max(0.20, 0.12 + 0.88 * elapsed_frac)`) so:
    - Mid-morning institutional surges aren't suppressed by partial-day volume totals.
    - Routine opening-bell auctions (first 15m) cannot over-inflate `rel_vol`.
    - Yesterday's completed bars, after-hours bars, or fixtures without `currentTradingPeriod` return `1.0`.
    """
    ctp = chart_meta.get("currentTradingPeriod")
    reg = ctp.get("regular") if isinstance(ctp, dict) else None
    if not isinstance(reg, dict):
        return 1.0
    try:
        reg_start = int(reg.get("start") or 0)
        reg_end = int(reg.get("end") or 0)
    except (TypeError, ValueError):
        return 1.0
    session_len = reg_end - reg_start
    if reg_start <= 0 or session_len <= 0:
        return 1.0

    now_ts = int(now_utc.timestamp())
    if now_ts >= reg_end or now_ts <= reg_start:
        return 1.0

    # Only normalize if the latest bar actually belongs to the active trading session
    if int(latest_bar_ts) < reg_start - 3600:
        return 1.0

    raw_obs = chart_meta.get("regularMarketTime")
    try:
        obs_ts = int(raw_obs) if raw_obs is not None else now_ts
    except (TypeError, ValueError):
        obs_ts = now_ts

    if obs_ts <= reg_start:
        obs_ts = now_ts
    if obs_ts >= reg_end:
        return 1.0

    elapsed_frac = max(0.0, min(1.0, (obs_ts - reg_start) / float(session_len)))
    return max(0.20, min(1.0, 0.12 + 0.88 * elapsed_frac))


def discover_yahoo_market_movers(
    session: requests.Session,
    screener_ids: tuple[str, ...] = DEFAULT_YAHOO_SCREENERS,
    include_trending: bool = True,
    min_market_cap: float = 1_000_000_000.0,
    min_pct_move: float = 3.5,
    max_bar_age_hours: float = 36.0,
    now_utc: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str], bool, bool]:
    """Discover equity valuation movers market-wide via Yahoo Finance screeners + trending US.

    Returns `(candidates_by_symbol, errors, rate_limited, screeners_ok)`.
    Pre-filters confirmed non-tech screener movers before returning so chart budget goes to
    tech/deep-tech equities first.
    """
    now = now_utc or datetime.now(timezone.utc)
    candidates: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    rate_limited = False
    screener_auth_blocked = False
    screener_ok_count = 0

    def _merge_candidate(
        sym: str,
        source_tag: str,
        company_name: str = "",
        sector: str = "",
        industry: str = "",
        market_cap: float | None = None,
        screener_pct: float | None = None,
        screener_rel_vol: float | None = None,
    ) -> None:
        rec = candidates.get(sym)
        if rec is None:
            candidates[sym] = {
                "symbol": sym,
                "company_name": company_name,
                "sector": sector,
                "industry": industry,
                "market_cap": market_cap,
                "screener_pct": screener_pct,
                "screener_rel_vol": screener_rel_vol,
                "sources": {source_tag},
                "pinned": False,
            }
            return
        rec["sources"].add(source_tag)
        if company_name and not rec["company_name"]:
            rec["company_name"] = company_name
        if sector and not rec["sector"]:
            rec["sector"] = sector
        if industry and not rec["industry"]:
            rec["industry"] = industry
        if market_cap is not None and rec["market_cap"] is None:
            rec["market_cap"] = market_cap
        if screener_pct is not None and (
            rec["screener_pct"] is None or abs(screener_pct) > abs(rec["screener_pct"])
        ):
            rec["screener_pct"] = screener_pct
        if screener_rel_vol is not None and (
            rec["screener_rel_vol"] is None or screener_rel_vol > rec["screener_rel_vol"]
        ):
            rec["screener_rel_vol"] = screener_rel_vol

    for scr_id in screener_ids:
        if rate_limited or screener_auth_blocked:
            break
        try:
            resp = session.get(
                "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved",
                params={
                    "scrIds": scr_id,
                    "count": 25,
                    "formatted": "false",
                    "lang": "en-US",
                    "region": "US",
                },
                timeout=10,
            )
            if resp.status_code == 429:
                msg = redact_secrets(f"screener {scr_id} HTTP 429 rate-limited")
                log.warning("Yahoo screener rate-limited: %s", msg)
                errors.append(msg)
                rate_limited = True
                break
            if resp.status_code in (401, 403):
                msg = redact_secrets(f"screener {scr_id} HTTP {resp.status_code}")
                log.warning("Yahoo screener blocked: %s", msg)
                errors.append(msg)
                screener_auth_blocked = True
                break
            if resp.status_code != 200:
                errors.append(redact_secrets(f"screener {scr_id} HTTP {resp.status_code}"))
                continue

            raw_json = resp.json()
            fin = raw_json.get("finance") if isinstance(raw_json, dict) else {}
            res_list = fin.get("result") if isinstance(fin, dict) else None
            if not res_list or not isinstance(res_list[0], dict):
                continue

            screener_ok_count += 1
            quotes = res_list[0].get("quotes") or []
            for q in quotes:
                if not isinstance(q, dict):
                    continue
                qtype = str(q.get("quoteType") or "").strip().upper()
                if qtype and qtype != "EQUITY":
                    continue
                sym = _is_candidate_equity_symbol(q.get("symbol"))
                if not sym:
                    continue

                mcap_val: float | None = None
                if q.get("marketCap") is not None:
                    try:
                        mcap_val = float(q["marketCap"])
                    except (TypeError, ValueError):
                        mcap_val = None
                    if mcap_val is not None and mcap_val < float(min_market_cap):
                        continue

                pct_val: float | None = None
                if q.get("regularMarketChangePercent") is not None:
                    try:
                        pct_val = float(q["regularMarketChangePercent"])
                    except (TypeError, ValueError):
                        pct_val = None
                    if pct_val is not None and abs(pct_val) < float(min_pct_move) * 0.85:
                        continue

                mkt_time = q.get("regularMarketTime")
                if mkt_time is not None:
                    try:
                        bar_dt = datetime.fromtimestamp(int(mkt_time), tz=timezone.utc)
                        if (now - bar_dt).total_seconds() / 3600.0 > float(max_bar_age_hours):
                            continue
                    except (TypeError, ValueError, OSError):
                        pass

                company = str(q.get("longName") or q.get("shortName") or "").strip()
                sector = str(q.get("sectorDisp") or q.get("sector") or "").strip()
                industry = str(q.get("industryDisp") or q.get("industry") or "").strip()

                # Drop confirmed non-tech screener movers BEFORE spending any chart API budget
                if _screener_tech_tier(sym, company, sector, industry, {scr_id}) == 0:
                    continue

                rel_vol_est: float | None = None
                try:
                    reg_vol = float(q.get("regularMarketVolume") or 0.0)
                    avg_vol = float(
                        q.get("averageDailyVolume3Month")
                        or q.get("averageDailyVolume10Day")
                        or 0.0
                    )
                    if reg_vol > 0.0 and avg_vol > 0.0:
                        rel_vol_est = reg_vol / avg_vol
                except (TypeError, ValueError):
                    rel_vol_est = None

                _merge_candidate(
                    sym=sym,
                    source_tag=scr_id,
                    company_name=company,
                    sector=sector,
                    industry=industry,
                    market_cap=mcap_val,
                    screener_pct=pct_val,
                    screener_rel_vol=rel_vol_est,
                )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Yahoo screener %s exception: %s", scr_id, safe_exc)
            errors.append(safe_exc)

    if include_trending and not rate_limited:
        try:
            resp = session.get(
                "https://query1.finance.yahoo.com/v1/finance/trending/US",
                params={"count": 25},
                timeout=10,
            )
            if resp.status_code == 429:
                errors.append("trending/US HTTP 429 rate-limited")
                rate_limited = True
            elif resp.status_code == 200:
                raw_json = resp.json()
                fin = raw_json.get("finance") if isinstance(raw_json, dict) else {}
                res_list = fin.get("result") if isinstance(fin, dict) else None
                if res_list and isinstance(res_list[0], dict):
                    added_trending = 0
                    for q in res_list[0].get("quotes") or []:
                        if not isinstance(q, dict):
                            continue
                        sym = _is_candidate_equity_symbol(q.get("symbol"))
                        if not sym:
                            continue
                        _merge_candidate(sym=sym, source_tag="trending_us")
                        added_trending += 1
                        if added_trending >= 12:
                            break
            else:
                errors.append(redact_secrets(f"trending/US HTTP {resp.status_code}"))
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Yahoo trending/US exception: %s", safe_exc)
            errors.append(safe_exc)

    return candidates, errors, rate_limited, (screener_ok_count > 0)


def _enrich_ticker_via_yahoo_search(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
) -> tuple[dict[str, Any], list[str], bool]:
    """Fetch canonical company metadata (`sector`, `industry`, `longname`) and live news headlines.

    Returns `(quote_meta, fresh_news_titles, rate_limited)`.
    """
    try:
        resp = session.get(
            "https://query1.finance.yahoo.com/v1/finance/search",
            params={"q": sym, "quotesCount": 3, "newsCount": 5},
            timeout=10,
        )
        if resp.status_code in (403, 429):
            return {}, [], True
        if resp.status_code != 200:
            return {}, [], False

        payload = resp.json()
        if not isinstance(payload, dict):
            return {}, [], False

        quote_meta: dict[str, Any] = {}
        for q in payload.get("quotes") or []:
            if not isinstance(q, dict):
                continue
            q_sym = str(q.get("symbol") or "").strip().upper()
            if q_sym == sym:
                quote_meta = {
                    "company_name": str(q.get("longname") or q.get("shortname") or "").strip(),
                    "sector": str(q.get("sectorDisp") or q.get("sector") or "").strip(),
                    "industry": str(q.get("industryDisp") or q.get("industry") or "").strip(),
                    "quote_type": str(q.get("quoteType") or "").strip().upper(),
                }
                break

        news_titles: list[str] = []
        seen_t: set[str] = set()
        for art in payload.get("news") or []:
            if not isinstance(art, dict):
                continue
            title = " ".join(str(art.get("title") or "").split()).strip()
            if not title or title.lower() in seen_t:
                continue
            pub_ts = art.get("providerPublishTime")
            if pub_ts is not None:
                try:
                    pub_dt = datetime.fromtimestamp(int(pub_ts), tz=timezone.utc)
                    if (now_utc - pub_dt).total_seconds() / 3600.0 > 72.0:
                        continue
                except (TypeError, ValueError, OSError):
                    pass
            seen_t.add(title.lower())
            news_titles.append(title[:160])
            if len(news_titles) >= 4:
                break

        return quote_meta, news_titles, False
    except Exception as exc:
        log.debug("Yahoo search enrichment failed for %s: %s", sym, redact_secrets(repr(exc)))
        return {}, [], False


def _compute_anomaly_stats(
    bars: list[tuple[int, str, float, float]],
    bench_returns: dict[str, float] | None,
    min_std_floor: float,
    intraday_vol_frac: float = 1.0,
) -> tuple[float, float | None, float | None, float, float]:
    """Compute `(pct_change, bench_pct, excess_pct, return_z, rel_vol)` strictly excluding latest bar.

    `intraday_vol_frac` normalizes partial-day cumulative volume to a full-day pace when
    `bars[-1]` is an in-progress trading session bar.
    """
    latest_date = bars[-1][1]
    last_close = bars[-1][2]
    last_vol = bars[-1][3]
    prev_close = bars[-2][2]

    pct_change = ((last_close - prev_close) / prev_close) * 100.0

    bench_pct: float | None = None
    excess_pct: float | None = None
    if bench_returns and latest_date in bench_returns:
        bench_pct = bench_returns[latest_date]
        excess_pct = pct_change - bench_pct

    hist_series: list[float] = []
    for idx_b in range(1, len(bars) - 1):
        p0, p1 = bars[idx_b - 1][2], bars[idx_b][2]
        if p0 <= 0.0:
            continue
        r = ((p1 - p0) / p0) * 100.0
        if bench_pct is not None and bench_returns and bars[idx_b][1] in bench_returns:
            r -= bench_returns[bars[idx_b][1]]
        hist_series.append(r)

    target_move = excess_pct if excess_pct is not None else pct_change
    if len(hist_series) >= 4:
        mean_r = sum(hist_series) / len(hist_series)
        var_r = sum((r - mean_r) ** 2 for r in hist_series) / max(1, len(hist_series) - 1)
        std_r = max(float(min_std_floor), math.sqrt(var_r))
        return_z = (target_move - mean_r) / std_r
    else:
        return_z = target_move / 2.5

    hist_vols = [b[3] for b in bars[:-1] if b[3] > 0.0]
    med_vol = _median(hist_vols) if hist_vols else 0.0
    eff_vol_frac = max(0.20, min(1.0, float(intraday_vol_frac)))
    projected_vol = (last_vol / eff_vol_frac) if last_vol > 0.0 else 0.0
    rel_vol = (projected_vol / med_vol) if (med_vol > 0.0 and projected_vol > 0.0) else 1.0

    return pct_change, bench_pct, excess_pct, return_z, rel_vol


def _select_candidate_batch(
    candidates: dict[str, dict[str, Any]],
    max_checks: int,
) -> list[dict[str, Any]]:
    """Prioritize confirmed tech/deep-tech movers before unclassified trending symbols while
    reserving room for explicit user-pinned symbols."""
    limit = max(1, int(max_checks))
    dynamic_cands = [c for c in candidates.values() if bool(c["sources"] - {"pinned"})]
    pinned_only = [c for c in candidates.values() if c["sources"] == {"pinned"}]

    dynamic_cands.sort(
        key=lambda c: (
            _screener_tech_tier(
                c["symbol"], c["company_name"], c["sector"], c["industry"], c["sources"]
            ),
            1 if (c["screener_pct"] is not None) else 0,
            abs(c["screener_pct"] or 0.0) + 1.5 * len(c["sources"]),
            1 if c["pinned"] else 0,
        ),
        reverse=True,
    )

    if not pinned_only:
        return dynamic_cands[:limit]
    if not dynamic_cands:
        return pinned_only[:limit]

    pinned_reserve = min(len(pinned_only), max(0, limit // 3))
    dyn_budget = max(1, limit - pinned_reserve)
    chosen = dynamic_cands[:dyn_budget]
    rem = max(0, limit - len(chosen))
    chosen.extend(pinned_only[:rem])
    if len(chosen) < limit:
        chosen.extend(dynamic_cands[dyn_budget : dyn_budget + (limit - len(chosen))])
    return chosen[:limit]


def _extract_polymarket_entities(question: str) -> tuple[list[str], list[str]]:
    """Extract matched tech entities and high-signal keywords from a Polymarket question."""
    low = (question or "").lower()
    entities: list[str] = []
    seen_ent: set[str] = set()

    for _sym, (company, aliases, _kw) in TICKER_ENTITY_PROFILES.items():
        matched = False
        for alias in aliases:
            if alias == "meta":
                ok = bool(_META_COMPANY_CTX_RE.search(low))
            elif alias == "arm":
                ok = bool(_ARM_SILICON_CTX_RE.search(low))
            else:
                ok = bool(re.search(rf"(?<![a-z0-9-]){re.escape(alias)}(?![a-z0-9-])", low))
            if ok:
                if alias not in seen_ent:
                    seen_ent.add(alias)
                    entities.append(alias)
                matched = True
        if matched and company.lower() not in seen_ent:
            seen_ent.add(company.lower())
            entities.append(company.lower())

    for priv in (
        "openai", "anthropic", "claude", "deepseek", "xai", "grok", "spacex", "starship",
        "gpt-5", "gpt-6", "gemini", "qwen", "llama", "mistral", "waymo", "neuralink",
        "crispr", "fusion", "quantum", "humanoid", "robotics",
    ):
        if re.search(rf"(?<![a-z0-9-]){re.escape(priv)}(?![a-z0-9-])", low) and priv not in seen_ent:
            seen_ent.add(priv)
            entities.append(priv)

    raw_words = re.findall(r"[a-z0-9][a-z0-9.-]{2,}", low)
    keywords = [
        w.strip(".-")
        for w in raw_words
        if len(w.strip(".-")) >= 3 and w.strip(".-") not in _POLY_STOPWORDS and not w.isdigit()
    ]
    keywords = list(dict.fromkeys(keywords))[:10]
    return entities[:8], keywords


def collect_market_ticker_anomalies(
    session: requests.Session,
    tickers: list[str] | None = None,
    min_pct_move: float = 3.5,
    min_return_z: float = 1.8,
    min_rel_volume: float = 1.6,
    max_bar_age_hours: float = 36.0,
    max_items: int = 12,
    min_std_floor: float = 1.0,
    min_excess_move: float | None = None,
    min_market_cap: float | None = None,
    min_dollar_volume: float | None = None,
    max_chart_checks: int | None = None,
    discover_market_wide: bool | None = None,
    broad_benchmark: str | None = None,
    semi_benchmark: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect beta-adjusted idiosyncratic equity valuation shocks across the market (Layer L3).

    Architecture:
    1. Discovers movers dynamically via Yahoo Finance screeners (`day_gainers`, `day_losers`,
       `most_actives`, `growth_technology_stocks`) + `v1/finance/trending/US` (no hardcoded
       24-stock ceiling), dropping confirmed non-tech movers immediately and merging optional
       user-pinned `tickers` (or `FALLBACK_BELLWETHER_TICKERS` if ALL screeners failed).
    2. Benchmarks every move against `QQQ` (broad tech) or `SMH` (semiconductors/hardware)
       and normalizes intraday partial-day volume pace so macro selloff days stay quiet while
       intraday single-company valuation shocks fire accurately.
    3. Enriches confirmed movers via `v1/finance/search` (sector, industry, live Yahoo news)
       and leads `ExternalSignal.summary` with live headlines for Output 1 cross-platform clustering.
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    mode_env = os.getenv("MARKET_DISCOVERY_MODE", "dynamic").strip().lower()
    if discover_market_wide is None:
        use_dynamic = mode_env != "watchlist"
    else:
        use_dynamic = bool(discover_market_wide)

    eff_min_excess = (
        float(min_excess_move)
        if min_excess_move is not None
        else float(os.getenv("MARKET_MIN_EXCESS_MOVE", "2.5"))
    )
    eff_min_mcap = (
        float(min_market_cap)
        if min_market_cap is not None
        else float(os.getenv("MARKET_MIN_MARKET_CAP", "1000000000"))
    )
    eff_min_dollar_vol = (
        float(min_dollar_volume)
        if min_dollar_volume is not None
        else float(os.getenv("MARKET_MIN_DOLLAR_VOLUME", "5000000"))
    )
    eff_max_checks = (
        int(max_chart_checks)
        if max_chart_checks is not None
        else int(os.getenv("MARKET_MAX_CHART_CHECKS", "20"))
    )
    eff_broad_bench = validate_ticker_symbol(
        broad_benchmark if broad_benchmark is not None else os.getenv("MARKET_BENCHMARK_BROAD", "QQQ")
    )
    eff_semi_bench = validate_ticker_symbol(
        semi_benchmark if semi_benchmark is not None else os.getenv("MARKET_BENCHMARK_SEMI", "SMH")
    )

    pinned_tickers: list[str] = []
    seen_pinned: set[str] = set()
    for raw_t in (tickers or []):
        sym = validate_ticker_symbol(raw_t)
        if not sym:
            log.warning("Skipping invalid market ticker symbol: %r", str(raw_t)[:32])
            continue
        if sym not in seen_pinned:
            seen_pinned.add(sym)
            pinned_tickers.append(sym)

    candidates: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    rate_limited = False
    discovered_count = 0

    # Stage 1: Market-wide dynamic discovery
    if use_dynamic:
        candidates, disc_errors, rate_limited, screeners_ok = discover_yahoo_market_movers(
            session=session,
            min_market_cap=eff_min_mcap,
            min_pct_move=min_pct_move,
            max_bar_age_hours=max_bar_age_hours,
            now_utc=now,
        )
        errors.extend(disc_errors)
        discovered_count = len(candidates)

        # Merge liquid bellwethers whenever ALL predefined screeners failed (e.g. HTTP 401/403
        # auth block), even if `trending/US` returned retail symbols.
        if (not screeners_ok) and disc_errors and not pinned_tickers and not rate_limited:
            log.warning(
                "All Yahoo screener endpoints failed (%s); merging %d liquid bellwethers alongside %d trending symbol(s).",
                "; ".join(disc_errors[:2]),
                len(FALLBACK_BELLWETHER_TICKERS),
                len(candidates),
            )
            for fb_sym in FALLBACK_BELLWETHER_TICKERS:
                if fb_sym in candidates:
                    candidates[fb_sym]["sources"].add("fallback_bellwether")
                else:
                    candidates[fb_sym] = {
                        "symbol": fb_sym,
                        "company_name": "",
                        "sector": "",
                        "industry": "",
                        "market_cap": None,
                        "screener_pct": None,
                        "screener_rel_vol": None,
                        "sources": {"fallback_bellwether"},
                        "pinned": False,
                    }

    for sym in pinned_tickers:
        if sym in candidates:
            candidates[sym]["pinned"] = True
            candidates[sym]["sources"].add("pinned")
        else:
            candidates[sym] = {
                "symbol": sym,
                "company_name": "",
                "sector": "",
                "industry": "",
                "market_cap": None,
                "screener_pct": None,
                "screener_rel_vol": None,
                "sources": {"pinned"},
                "pinned": True,
            }

    if not candidates:
        if rate_limited or errors:
            return [], [], CollectorStatus("market_anomaly", True, "error", 0, "; ".join(errors[:2]))
        return [], [], CollectorStatus(
            "market_anomaly",
            True if use_dynamic else False,
            "ok" if use_dynamic else "disabled",
            0,
            "discovered=0, shocks=0" if use_dynamic else "No valid tickers configured",
        )

    ordered_cands = _select_candidate_batch(candidates, max_checks=eff_max_checks)

    # Stage 2: Fetch sector benchmarks (`QQQ`, `SMH`) once per cycle for beta adjustment
    bench_maps: dict[str, dict[str, float]] = {}
    broad_stale = False
    if not rate_limited:
        for b_sym in [b for b in (eff_broad_bench, eff_semi_bench) if b]:
            if b_sym in bench_maps:
                continue
            b_bars, _b_meta, b_code, b_err = _fetch_yahoo_chart_bars(session, b_sym)
            if b_code in (403, 429):
                rate_limited = True
                errors.append(b_err)
                break
            if len(b_bars) >= 2:
                bench_maps[b_sym] = _bars_to_daily_return_map(b_bars)
                if b_sym == eff_broad_bench:
                    b_age_h = max(
                        0.0,
                        (now - datetime.fromtimestamp(b_bars[-1][0], tz=timezone.utc)).total_seconds()
                        / 3600.0,
                    )
                    if b_age_h > float(max_bar_age_hours):
                        broad_stale = True

    if broad_stale:
        ordered_cands = [c for c in ordered_cands if "." in c["symbol"]]
        if not ordered_cands:
            return [], [], CollectorStatus(
                "market_anomaly",
                True,
                "ok",
                0,
                f"discovered={discovered_count}, market_closed_stale_benchmark",
            )

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    checked = 0
    search_rate_limited = False

    # Stage 3 & 4: Verify idiosyncratic statistical shock + enrich dynamically via Yahoo search
    for cand in ordered_cands:
        if rate_limited:
            break
        sym = cand["symbol"]
        bars, chart_meta, status_code, err_msg = _fetch_yahoo_chart_bars(session, sym)
        if status_code in (403, 429):
            log.warning("Market anomaly collector rate-limited: %s", err_msg)
            errors.append(err_msg)
            rate_limited = True
            break
        if status_code != 200:
            if err_msg:
                errors.append(err_msg)
            continue

        checked += 1
        if len(bars) < 6:
            continue

        inst_type = str(chart_meta.get("instrumentType") or "").strip().upper()
        if inst_type and inst_type != "EQUITY" and not cand["pinned"]:
            continue

        latest_ts = bars[-1][0]
        last_close = bars[-1][2]
        bar_dt = datetime.fromtimestamp(latest_ts, tz=timezone.utc)
        bar_age_h = max(0.0, (now - bar_dt).total_seconds() / 3600.0)
        if bar_age_h > float(max_bar_age_hours):
            continue

        # Liquidity / penny-stock guard when marketCap was not returned (e.g. `trending/US`)
        if cand["market_cap"] is None and not cand["pinned"]:
            if last_close < 5.0:
                continue
            hist_dvols = [b[2] * b[3] for b in bars[:-1] if b[3] > 0.0]
            if hist_dvols and _median(hist_dvols) < eff_min_dollar_vol:
                continue

        intraday_vol_frac = _estimate_intraday_volume_fraction(chart_meta, latest_ts, now)

        is_semi = (
            sym in _SEMI_BENCHMARK_KNOWN_TICKERS
            or cand["industry"].lower() in _SEMI_HARDWARE_INDUSTRIES
        )
        bench_sym = (
            eff_semi_bench
            if (is_semi and eff_semi_bench and eff_semi_bench in bench_maps)
            else (
                eff_broad_bench
                if (eff_broad_bench and eff_broad_bench in bench_maps)
                else (eff_semi_bench if (eff_semi_bench and eff_semi_bench in bench_maps) else "")
            )
        )
        bench_map = bench_maps.get(bench_sym) if bench_sym else None

        pct_change, bench_pct, excess_pct, return_z, rel_vol = _compute_anomaly_stats(
            bars=bars,
            bench_returns=bench_map,
            min_std_floor=min_std_floor,
            intraday_vol_frac=intraday_vol_frac,
        )
        abs_pct = abs(pct_change)
        if abs_pct < float(min_pct_move):
            continue

        if excess_pct is not None and abs(excess_pct) < eff_min_excess:
            continue

        if abs(return_z) < float(min_return_z) and rel_vol < float(min_rel_volume):
            continue

        company_name = cand["company_name"] or str(
            chart_meta.get("longName") or chart_meta.get("shortName") or ""
        ).strip()
        sector = cand["sector"]
        industry = cand["industry"]
        news_titles: list[str] = []

        if not search_rate_limited:
            q_meta, news_titles, s_rl = _enrich_ticker_via_yahoo_search(session, sym, now)
            if s_rl:
                search_rate_limited = True
            else:
                if q_meta.get("quote_type") and q_meta["quote_type"] != "EQUITY" and not cand["pinned"]:
                    continue
                if q_meta.get("company_name"):
                    company_name = q_meta["company_name"]
                if q_meta.get("sector"):
                    sector = q_meta["sector"]
                if q_meta.get("industry"):
                    industry = q_meta["industry"]

        if (
            not is_semi
            and industry.lower() in _SEMI_HARDWARE_INDUSTRIES
            and eff_semi_bench
            and eff_semi_bench in bench_maps
            and bench_sym != eff_semi_bench
        ):
            bench_sym = eff_semi_bench
            pct_change, bench_pct, excess_pct, return_z, rel_vol = _compute_anomaly_stats(
                bars=bars,
                bench_returns=bench_maps[eff_semi_bench],
                min_std_floor=min_std_floor,
                intraday_vol_frac=intraday_vol_frac,
            )
            if excess_pct is not None and abs(excess_pct) < eff_min_excess:
                continue
            if abs(return_z) < float(min_return_z) and rel_vol < float(min_rel_volume):
                continue

        if not cand["pinned"]:
            if not _is_tech_or_deeptech_equity(sym, company_name, sector, industry, news_titles):
                continue

        company, aliases, domain_kws = _derive_dynamic_company_aliases(
            sym=sym,
            company_name=company_name,
            industry=industry,
            news_titles=news_titles,
        )

        direction = "surges" if pct_change > 0 else "drops"
        sign = "+" if pct_change > 0 else ""
        driver_move = abs(excess_pct) if excess_pct is not None else abs_pct

        strength = round(
            min(
                100.0,
                22.0
                + min(38.0, driver_move * 4.2)
                + min(25.0, abs(return_z) * 8.0)
                + min(15.0, max(0.0, rel_vol - 1.0) * 10.0),
            ),
            1,
        )

        day_tag = bar_dt.strftime("%Y%m%d")
        url = f"https://finance.yahoo.com/quote/{sym}?anomaly={day_tag}"
        vol_suffix = "x vol pace" if intraday_vol_frac < 0.99 else "x vol"
        if excess_pct is not None and bench_sym:
            ex_sign = "+" if excess_pct > 0 else ""
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"({ex_sign}{excess_pct:.1f}% vs {bench_sym}, z={return_z:+.1f}σ, {rel_vol:.1f}{vol_suffix})"
            )
            move_desc = (
                f"{sign}{pct_change:.2f}% move ({ex_sign}{excess_pct:.2f}% vs {bench_sym}; "
                f"20d excess z={return_z:+.2f}, {rel_vol:.2f}{vol_suffix})"
            )
        else:
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"(z={return_z:+.1f}σ, {rel_vol:.1f}{vol_suffix})"
            )
            move_desc = (
                f"{sign}{pct_change:.2f}% move (20d z={return_z:+.2f}, "
                f"{rel_vol:.2f}{vol_suffix})"
            )

        # Lead summary with highest-signal semantic content (live Yahoo headlines or technical focus)
        # BEFORE move stats so `ExternalSignal.match_text()` (`summary[:220]`) clusters cleanly with HN/GH/Techmeme.
        meta_bits = [b for b in (industry or sector, _format_market_cap(cand["market_cap"])) if b]
        meta_clause = f" [{', '.join(meta_bits)}]" if meta_bits else ""
        if news_titles:
            summary = f"{' | '.join(news_titles[:3])} — ${sym} ({company}){meta_clause}: {move_desc}."
        else:
            focus_terms = ", ".join(list(aliases[:4]) + list(domain_kws[:4]))
            focus_lead = f"{company}{meta_clause}: {focus_terms}" if focus_terms else f"{company}{meta_clause}"
            summary = f"{focus_lead} — ${sym}: {move_desc}."

        age_h = max(1.0, min(48.0, bar_age_h if bar_age_h > 0.0 else 1.0))
        eng_score = round(20.0 + driver_move * 8.0 + abs(return_z) * 12.0, 2)
        eng_shares = round(max(0.0, rel_vol - 1.0) * 20.0, 2)

        cat_id = _make_catalyst_id("market_anomaly", f"{sym}:{day_tag}")
        catalysts.append(
            MarketCatalyst(
                catalyst_id=cat_id,
                catalyst_type="ticker_anomaly",
                platform="market_anomaly",
                label=label[:220],
                url=url,
                observed_at_utc=bar_dt.isoformat(),
                ticker=sym,
                company_name=company,
                entity_aliases=list(aliases),
                domain_keywords=list(domain_kws),
                pct_change=round(pct_change, 2),
                return_z_score=round(return_z, 2),
                rel_volume=round(rel_vol, 2),
                catalyst_strength=strength,
                summary=summary[:1000],
            )
        )
        signals.append(
            ExternalSignal(
                signal_id=cat_id,
                platform="market_anomaly",
                source_name="Market Anomaly",
                url=url,
                title=label[:220],
                summary=summary[:1000],
                published_at_utc=bar_dt.isoformat(),
                fetched_at_utc=now_iso,
                score=eng_score,
                comments=0.0,
                shares=eng_shares,
                tags=list(
                    dict.fromkeys([sym.lower(), company.lower()] + list(aliases[:3]) + list(domain_kws[:4]))
                )[:8],
                age_hours=age_h,
            )
        )

    paired = sorted(
        zip(catalysts, signals),
        key=lambda pair: pair[0].catalyst_strength,
        reverse=True,
    )[:max_items]
    catalysts = [p[0] for p in paired]
    signals = [p[1] for p in paired]

    status = "ok" if checked > 0 or not errors else "error"
    base_detail = f"discovered={discovered_count}, checked={checked}, shocks={len(catalysts)}"
    detail = base_detail if not errors else f"{base_detail} ({'; '.join(errors[:2])})"
    return signals, catalysts, CollectorStatus("market_anomaly", True, status, len(signals), detail)


def _parse_yes_probability(raw_prices: Any) -> float | None:
    """Safely parse Polymarket's `outcomePrices` (JSON-encoded string or list) into Yes probability [0, 1]."""
    prices = raw_prices
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except json.JSONDecodeError:
            return None
    if not isinstance(prices, list) or not prices:
        return None
    try:
        val = float(prices[0])
    except (TypeError, ValueError):
        return None
    if 0.0 <= val <= 1.0:
        return val
    return None


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes"}


def _is_excluded_polymarket_event_tags(event: dict[str, Any]) -> bool:
    """Return True when a Gamma `/events` record carries unmistakable sports or crypto-price tags."""
    tags = event.get("tags")
    if not isinstance(tags, list):
        return False
    for t in tags:
        if isinstance(t, dict):
            slug = str(t.get("slug") or t.get("label") or "").strip().lower()
        elif isinstance(t, str):
            slug = t.strip().lower()
        else:
            continue
        if slug in _POLYMARKET_SPORTS_TAG_SLUGS:
            return True
    return False


def _unpack_gamma_event_markets(
    payload_items: list[dict[str, Any]],
    seen_event_ids: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Unpack Gamma `/events` payloads (nested `markets[]`) or flat market dicts cleanly.

    Skips sports/crypto-price tagged events early, deduplicates events across tag lanes,
    filters out closed/archived/inactive sub-markets inside multi-date active events, and
    inherits parent event slug/title/description when missing on the sub-market.
    """
    unpacked: list[dict[str, Any]] = []
    events_seen = 0
    for obj in payload_items:
        if not isinstance(obj, dict):
            continue
        nested = obj.get("markets")
        if isinstance(nested, list):
            ev_id = str(obj.get("id") or obj.get("slug") or "").strip()
            if ev_id and ev_id in seen_event_ids:
                continue
            if ev_id:
                seen_event_ids.add(ev_id)
            events_seen += 1
            if _is_excluded_polymarket_event_tags(obj):
                continue
            ev_slug = str(obj.get("slug") or "").strip().strip("/")
            ev_title = str(obj.get("title") or "").strip()
            ev_desc = str(obj.get("description") or "").strip()
            for mkt in nested:
                if not isinstance(mkt, dict):
                    continue
                if _is_truthy_flag(mkt.get("closed")) or _is_truthy_flag(mkt.get("archived")):
                    continue
                if "active" in mkt and mkt["active"] is not None and not _is_truthy_flag(mkt["active"]):
                    continue
                row = dict(mkt)
                if ev_slug and not row.get("events"):
                    row["events"] = [{"slug": ev_slug}]
                if ev_title and not row.get("_event_title"):
                    row["_event_title"] = ev_title
                if ev_desc and not str(row.get("description") or "").strip():
                    row["description"] = ev_desc
                unpacked.append(row)
        else:
            if _is_truthy_flag(obj.get("closed")) or _is_truthy_flag(obj.get("archived")):
                continue
            if "active" in obj and obj["active"] is not None and not _is_truthy_flag(obj["active"]):
                continue
            unpacked.append(obj)
    return unpacked, events_seen


def collect_polymarket_shocks(
    session: requests.Session,
    min_prob_shift: float = 0.08,
    min_volume_24h: float = 15000.0,
    max_items: int = 12,
    max_pages: int = 3,
    tag_slugs: list[str] | tuple[str, ...] | None = None,
    include_global_events: bool = True,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect real-money 24h odds repricing shocks on AI/tech/semiconductor/deep-tech Polymarket contracts (Layer L3).

    Queries Gamma's `/events` endpoint using targeted tag-filtered lanes (`tech`, `ai`, `science`)
    followed by a global `/events` sweep so sports sub-markets (5-10 markets per game on `/markets`)
    cannot push $15k-$80k AI/semiconductor contracts past the pagination ceiling.
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    if tag_slugs is None:
        raw_tags = os.getenv("POLYMARKET_TAG_SLUGS")
        if raw_tags is not None:
            resolved_tags = [
                t.strip().lower()
                for t in raw_tags.split(",")
                if t.strip() and _POLYMARKET_TAG_SLUG_RE.fullmatch(t.strip().lower())
            ]
        else:
            resolved_tags = list(DEFAULT_POLYMARKET_TAG_SLUGS)
    else:
        resolved_tags = [
            str(t).strip().lower()
            for t in tag_slugs
            if str(t).strip() and _POLYMARKET_TAG_SLUG_RE.fullmatch(str(t).strip().lower())
        ]
    resolved_tags = list(dict.fromkeys(resolved_tags))

    query_lanes: list[tuple[str | None, int]] = [
        (tslug, min(2, max(1, int(max_pages)))) for tslug in resolved_tags
    ]
    if include_global_events or not query_lanes:
        query_lanes.append((None, max(1, int(max_pages))))

    markets: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    events_scanned = 0
    successful_requests = 0
    errors: list[str] = []
    page_size = 50  # Matches Gamma `/events` 50-row uncompressed response threshold

    for tslug, lane_pages in query_lanes:
        for page_idx in range(lane_pages):
            params: dict[str, Any] = {
                "active": "true",
                "closed": "false",
                "archived": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": page_size,
                "offset": page_idx * page_size,
            }
            if tslug is not None:
                params["tag_slug"] = tslug
            try:
                resp = session.get(
                    "https://gamma-api.polymarket.com/events",
                    params=params,
                    timeout=15,
                )
                if resp.status_code != 200:
                    msg = redact_secrets(f"{tslug or 'global'} HTTP {resp.status_code}: {resp.text[:120]}")
                    log.warning("Polymarket /events query failed (%s page %d): %s", tslug or "global", page_idx, msg)
                    errors.append(msg)
                    break

                successful_requests += 1
                payload = resp.json()
                page_items = [m for m in payload if isinstance(m, dict)] if isinstance(payload, list) else []
                unpacked, ev_cnt = _unpack_gamma_event_markets(page_items, seen_event_ids)
                markets.extend(unpacked)
                events_scanned += ev_cnt

                if len(page_items) < page_size:
                    break
                raw_last_vol = page_items[-1].get("volume24hr")
                if raw_last_vol is None:
                    raw_last_vol = page_items[-1].get("volume24hrClob")
                if raw_last_vol is not None:
                    try:
                        if float(raw_last_vol) < float(min_volume_24h):
                            break
                    except (TypeError, ValueError):
                        pass
            except Exception as exc:
                safe_exc = redact_secrets(repr(exc))
                log.warning("Polymarket /events exception (%s): %s", tslug or "global", safe_exc)
                errors.append(safe_exc)
                break

    if successful_requests == 0 and errors:
        return [], [], CollectorStatus("polymarket", True, "error", 0, "; ".join(errors[:2]))

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    seen_market_keys: set[str] = set()

    for mkt in markets:
        question = str(mkt.get("question") or "").strip()
        if not question:
            continue

        desc = " ".join(str(mkt.get("description") or "").split()).strip()
        ev_title = str(mkt.get("_event_title") or "").strip()
        check_text = f"{question} {ev_title} {desc[:240]}"
        if _POLYMARKET_EXCLUDE_RE.search(check_text):
            continue
        if not _POLYMARKET_TECH_RE.search(check_text):
            continue

        try:
            vol_24h = float(mkt.get("volume24hr") or mkt.get("volume24hrClob") or 0.0)
        except (TypeError, ValueError):
            vol_24h = 0.0
        if vol_24h < float(min_volume_24h):
            continue

        raw_delta = mkt.get("oneDayPriceChange")
        try:
            prob_delta = float(raw_delta) if raw_delta is not None else 0.0
        except (TypeError, ValueError):
            prob_delta = 0.0
        if abs(prob_delta) < float(min_prob_shift):
            continue

        prob_now = _parse_yes_probability(mkt.get("outcomePrices"))
        slug = str(mkt.get("slug") or "").strip().strip("/")
        mkt_id = str(mkt.get("id") or "").strip()
        events = mkt.get("events") if isinstance(mkt.get("events"), list) else []
        event_slug = (
            str(events[0].get("slug") or "").strip().strip("/")
            if events and isinstance(events[0], dict)
            else ""
        )
        market_key = slug or mkt_id or event_slug
        if not market_key or market_key in seen_market_keys:
            continue

        if event_slug and slug and event_slug != slug:
            raw_url = f"https://polymarket.com/event/{event_slug}?market={slug}"
        else:
            raw_url = f"https://polymarket.com/event/{event_slug or slug or mkt_id}"
        url = canonicalize_url(raw_url)
        if not url or not is_safe_http_url(url):
            continue
        seen_market_keys.add(market_key)

        delta_pp = prob_delta * 100.0
        sign = "+" if delta_pp > 0 else ""
        prob_str = f"{prob_now * 100.0:.0f}%" if prob_now is not None else "n/a"
        vol_k = vol_24h / 1000.0
        entities, keywords = _extract_polymarket_entities(question)

        strength = round(
            min(
                100.0,
                25.0
                + min(45.0, abs(delta_pp) * 2.0)
                + min(30.0, math.log1p(vol_24h / 1000.0) * 6.0),
            ),
            1,
        )

        label = f"Polymarket ({prob_str}, {sign}{delta_pp:.0f}pp/24h, ${vol_k:.0f}k vol): {question}"[:200]
        # Lead summary with Polymarket resolution description so `ExternalSignal.match_text()`
        # (`summary[:220]`) preserves concrete technical terms instead of repeating `label`.
        if desc:
            summary = (
                f"{desc[:300]} — Polymarket ({prob_str}, {sign}{delta_pp:.1f}pp/24h, "
                f"${vol_24h:,.0f} vol): {question}"
            )
        else:
            summary = f"{question} — Polymarket ({prob_str}, {sign}{delta_pp:.1f}pp/24h, ${vol_24h:,.0f} vol)"

        eng_score = round(abs(delta_pp) * 4.0 + math.log1p(vol_24h / 1000.0) * 12.0, 2)
        cat_id = _make_catalyst_id("polymarket", market_key)

        catalysts.append(
            MarketCatalyst(
                catalyst_id=cat_id,
                catalyst_type="polymarket_shock",
                platform="polymarket",
                label=label,
                url=url,
                observed_at_utc=now_iso,
                entity_aliases=entities,
                domain_keywords=keywords,
                prob_now=round(prob_now, 4) if prob_now is not None else None,
                prob_delta_24h=round(prob_delta, 4),
                volume_24h_usd=round(vol_24h, 2),
                catalyst_strength=strength,
                summary=summary[:1000],
            )
        )
        signals.append(
            ExternalSignal(
                signal_id=cat_id,
                platform="polymarket",
                source_name="Polymarket",
                url=url,
                title=label[:220],
                summary=summary[:1000],
                published_at_utc=now_iso,
                fetched_at_utc=now_iso,
                score=eng_score,
                comments=0.0,
                shares=round(math.log1p(vol_24h / 1000.0) * 10.0, 2),
                tags=list(dict.fromkeys(["polymarket"] + entities[:4] + keywords[:3]))[:8],
                # Matches the 24h `oneDayPriceChange` window so Output 1 velocity isn't inflated 12x
                age_hours=24.0,
            )
        )

    paired = sorted(
        zip(catalysts, signals),
        key=lambda pair: pair[0].catalyst_strength,
        reverse=True,
    )[:max_items]
    catalysts = [p[0] for p in paired]
    signals = [p[1] for p in paired]
    detail = f"events={events_scanned}, shocks={len(catalysts)}"
    return signals, catalysts, CollectorStatus("polymarket", True, "ok", len(signals), detail)


def _match_catalyst_entities_in_item(
    catalyst: MarketCatalyst,
    item: BotDBItem,
) -> tuple[list[str], bool]:
    """Return `(matched_aliases, primary_hit)` using strict context-aware boundary matching.

    `primary_hit` is True when a matched entity/alias appears in `title` or `specific_tech`.
    """
    primary_low = f"{item.title} {item.specific_tech}".lower()
    full_low = f"{item.title} {item.specific_tech} {item.bottleneck_addressed} {item.why_it_matters}".lower()

    matched: list[str] = []
    primary_hit = False
    seen: set[str] = set()

    if catalyst.ticker:
        cashtag = f"${catalyst.ticker.lower()}"
        if re.search(rf"(?<![a-z0-9]){re.escape(cashtag)}(?![a-z0-9])", full_low):
            seen.add(cashtag)
            matched.append(f"${catalyst.ticker}")
            if re.search(rf"(?<![a-z0-9]){re.escape(cashtag)}(?![a-z0-9])", primary_low):
                primary_hit = True

    for alias in catalyst.entity_aliases:
        a = (alias or "").strip().lower()
        if not a or a in seen:
            continue
        if a == "meta":
            ok_full = bool(_META_COMPANY_CTX_RE.search(full_low))
            ok_prim = bool(_META_COMPANY_CTX_RE.search(primary_low))
        elif a == "arm":
            ok_full = bool(_ARM_SILICON_CTX_RE.search(full_low))
            ok_prim = bool(_ARM_SILICON_CTX_RE.search(primary_low))
        else:
            # Defense-in-depth guard: never match bare short/ambiguous single English words
            if len(a.split()) == 1 and (
                (len(a) < 4 and a not in _SAFE_SHORT_TECH_ALIASES)
                or a in _AMBIGUOUS_SINGLE_WORD_ALIASES
            ):
                continue
            pat = rf"(?<![a-z0-9-]){re.escape(a)}(?![a-z0-9-])"
            ok_full = bool(re.search(pat, full_low))
            ok_prim = bool(re.search(pat, primary_low))
        if ok_full:
            seen.add(a)
            matched.append(alias)
            if ok_prim:
                primary_hit = True

    if catalyst.ticker == "ARM" and "arm" not in seen:
        if _ARM_SILICON_CTX_RE.search(full_low):
            seen.add("arm")
            matched.append("arm (silicon)")
            if _ARM_SILICON_CTX_RE.search(primary_low):
                primary_hit = True

    return matched, primary_hit


def _format_catalyst_metric(catalyst: MarketCatalyst) -> str:
    if catalyst.catalyst_type == "ticker_anomaly" and catalyst.pct_change is not None:
        sign = "+" if catalyst.pct_change > 0 else ""
        ex_m = _EXCESS_METRIC_RE.search(catalyst.label or "")
        ex_str = f", {ex_m.group(1)}" if ex_m else ""
        z_str = f", z={catalyst.return_z_score:+.1f}σ" if catalyst.return_z_score is not None else ""
        v_str = f", {catalyst.rel_volume:.1f}x vol" if catalyst.rel_volume is not None else ""
        return f"${catalyst.ticker} {sign}{catalyst.pct_change:.1f}%{ex_str}{z_str}{v_str}"
    if catalyst.catalyst_type == "polymarket_shock" and catalyst.prob_delta_24h is not None:
        pp = catalyst.prob_delta_24h * 100.0
        sign = "+" if pp > 0 else ""
        p_str = f"{catalyst.prob_now * 100.0:.0f}%, " if catalyst.prob_now is not None else ""
        return f"{p_str}{sign}{pp:.0f}pp/24h"
    return catalyst.catalyst_type


def _catalyst_embedding_text(catalyst: MarketCatalyst) -> str:
    """Build a cache-stable semantic query string free of volatile daily percentages/z-scores."""
    if catalyst.catalyst_type == "ticker_anomaly":
        parts = [
            catalyst.company_name,
            catalyst.ticker,
            " ".join(catalyst.entity_aliases),
            " ".join(catalyst.domain_keywords),
        ]
        raw_sum = catalyst.summary or ""
        if " — $" in raw_sum:
            parts.append(raw_sum.split(" — $", 1)[0].strip()[:300])
        elif "Live Yahoo headlines:" in raw_sum:
            parts.append(raw_sum.split("Live Yahoo headlines:", 1)[1].strip()[:300])
        return " ".join(p for p in parts if p).strip()

    clean_q = _VOLATILE_LABEL_PREFIX_RE.sub("", catalyst.label or "").strip() or (catalyst.label or "")
    parts = [
        clean_q,
        " ".join(catalyst.entity_aliases),
        " ".join(catalyst.domain_keywords),
    ]
    raw_sum = catalyst.summary or ""
    if " — Polymarket" in raw_sum:
        lead_desc = raw_sum.split(" — Polymarket", 1)[0].strip()
        if lead_desc and lead_desc.lower() != clean_q.lower():
            parts.append(lead_desc[:240])
    return " ".join(p for p in parts if p).strip()


def _verify_catalyst_context_with_llm(
    llm_client: Any,
    catalyst: MarketCatalyst,
    item: BotDBItem,
    age_h: float,
    now_iso: str,
) -> tuple[bool | None, str]:
    """Verify via a dedicated catalyst-causality prompt whether a DB item illuminates the market shock.

    Passes full `catalyst.summary` (including live Yahoo headlines or Polymarket resolution rules)
    and rejects routine background papers or generic company mentions that do not explain repricing.
    """
    if hasattr(llm_client, "generate_json"):
        system_prompt = (
            "You are a senior semiconductor, AI systems, and deep-tech market analyst. "
            "A public equity just experienced an abnormal beta-adjusted valuation shock or a "
            "Polymarket tech contract just repriced sharply. Decide whether the archived technical "
            "database item provides GENUINE, concrete technical/supply-chain/product/regulatory "
            "context that plausibly explains or directly illuminates this market repricing.\n"
            "ACCEPT (true) ONLY if the DB item describes a concrete engineering bottleneck, yield/supply "
            "constraint, major product/model/architecture release, benchmark leap, customer win/loss, "
            "export control, or clinical/regulatory milestone directly tied to the moving company or "
            "prediction-market question.\n"
            "REJECT (false) routine academic background papers, unrelated company divisions, generic "
            "mentions of the company name, or superficial keyword coincidences.\n"
            "Return strict JSON only."
        )
        user_prompt = (
            "LIVE MARKET / PREDICTION-MARKET CATALYST:\n"
            f"- Type: {catalyst.catalyst_type} ({catalyst.platform})\n"
            f"- Headline: {catalyst.label}\n"
            f"- Metric: {_format_catalyst_metric(catalyst)}\n"
            f"- Company / Ticker: {catalyst.company_name or '-'} ({catalyst.ticker or '-'})\n"
            f"- Key Entities & Domain: {catalyst.entity_aliases[:6]} | {catalyst.domain_keywords[:6]}\n"
            f"- Live Context / Summary: {catalyst.summary}\n\n"
            "BOT DATABASE RESEARCH ITEM:\n"
            f"- Bot Source DB: {item.bot_name} | Age: {age_h:.1f}h | Source: {item.source}\n"
            f"- Title: {item.title}\n"
            f"- Domain: {item.domain}\n"
            f"- Specific Tech: {item.specific_tech}\n"
            f"- Bottleneck: {item.bottleneck_addressed}\n"
            f"- Why It Matters: {item.why_it_matters}\n"
            f"- Thesis: {item.thesis}\n\n"
            "Return JSON with exact keys:\n"
            '  "is_true_catalyst_context": true or false,\n'
            '  "match_type": "direct" | "adjacent" | "none",\n'
            '  "rationale": "1 short sentence explaining why this does or does not illuminate the move"'
        )
        parsed = llm_client.generate_json(system_prompt, user_prompt)
        if isinstance(parsed, dict):
            raw_flag = parsed.get("is_true_catalyst_context")
            if raw_flag is None:
                raw_flag = parsed.get("is_true_match")
            if isinstance(raw_flag, bool):
                return raw_flag, str(parsed.get("rationale") or "").strip()
            if isinstance(raw_flag, str):
                low = raw_flag.strip().lower()
                if low in {"true", "yes"}:
                    return True, str(parsed.get("rationale") or "").strip()
                if low in {"false", "no"}:
                    return False, str(parsed.get("rationale") or "").strip()
        return None, ""

    # Fallback for custom/stub clients implementing only `verify_and_angle_db_match`
    synth_cluster = ExternalTrendCluster(
        cluster_id=catalyst.catalyst_id,
        label=catalyst.label,
        signals=[
            ExternalSignal(
                signal_id=catalyst.catalyst_id,
                platform=catalyst.platform,
                source_name=catalyst.platform,
                url=catalyst.url,
                title=catalyst.label,
                summary=catalyst.summary,
                published_at_utc=catalyst.observed_at_utc,
                fetched_at_utc=now_iso,
            )
        ],
        platforms=[catalyst.platform],
        causal_layers=["L3"],
        trend_score=catalyst.catalyst_strength,
        top_terms=(catalyst.entity_aliases + catalyst.domain_keywords)[:8],
    )
    verdict = llm_client.verify_and_angle_db_match(synth_cluster, item)
    return verdict.get("is_true_match"), str(verdict.get("rationale") or "").strip()


def retrieve_catalyst_db_context(
    catalysts: list[MarketCatalyst],
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: Any | None = None,
    state_store: StateStore | None = None,
    lookback_hours: int = 168,
    ticker_lookback_hours: int | None = None,
    min_relevance: float = 7.5,
    min_context_score: float = 42.0,
    max_per_catalyst: int = 2,
    max_total_matches: int = 5,
    cooldown_hours: int = 36,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Entity-Catalyst Reverse Retrieval: pair active L3 market/Polymarket shocks directly with
    the highest-conviction fresh DB research illuminating WHY the asset or odds may be moving."""
    if not catalysts or not db_items or max_total_matches <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded_urls = exclude_urls or set()
    excluded_keys = {_artifact_key(u) or canonicalize_url(u) for u in excluded_urls if u}

    eff_ticker_lookback = (
        int(ticker_lookback_hours)
        if ticker_lookback_hours is not None
        else min(int(lookback_hours), int(os.getenv("CATALYST_TICKER_LOOKBACK_HOURS", "72")))
    )

    prior_alerts = (
        state_store.get_catalyst_alert_history(lookback_hours=cooldown_hours, now_utc=now)
        if (state_store is not None and cooldown_hours > 0)
        else {}
    )

    eligible: list[tuple[BotDBItem, float]] = []
    seen_keys: set[str] = set()
    for item in db_items:
        if not item.url or item.relevance_score < float(min_relevance):
            continue
        dk = _artifact_key(item.url) or canonicalize_url(item.url)
        if not dk or item.url in excluded_urls or dk in excluded_keys or dk in seen_keys:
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
        seen_keys.add(dk)
        eligible.append((item, age_h))

    if not eligible:
        return []

    # Cache-stable embedding text (stripped of volatile daily percentages/z-scores)
    cat_texts = [_catalyst_embedding_text(c) for c in catalysts]
    item_texts = [it.match_text() for it, _ in eligible]

    sim_mat: np.ndarray
    is_dense = False
    if embedding_engine is not None and getattr(embedding_engine, "enabled", False):
        dense_all, _ = embedding_engine.embed_texts(cat_texts + item_texts)
        if (
            dense_all is not None
            and dense_all.ndim == 2
            and dense_all.shape[0] == len(cat_texts) + len(item_texts)
            and dense_all.shape[1] > 0
        ):
            c_vecs = dense_all[: len(cat_texts)]
            i_vecs = dense_all[len(cat_texts) :]
            sim_mat = np.clip(c_vecs @ i_vecs.T, 0.0, 1.0)
            is_dense = True
        else:
            sp_all, _, _ = compute_tfidf_sparse(cat_texts + item_texts)
            sim_mat = sparse_cosine_similarity_matrix(sp_all[: len(cat_texts)], sp_all[len(cat_texts) :])
    else:
        sp_all, _, _ = compute_tfidf_sparse(cat_texts + item_texts)
        sim_mat = sparse_cosine_similarity_matrix(sp_all[: len(cat_texts)], sp_all[len(cat_texts) :])

    raw_candidates: list[tuple[float, MarketCatalyst, BotDBItem, float, list[str], float]] = []
    sem_only_floor = 0.68 if is_dense else 0.30

    for c_idx, cat in enumerate(catalysts):
        for i_idx, (item, age_h) in enumerate(eligible):
            if cat.catalyst_type == "ticker_anomaly" and age_h > float(eff_ticker_lookback):
                continue

            matched_ents, primary_hit = _match_catalyst_entities_in_item(cat, item)
            sem_sim = float(sim_mat[c_idx, i_idx])

            if cat.catalyst_type == "ticker_anomaly":
                if not matched_ents:
                    continue
                ent_pts = 32.0 if primary_hit else 20.0
                if len(matched_ents) >= 2:
                    ent_pts = min(38.0, ent_pts + 6.0)
                sem_pts = min(14.0, sem_sim * 18.0)
                recency_hl = 24.0
            else:
                if not matched_ents and sem_sim < sem_only_floor:
                    continue
                ent_pts = (26.0 if primary_hit else 16.0) if matched_ents else 0.0
                sem_pts = min(34.0, sem_sim * 42.0)
                recency_hl = 48.0

            rel_pts = 24.0 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))
            recency_pts = 16.0 * math.exp(-math.log(2.0) * (age_h / recency_hl))
            cat_pts = 10.0 * max(0.0, min(1.0, float(cat.catalyst_strength) / 100.0))
            ctx_score = round(min(100.0, ent_pts + sem_pts + rel_pts + recency_pts + cat_pts), 1)

            if ctx_score < float(min_context_score):
                continue
            raw_candidates.append((ctx_score, cat, item, age_h, matched_ents, sem_sim))

    raw_candidates.sort(key=lambda r: (r[0], r[2].relevance_score, -r[3]), reverse=True)

    results: list[CatalystContextMatch] = []
    persist_records: list[dict[str, Any]] = []
    used_item_keys: set[str] = set()
    per_cat_count: dict[str, int] = {}
    llm_checks = 0
    max_llm_checks = max(4, max_total_matches * 2)
    use_llm = llm_client is not None and llm_client.has_available_provider()
    now_iso = now.isoformat()

    for ctx_score, cat, item, age_h, matched_ents, sem_sim in raw_candidates:
        if len(results) >= max_total_matches:
            break
        if per_cat_count.get(cat.catalyst_id, 0) >= max_per_catalyst:
            continue
        ik = _artifact_key(item.url) or canonicalize_url(item.url)
        if ik in used_item_keys:
            continue
        alert_dedup_key = f"{cat.catalyst_id}:{ik}"
        if alert_dedup_key in prior_alerts:
            continue

        llm_verified: bool | None = None
        if use_llm and llm_checks < max_llm_checks:
            llm_checks += 1
            llm_verified, rationale = _verify_catalyst_context_with_llm(
                llm_client=llm_client,
                catalyst=cat,
                item=item,
                age_h=age_h,
                now_iso=now_iso,
            )
            if llm_verified is False:
                log.info(
                    "LLM rejected catalyst context [%s #%d] vs '%s': %s",
                    item.bot_name,
                    item.item_id,
                    cat.label[:50],
                    rationale,
                )
                continue

        used_item_keys.add(ik)
        per_cat_count[cat.catalyst_id] = per_cat_count.get(cat.catalyst_id, 0) + 1
        persist_records.append(
            {
                "dedup_key": alert_dedup_key,
                "catalyst_id": cat.catalyst_id,
                "url": item.url,
            }
        )
        results.append(
            CatalystContextMatch(
                catalyst_id=cat.catalyst_id,
                catalyst_type=cat.catalyst_type,
                catalyst_label=cat.label,
                catalyst_url=cat.url,
                catalyst_metric=_format_catalyst_metric(cat),
                catalyst_strength=cat.catalyst_strength,
                bot_name=item.bot_name,
                db_item_id=item.item_id,
                composite_id=item.composite_id,
                title=item.title,
                url=item.url,
                source=item.source,
                domain=item.domain,
                published_at=item.published_at or item.created_at,
                published_age_hours=round(age_h, 1),
                db_relevance_score=item.relevance_score,
                specific_tech=item.specific_tech,
                bottleneck_addressed=item.bottleneck_addressed,
                why_it_matters=item.why_it_matters,
                matched_entities=matched_ents[:5],
                semantic_similarity=round(sem_sim, 3),
                context_score=ctx_score,
                llm_verified=llm_verified,
            )
        )

    if state_store is not None and persist_records:
        state_store.record_catalyst_alerts(persist_records, surfaced_at_utc=now_iso)

    return [r.to_dict() for r in results]
