"""Phase 2 Layer L3 Dynamic Market-Wide Valuation Shock & Polymarket Catalyst Engine.

Zero extra pip dependencies (pure `requests` + stdlib + `numpy` — safe for 1 vCPU / 1 GB VPS)
and strictly external (zero circular leakage from upstream bot SQLite databases):

1. Dynamic Market-Wide Equity Valuation-Shock Detector (`collect_market_ticker_anomalies`):
   - Fetches sector benchmarks (`QQQ` broad tech, `SMH` semiconductors) FIRST so weekend and
     US-holiday cycles short-circuit immediately in 1 HTTP call (skipping all screener and
     trending requests when US markets are closed and no non-US tickers are pinned).
   - Resilient 3-tier `$0` market data chain (controlled via `MARKET_DATA_PROVIDER=auto|tradingview|yahoo`):
     1) Yahoo Finance JSON API (`query1` -> `query2` failover with browser headers).
     2) Yahoo Finance SSR HTML (`finance.yahoo.com`) SvelteKit parser when daily chart JSON is present.
     3) **TradingView Public US Equity Scanner (`scanner.tradingview.com/america/scan`)** automatic
        failover when Yahoo blocks datacenter IPs (`HTTP 429` + empty `/history/` SSR table):
        fetches `QQQ`/`SMH` benchmarks + market-wide US exchange gainers/losers (excluding illiquid
        OTC tickers), validates US market freshness via Yahoo `/quote/QQQ/` `regularMarketTime`
        (plus deterministic Sun/Mon-pre-open weekend guard), computes shrunk-beta idiosyncratic
        excess return & trailing-1m volatility z-score (`Volatility.M / 1.4`), and enriches only
        confirmed shocks with live Yahoo `/quote/{sym}/` headlines.
   - Pre-filters confirmed non-tech screener movers (supporting both Yahoo/Morningstar and
     TradingView/FactSet sector & industry taxonomies) before spending chart or headline budget.
   - Enforces an institutional market-cap floor (`MARKET_MIN_MARKET_CAP`, default $1B), a
     price/liquidity guard (`>= $5`, `>= $5M` daily dollar volume), and `EQUITY`/`stock` filtering
     to block penny stocks, ETFs, OTC pink sheets, and warrants.
   - Estimates Empirical-Bayes shrunk OLS beta (`beta` shrunk toward 1.0 over trailing 20d
     aligned bars on Yahoo, or shrunk `beta_1_year` on TradingView, clamped to `[0.3, 2.5]`),
     computes true beta-adjusted idiosyncratic excess return (`stock_pct - beta * bench_pct`),
     aligns non-US symbols (`2330.TW`, `6857.T`, etc.), normalizes intraday partial-day `rel_vol`,
     derives safe entity aliases, and leads `ExternalSignal.summary` with live headlines for
     Output 1 clustering.
2. Polymarket Tech/AI Odds-Shock Detector (`collect_polymarket_shocks`):
   - Queries Polymarket public Gamma `/events` endpoint (`https://gamma-api.polymarket.com/events`)
     using targeted tag-filtered lanes (`POLYMARKET_TAG_SLUGS`, default `tech,ai,science`) plus
     a global `/events` sweep, filtering closed/archived sub-markets, sports/crypto-price events,
     and near-settled deadline theta decay, labeling non-binary outcomes with `outcomes[0]`, and
     leading `ExternalSignal.summary` with market descriptions.
3. Entity-Catalyst Reverse Retrieval (`retrieve_catalyst_db_context`):
   - Matches active L3 market/Polymarket shocks against fresh high-conviction DB research
     (default <=72h for daily equity shocks; <=96h for Polymarket), capping DB loading BEFORE
     embedding, filtering automated GitHub CI/rolling build tags (`b13663`, `ciflow/*`, `-rc2`),
     caching BOTH accepted alerts and LLM rejections (`rej:{dedup_key}`) in `StateStore` so
     30-minute daemon cycles never re-burn LLM tokens on previously rejected pairs, and verifying
     causality via a dedicated catalyst LLM prompt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

import numpy as np
import requests

from src.external_collectors import _AUTO_RELEASE_TAG_RE, canonicalize_url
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

# Browser-like UA & headers used on dedicated no-429-retry Yahoo Finance session
YAHOO_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
YAHOO_BROWSER_HEADERS: dict[str, str] = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}
_YAHOO_HTML_HEADERS: dict[str, str] = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}
_YAHOO_API_HOSTS: tuple[str, str] = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)
_YAHOO_HTML_SCREENER_PAGES: tuple[tuple[str, str], ...] = (
    ("day_gainers", "https://finance.yahoo.com/markets/stocks/gainers/"),
    ("day_losers", "https://finance.yahoo.com/markets/stocks/losers/"),
    ("most_actives", "https://finance.yahoo.com/markets/stocks/most-active/"),
)
_YAHOO_HTML_TRENDING_URL = "https://finance.yahoo.com/markets/stocks/trending/"
_KNOWN_SCREENER_IDS = frozenset(
    {"day_gainers", "day_losers", "most_actives", "growth_technology_stocks"}
)
_MAX_YAHOO_HTML_CHARS = 3_500_000
_MAX_HTML_DAILY_BARS = 25
_MAX_HTML_CHART_CHECKS = 8

# TradingView public US equity scanner (cloud-IP friendly $0 fallback when Yahoo returns 429)
_TRADINGVIEW_AMERICA_SCAN_URL = "https://scanner.tradingview.com/america/scan"
_TRADINGVIEW_US_EXCHANGES = frozenset({"NASDAQ", "NYSE", "AMEX"})
_TRADINGVIEW_SCAN_COLUMNS: list[str] = [
    "name",
    "description",
    "exchange",
    "type",
    "close",
    "change",
    "volume",
    "relative_volume_10d_calc",
    "Volatility.D",
    "Volatility.M",
    "beta_1_year",
    "market_cap_basic",
    "sector",
    "industry",
    "update_mode",
]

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
# any dynamically discovered public company derives aliases automatically from its name
# and industry, and gets extra product codenames here when available).
TICKER_ENTITY_PROFILES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "NVDA": ("NVIDIA", ("nvidia", "blackwell", "rubin", "cuda", "nvlink", "gb200", "gb300"), ("gpu", "accelerator", "inference", "packaging")),
    "TSM": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
    "2330.TW": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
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

# Dual Yahoo (Morningstar/GICS) + TradingView (FactSet) industries mapping to core AI/hardware/deep-tech
_DIRECT_TECH_INDUSTRIES = frozenset(
    {
        # Yahoo Finance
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
        # TradingView / FactSet
        "electronic production equipment",
        "computer processing hardware",
        "computer peripherals",
        "computer communications",
        "telecommunications equipment",
        "electronic equipment/instruments",
        "electrical products",
    }
)

# Broader industries accepted dynamically when company name or live news shows deep-tech context
_CONDITIONAL_TECH_INDUSTRIES = frozenset(
    {
        # Yahoo Finance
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
        # TradingView / FactSet
        "packaged software",
        "internet software/services",
        "data processing services",
        "alternative power generation",
        "electric utilities",
        "industrial machinery",
        "medical specialties",
        "chemicals: specialty",
        "motor vehicles",
    }
)

_SEMI_HARDWARE_INDUSTRIES = frozenset(
    {
        "semiconductors",
        "semiconductor equipment & materials",
        "electronic components",
        "computer hardware",
        "communication equipment",
        "electronic production equipment",
        "computer processing hardware",
        "computer peripherals",
        "computer communications",
        "telecommunications equipment",
        "electronic equipment/instruments",
    }
)

_DIRECT_TECH_SECTORS = frozenset(
    {
        "technology",
        "electronic technology",
        "technology services",
    }
)

_SEMI_BENCHMARK_KNOWN_TICKERS = frozenset(
    {
        "NVDA", "TSM", "2330.TW", "6857.T", "8035.T", "6146.T", "000660.KS", "005930.KS",
        "ASML", "ASML.AS", "MU", "AVGO", "AMD", "INTC", "ARM", "ALAB", "CRDO",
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
        "finance",
        "consumer non-durables",
        "retail trade",
        "commercial services",
        "distribution services",
        "consumer services",
        "non-energy minerals",
    }
)

_NON_EQUITY_SYMBOL_RE = re.compile(
    r"(?:[=^]|-(?:USD|EUR|GBP|CAD|AUD|JPY|WT|WS|UN|RT|P[A-Z]?)$|\.(?:WS|WT|RT|U)$)",
    re.IGNORECASE,
)

# Corporate legal/share-class suffixes stripped when deriving entity aliases from company names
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

# Deep-tech/AI/hardware/energy/biotech/space text check for dynamic mover qualification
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

_EXCESS_METRIC_RE = re.compile(r"\(([+-]?\d+(?:\.\d+)?%\s+vs\s+[A-Z0-9.-]+(?:\s+β=\d+\.\d+)?)")
_POLY_OUTCOME_PREFIX_RE = re.compile(r"^Polymarket\s*\(([^,()%]+?)\s+(?:\d+%|n/a),")
_POLY_QUESTION_AFTER_PREFIX_RE = re.compile(r"^Polymarket\s*\([^)]*\)\s*:\s*(.+)$")
_VOLATILE_LABEL_PREFIX_RE = re.compile(
    r"^(?:Polymarket\s*\([^)]*\)\s*:\s*|\$[A-Z0-9.-]+\s*\([^)]*\)\s*(?:surges|drops)\s+[^:]*)",
    re.IGNORECASE,
)


class _SvelteKitFetchedExtractor(HTMLParser):
    """Zero-dependency stdlib parser for `<script type="application/json" data-sveltekit-fetched>` blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._in_script = False
        self._cur_url = ""
        self._buf: list[str] = []
        self.entries: list[tuple[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if "data-sveltekit-fetched" in attr_map:
            self._in_script = True
            self._cur_url = attr_map.get("data-url", "")
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script and data:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self._in_script = False
            raw = "".join(self._buf).strip()
            self._buf = []
            if not raw:
                return
            try:
                outer = json.loads(raw)
            except json.JSONDecodeError:
                return
            if not isinstance(outer, dict):
                return
            status = outer.get("status")
            if status is not None:
                try:
                    if int(status) != 200:
                        return
                except (TypeError, ValueError):
                    return
            body = outer.get("body")
            if isinstance(body, str):
                try:
                    body = json.loads(body)
                except json.JSONDecodeError:
                    return
            if isinstance(body, (dict, list)):
                self.entries.append((self._cur_url, body))


def _extract_sveltekit_fetched_json(html_text: str) -> list[tuple[str, Any]]:
    """Extract embedded `(data_url, decoded_json)` pairs from Yahoo Finance SvelteKit SSR HTML."""
    if not html_text or "data-sveltekit-fetched" not in html_text:
        return []
    parser = _SvelteKitFetchedExtractor()
    try:
        parser.feed(html_text[:_MAX_YAHOO_HTML_CHARS])
    except Exception:
        pass
    return parser.entries


def _is_automated_ci_release_url(url: str) -> bool:
    """Return True for automated GitHub CI/nightly/rolling build tags (e.g. llama.cpp `b13663`)."""
    parsed = urlsplit((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        return False
    m = re.search(r"/releases/tag/(.+)$", unquote(parsed.path or ""), re.IGNORECASE)
    if not m:
        return False
    return bool(_AUTO_RELEASE_TAG_RE.search(m.group(1).strip("/")))


def _yahoo_get(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
    timeout: int = 10,
) -> requests.Response:
    """Issue a Yahoo Finance GET with automatic `query1` -> `query2` host failover on 403/429/5xx."""
    last_resp: requests.Response | None = None
    last_exc: Exception | None = None
    for idx, host in enumerate(_YAHOO_API_HOSTS):
        url = f"{host}{path}"
        try:
            resp = session.get(url, params=params, timeout=timeout)
            last_resp = resp
            if resp.status_code == 200:
                return resp
            if resp.status_code in (403, 429, 500, 502, 503, 504) and idx < len(_YAHOO_API_HOSTS) - 1:
                continue
            return resp
        except Exception as exc:
            last_exc = exc
            if idx < len(_YAHOO_API_HOSTS) - 1:
                continue
            raise
    if last_resp is not None:
        return last_resp
    assert last_exc is not None
    raise last_exc


def _polite_html_delay(session: requests.Session) -> None:
    """Apply a brief polite delay between live `finance.yahoo.com` HTML fetches (zero cost in mock tests)."""
    if not isinstance(session, requests.Session):
        return
    try:
        delay = float(os.getenv("MARKET_HTML_DELAY_SECONDS", "0.35"))
    except ValueError:
        delay = 0.35
    if delay > 0.0:
        time.sleep(min(2.0, delay))


def _yahoo_get_html(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 14,
) -> tuple[str, int | None]:
    """Fetch a `finance.yahoo.com` SSR HTML page, following same-host canonical redirects while
    rejecting `/lookup/` symbol-not-found redirects and off-host consent/login walls."""
    _polite_html_delay(session)
    try:
        try:
            resp = session.get(
                url,
                params=params,
                headers=_YAHOO_HTML_HEADERS,
                timeout=timeout,
                allow_redirects=True,
            )
        except TypeError:
            resp = session.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            return "", resp.status_code

        final_url = str(getattr(resp, "url", "") or "").strip()
        if final_url:
            parsed_final = urlsplit(final_url)
            final_host = parsed_final.netloc.lower().removeprefix("www.")
            final_path = (parsed_final.path or "").lower()
            if final_host and final_host != "finance.yahoo.com":
                return "", 403
            if final_path.startswith("/lookup"):
                return "", 404

        return str(resp.text or ""), 200
    except Exception:
        return "", None


def _extract_yahoo_last_trade_utc(entries: list[tuple[str, Any]]) -> datetime | None:
    """Extract the latest regular-market trade timestamp from Yahoo `/quote/{sym}/` SSR payloads."""
    for _url, body in entries:
        if not isinstance(body, dict):
            continue
        qs = body.get("quoteSummary")
        if isinstance(qs, dict):
            res = qs.get("result") or []
            if res and isinstance(res[0], dict):
                price = res[0].get("price") or {}
                if isinstance(price, dict):
                    rmt = price.get("regularMarketTime")
                    if isinstance(rmt, dict):
                        rmt = rmt.get("raw")
                    if rmt is not None:
                        try:
                            ts = int(rmt)
                            if ts > 1_500_000_000:
                                return datetime.fromtimestamp(ts, tz=timezone.utc)
                        except (TypeError, ValueError):
                            pass
        spark = body.get("spark")
        if isinstance(spark, dict):
            for item in spark.get("result") or []:
                if not isinstance(item, dict):
                    continue
                for resp_obj in item.get("response") or []:
                    if not isinstance(resp_obj, dict):
                        continue
                    meta = resp_obj.get("meta") or {}
                    rmt = meta.get("regularMarketTime") if isinstance(meta, dict) else None
                    if rmt is not None:
                        try:
                            ts = int(rmt)
                            if ts > 1_500_000_000:
                                return datetime.fromtimestamp(ts, tz=timezone.utc)
                        except (TypeError, ValueError):
                            pass
                    ts_list = resp_obj.get("timestamp") or []
                    if ts_list:
                        try:
                            ts = int(ts_list[-1])
                            if ts > 1_500_000_000:
                                return datetime.fromtimestamp(ts, tz=timezone.utc)
                        except (TypeError, ValueError):
                            pass
    return None


def _fetch_us_market_last_trade_utc(
    session: requests.Session,
    bench_sym: str,
) -> datetime | None:
    """Probe `finance.yahoo.com/quote/{bench_sym}/` (verified HTTP 200 on cloud IPs) to get the
    exact last US regular-session close timestamp for holiday & weekend staleness detection."""
    enc = quote(bench_sym or "QQQ", safe="")
    html_text, status = _yahoo_get_html(session, f"https://finance.yahoo.com/quote/{enc}/", timeout=12)
    if status != 200 or not html_text:
        return None
    return _extract_yahoo_last_trade_utc(_extract_sveltekit_fetched_json(html_text))


def _is_obvious_us_weekend_stale(now_utc: datetime) -> bool:
    """Fallback guard when Yahoo quote HTML is unavailable: Sunday >= 09:00 UTC through
    Monday < 14:00 UTC is guaranteed >= 36h past Friday's 21:00 UTC US equity close."""
    wd = now_utc.weekday()
    if wd == 6 and now_utc.hour >= 9:
        return True
    if wd == 0 and now_utc.hour < 14:
        return True
    return False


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
    """Dynamically build `(display_name, entity_aliases, domain_keywords)` for ANY public company."""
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

    if base_accepted and clean_name.lower() != base.lower() and clean_name.lower() != sym.lower():
        _add_alias(clean_name)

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
    """Classify a discovery candidate into priority tiers before spending chart/enrichment calls."""
    src_set = sources or set()
    if sym in TICKER_ENTITY_PROFILES or sym in _SEMI_BENCHMARK_KNOWN_TICKERS:
        return 2
    if "growth_technology_stocks" in src_set or "fallback_bellwether" in src_set:
        return 2

    ind_low = (industry or "").strip().lower()
    sec_low = (sector or "").strip().lower()
    text = f"{company_name} {industry}"

    if ind_low in _DIRECT_TECH_INDUSTRIES or sec_low in _DIRECT_TECH_SECTORS:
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
        if sec_low in _DIRECT_TECH_SECTORS:
            return True
        return False

    if sec_low in _DIRECT_TECH_SECTORS:
        return True

    if sec_low in _EXCLUDED_NON_TECH_SECTORS:
        return False

    return bool(_TECH_DEEPTECH_TEXT_RE.search(combined_text))


def _parse_yahoo_chart_payload(
    raw_json: Any,
) -> tuple[list[tuple[int, str, float, float]], dict[str, Any]]:
    """Parse Yahoo Finance `/v8/finance/chart` JSON (from direct API or SvelteKit SSR HTML)."""
    chart = raw_json.get("chart") if isinstance(raw_json, dict) else {}
    results = chart.get("result") if isinstance(chart, dict) else None
    if not results or not isinstance(results[0], dict):
        return [], {}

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

    return bars, meta


def _is_daily_yahoo_chart(
    data_url: str,
    meta: dict[str, Any],
    bars: list[tuple[int, str, float, float]],
) -> tuple[bool, int]:
    """Return `(is_daily, distinct_trading_dates)` and reject intraday/weekly/monthly charts."""
    gran = str(meta.get("dataGranularity") or "").strip().lower()
    if gran and gran != "1d":
        return False, 0

    if data_url:
        q_params = parse_qs(urlsplit(data_url).query)
        for raw_iv in q_params.get("interval", []):
            iv = str(raw_iv or "").strip().lower()
            if iv and iv != "1d":
                return False, 0

    distinct_dates = len({b[1] for b in bars})
    if len(bars) >= 2 and distinct_dates < 2:
        return False, 0
    if len(bars) >= 4 and distinct_dates < max(2, len(bars) // 2):
        return False, 0

    if len(bars) >= 2:
        diffs = [
            float(bars[i][0] - bars[i - 1][0])
            for i in range(1, len(bars))
            if bars[i][0] > bars[i - 1][0]
        ]
        if not diffs:
            return False, 0
        med_gap = _median(diffs)
        if med_gap < 43200.0 or med_gap > 388800.0:
            return False, 0

    return True, distinct_dates


def _fetch_yahoo_chart_bars_via_html(
    session: requests.Session,
    sym: str,
    now_utc: datetime | None = None,
) -> tuple[list[tuple[int, str, float, float]], dict[str, Any], int | None]:
    """Scrape 1-month daily OHLCV bars from `finance.yahoo.com/quote/{sym}/history/` SvelteKit SSR HTML."""
    now = now_utc or datetime.now(timezone.utc)
    p2 = int(now.timestamp())
    p1 = int((now - timedelta(days=35)).timestamp())
    enc_sym = quote(sym, safe="")
    url = f"https://finance.yahoo.com/quote/{enc_sym}/history/"
    html_text, status = _yahoo_get_html(
        session,
        url,
        params={"period1": p1, "period2": p2, "frequency": "1d"},
        timeout=14,
    )
    if status != 200 or not html_text:
        return [], {}, status

    best_bars: list[tuple[int, str, float, float]] = []
    best_meta: dict[str, Any] = {}
    best_distinct_dates = 0
    for data_url, body in _extract_sveltekit_fetched_json(html_text):
        if not isinstance(body, dict) or "chart" not in body:
            continue
        bars, meta = _parse_yahoo_chart_payload(body)
        meta_sym = str(meta.get("symbol") or "").strip().upper()
        if meta_sym and meta_sym != sym.upper():
            continue
        is_daily, distinct_dates = _is_daily_yahoo_chart(data_url, meta, bars)
        if not is_daily:
            continue
        if (distinct_dates, len(bars)) > (best_distinct_dates, len(best_bars)):
            best_distinct_dates = distinct_dates
            best_bars = bars
            best_meta = meta
        elif not best_meta and meta and f"/{sym.upper()}" in data_url.upper():
            best_meta = meta

    if len(best_bars) > _MAX_HTML_DAILY_BARS:
        best_bars = best_bars[-_MAX_HTML_DAILY_BARS:]

    return best_bars, best_meta, 200


def _fetch_yahoo_chart_bars(
    session: requests.Session,
    sym: str,
    prefer_html: bool = False,
    now_utc: datetime | None = None,
) -> tuple[list[tuple[int, str, float, float]], dict[str, Any], int | None, str, bool]:
    """Fetch 1-month daily OHLCV bars from Yahoo Finance JSON API with automatic SSR HTML fallback.

    Returns `(bars, meta, http_status, error_msg, used_html)`.
    """
    if prefer_html:
        h_bars, h_meta, h_code = _fetch_yahoo_chart_bars_via_html(session, sym, now_utc=now_utc)
        if h_bars:
            return h_bars, h_meta, 200, "", True
        if h_code in (403, 429):
            return [], {}, h_code, redact_secrets(f"{sym} HTML HTTP {h_code}"), True
        if h_code == 200:
            return [], h_meta, 200, redact_secrets(f"{sym} HTML 0 daily bars"), True
        return [], {}, h_code, redact_secrets(f"{sym} HTML HTTP {h_code or 'err'}"), True

    try:
        resp = _yahoo_get(
            session,
            f"/v8/finance/chart/{sym}",
            params={"range": "1mo", "interval": "1d"},
            timeout=10,
        )
        if resp.status_code == 200:
            bars, meta = _parse_yahoo_chart_payload(resp.json())
            return bars, meta, 200, "", False

        err_msg = redact_secrets(f"{sym} HTTP {resp.status_code}")
        if resp.status_code in (403, 429):
            h_bars, h_meta, h_code = _fetch_yahoo_chart_bars_via_html(session, sym, now_utc=now_utc)
            if h_bars:
                return h_bars, h_meta, 200, "", True
            h_detail = f"HTTP {h_code}" if h_code and h_code != 200 else ("0 daily bars" if h_code == 200 else "err")
            err_msg = redact_secrets(f"{sym} HTTP {resp.status_code} (html={h_detail})")
        return [], {}, resp.status_code, err_msg, False
    except Exception as exc:
        return [], {}, None, redact_secrets(repr(exc)), False


def _bars_to_benchmark_series(
    bars: list[tuple[int, str, float, float]],
) -> list[tuple[int, str, float]]:
    """Convert `(ts, date_str, close, vol)` bars into sorted `[(ts, date_str, pct_return), ...]`."""
    out: list[tuple[int, str, float]] = []
    for idx in range(1, len(bars)):
        prev_c = bars[idx - 1][2]
        curr_c = bars[idx][2]
        if prev_c > 0.0:
            out.append((bars[idx][0], bars[idx][1], ((curr_c - prev_c) / prev_c) * 100.0))
    return out


def _lookup_benchmark_return(
    bar_ts: int,
    bar_date: str,
    bench_series: list[tuple[int, str, float]],
    bench_by_date: dict[str, tuple[int, float]],
    is_non_us: bool,
) -> float | None:
    """Align a stock bar to its benchmark return without timezone look-ahead or silent bypass."""
    exact = bench_by_date.get(bar_date)
    if not is_non_us:
        return exact[1] if exact is not None else None

    if exact is not None and exact[0] <= bar_ts + 7200:
        return exact[1]

    max_lag_sec = 4 * 86400 + 43200
    for b_ts, b_date, b_ret in reversed(bench_series):
        if b_ts <= bar_ts + 7200 or b_date < bar_date:
            if (bar_ts - b_ts) <= max_lag_sec:
                return b_ret
            break
    return None


def _estimate_intraday_volume_fraction(
    chart_meta: dict[str, Any],
    latest_bar_ts: int,
    now_utc: datetime,
) -> float:
    """Estimate expected cumulative daily volume fraction `[0.20, 1.00]` for in-progress intraday bars."""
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


def _extract_raw_yahoo_num(val: Any) -> float | None:
    """Extract numeric float from either a raw scalar or Yahoo's `{"raw": 123.4, "fmt": "..."}` dict."""
    if isinstance(val, dict):
        val = val.get("raw")
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _ingest_screener_quotes(
    quotes: list[Any],
    source_tag: str,
    candidates: dict[str, dict[str, Any]],
    min_market_cap: float,
    min_pct_move: float,
    max_bar_age_hours: float,
    now_utc: datetime,
) -> None:
    """Filter and merge Yahoo screener quote dicts (both raw API and formatted SSR shapes)."""
    for q in quotes:
        if not isinstance(q, dict):
            continue
        qtype = str(q.get("quoteType") or "").strip().upper()
        if qtype and qtype != "EQUITY":
            continue
        sym = _is_candidate_equity_symbol(q.get("symbol"))
        if not sym:
            continue

        mcap_val = _extract_raw_yahoo_num(q.get("marketCap"))
        if mcap_val is not None and mcap_val < float(min_market_cap):
            continue

        pct_val = _extract_raw_yahoo_num(q.get("regularMarketChangePercent"))
        if pct_val is not None and abs(pct_val) < float(min_pct_move) * 0.85:
            continue

        mkt_time = _extract_raw_yahoo_num(q.get("regularMarketTime"))
        if mkt_time is not None:
            try:
                bar_dt = datetime.fromtimestamp(int(mkt_time), tz=timezone.utc)
                if (now_utc - bar_dt).total_seconds() / 3600.0 > float(max_bar_age_hours):
                    continue
            except (TypeError, ValueError, OSError):
                pass

        company = str(q.get("longName") or q.get("shortName") or "").strip()
        sector = str(q.get("sectorDisp") or q.get("sector") or "").strip()
        industry = str(q.get("industryDisp") or q.get("industry") or "").strip()

        if _screener_tech_tier(sym, company, sector, industry, {source_tag}) == 0:
            continue

        rel_vol_est: float | None = None
        reg_vol = _extract_raw_yahoo_num(q.get("regularMarketVolume")) or 0.0
        avg_vol = (
            _extract_raw_yahoo_num(q.get("averageDailyVolume3Month"))
            or _extract_raw_yahoo_num(q.get("averageDailyVolume10Day"))
            or 0.0
        )
        if reg_vol > 0.0 and avg_vol > 0.0:
            rel_vol_est = reg_vol / avg_vol

        rec = candidates.get(sym)
        if rec is None:
            candidates[sym] = {
                "symbol": sym,
                "company_name": company,
                "sector": sector,
                "industry": industry,
                "market_cap": mcap_val,
                "screener_pct": pct_val,
                "screener_rel_vol": rel_vol_est,
                "sources": {source_tag},
                "pinned": False,
            }
        else:
            rec["sources"].add(source_tag)
            if company and not rec["company_name"]:
                rec["company_name"] = company
            if sector and not rec["sector"]:
                rec["sector"] = sector
            if industry and not rec["industry"]:
                rec["industry"] = industry
            if mcap_val is not None and rec["market_cap"] is None:
                rec["market_cap"] = mcap_val
            if pct_val is not None and (
                rec["screener_pct"] is None or abs(pct_val) > abs(rec["screener_pct"])
            ):
                rec["screener_pct"] = pct_val
            if rel_vol_est is not None and (
                rec["screener_rel_vol"] is None or rel_vol_est > rec["screener_rel_vol"]
            ):
                rec["screener_rel_vol"] = rel_vol_est


def _discover_yahoo_movers_via_html(
    session: requests.Session,
    include_trending: bool,
    min_market_cap: float,
    min_pct_move: float,
    max_bar_age_hours: float,
    now_utc: datetime,
) -> tuple[dict[str, dict[str, Any]], list[str], bool, bool]:
    """Scrape `finance.yahoo.com/markets/stocks/{gainers,losers,most-active,trending}/` SSR HTML."""
    candidates: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    screener_ok_count = 0
    rate_limited = False

    for scr_id, page_url in _YAHOO_HTML_SCREENER_PAGES:
        html_text, status = _yahoo_get_html(session, page_url, timeout=14)
        if status in (403, 429):
            msg = redact_secrets(f"html screener {scr_id} HTTP {status}")
            log.warning("Yahoo HTML screener rate-limited/blocked: %s", msg)
            errors.append(msg)
            rate_limited = True
            break
        if status != 200 or not html_text:
            errors.append(redact_secrets(f"html screener {scr_id} HTTP {status}"))
            continue
        found_quotes = False
        for data_url, body in _extract_sveltekit_fetched_json(html_text):
            if not isinstance(body, dict):
                continue
            fin = body.get("finance") if isinstance(body.get("finance"), dict) else {}
            res_list = fin.get("result") if isinstance(fin, dict) else None
            if not res_list or not isinstance(res_list[0], dict):
                continue
            res0 = res_list[0]
            quotes = res0.get("quotes")
            res_name = str(res0.get("canonicalName") or res0.get("id") or "").strip().lower()
            is_screener_payload = (
                "screener" in data_url.lower()
                or "predefined" in data_url.lower()
                or res_name in _KNOWN_SCREENER_IDS
            )
            if isinstance(quotes, list) and is_screener_payload:
                found_quotes = True
                _ingest_screener_quotes(
                    quotes=quotes,
                    source_tag=scr_id,
                    candidates=candidates,
                    min_market_cap=min_market_cap,
                    min_pct_move=min_pct_move,
                    max_bar_age_hours=max_bar_age_hours,
                    now_utc=now_utc,
                )
        if found_quotes:
            screener_ok_count += 1

    if include_trending and not rate_limited:
        html_text, status = _yahoo_get_html(session, _YAHOO_HTML_TRENDING_URL, timeout=14)
        if status in (403, 429):
            errors.append(redact_secrets(f"html trending HTTP {status}"))
            rate_limited = True
        elif status == 200 and html_text:
            added_trending = 0
            for data_url, body in _extract_sveltekit_fetched_json(html_text):
                if not isinstance(body, dict):
                    continue
                fin = body.get("finance") if isinstance(body.get("finance"), dict) else {}
                res_list = fin.get("result") if isinstance(fin, dict) else None
                if not res_list or not isinstance(res_list[0], dict):
                    continue
                quotes = res_list[0].get("quotes")
                if not isinstance(quotes, list):
                    continue
                if "trending" in data_url.lower() or "screener" in data_url.lower():
                    for q in quotes:
                        if not isinstance(q, dict):
                            continue
                        qtype = str(q.get("quoteType") or "").strip().upper()
                        if qtype and qtype != "EQUITY":
                            continue
                        sym = _is_candidate_equity_symbol(q.get("symbol"))
                        if not sym:
                            continue
                        mcap_val = _extract_raw_yahoo_num(q.get("marketCap"))
                        if mcap_val is not None and mcap_val < float(min_market_cap):
                            continue
                        company = str(q.get("longName") or q.get("shortName") or "").strip()
                        sector = str(q.get("sectorDisp") or q.get("sector") or "").strip()
                        industry = str(q.get("industryDisp") or q.get("industry") or "").strip()
                        if _screener_tech_tier(sym, company, sector, industry, {"trending_us"}) == 0:
                            continue
                        if sym not in candidates:
                            candidates[sym] = {
                                "symbol": sym,
                                "company_name": company,
                                "sector": sector,
                                "industry": industry,
                                "market_cap": mcap_val,
                                "screener_pct": _extract_raw_yahoo_num(q.get("regularMarketChangePercent")),
                                "screener_rel_vol": None,
                                "sources": {"trending_us"},
                                "pinned": False,
                            }
                        else:
                            candidates[sym]["sources"].add("trending_us")
                        added_trending += 1
                        if added_trending >= 12:
                            break
                if added_trending >= 12:
                    break

    return candidates, errors, (screener_ok_count > 0), rate_limited


def discover_yahoo_market_movers(
    session: requests.Session,
    screener_ids: tuple[str, ...] = DEFAULT_YAHOO_SCREENERS,
    include_trending: bool = True,
    min_market_cap: float = 1_000_000_000.0,
    min_pct_move: float = 3.5,
    max_bar_age_hours: float = 36.0,
    prefer_html: bool = False,
    now_utc: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str], bool, bool]:
    """Discover equity valuation movers market-wide via Yahoo Finance screeners + trending US."""
    now = now_utc or datetime.now(timezone.utc)
    if prefer_html:
        html_cands, html_errs, html_ok, html_rl = _discover_yahoo_movers_via_html(
            session=session,
            include_trending=include_trending,
            min_market_cap=min_market_cap,
            min_pct_move=min_pct_move,
            max_bar_age_hours=max_bar_age_hours,
            now_utc=now,
        )
        return html_cands, html_errs, html_rl, html_ok

    candidates: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    rate_limited = False
    screener_auth_blocked = False
    screener_ok_count = 0

    for scr_id in screener_ids:
        if rate_limited or screener_auth_blocked:
            break
        try:
            resp = _yahoo_get(
                session,
                "/v1/finance/screener/predefined/saved",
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
            _ingest_screener_quotes(
                quotes=quotes,
                source_tag=scr_id,
                candidates=candidates,
                min_market_cap=min_market_cap,
                min_pct_move=min_pct_move,
                max_bar_age_hours=max_bar_age_hours,
                now_utc=now,
            )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Yahoo screener %s exception: %s", scr_id, safe_exc)
            errors.append(safe_exc)

    if include_trending and not rate_limited:
        try:
            resp = _yahoo_get(
                session,
                "/v1/finance/trending/US",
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
                        if sym not in candidates:
                            candidates[sym] = {
                                "symbol": sym,
                                "company_name": "",
                                "sector": "",
                                "industry": "",
                                "market_cap": None,
                                "screener_pct": None,
                                "screener_rel_vol": None,
                                "sources": {"trending_us"},
                                "pinned": False,
                            }
                        else:
                            candidates[sym]["sources"].add("trending_us")
                        added_trending += 1
                        if added_trending >= 12:
                            break
            else:
                errors.append(redact_secrets(f"trending/US HTTP {resp.status_code}"))
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Yahoo trending/US exception: %s", safe_exc)
            errors.append(safe_exc)

    if screener_ok_count == 0 and (rate_limited or screener_auth_blocked):
        html_cands, _html_errs, html_ok, html_rl = _discover_yahoo_movers_via_html(
            session=session,
            include_trending=include_trending,
            min_market_cap=min_market_cap,
            min_pct_move=min_pct_move,
            max_bar_age_hours=max_bar_age_hours,
            now_utc=now,
        )
        if html_ok:
            for sym, rec in html_cands.items():
                if sym not in candidates:
                    candidates[sym] = rec
                else:
                    candidates[sym]["sources"].update(rec["sources"])
            return candidates, [], html_rl, True

    return candidates, errors, rate_limited, (screener_ok_count > 0)


def _enrich_ticker_via_yahoo_html(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
) -> tuple[dict[str, Any], list[str], bool]:
    """Scrape company metadata (`sector`, `industry`, `longName`) and live headlines from Yahoo quote HTML."""
    enc_sym = quote(sym, safe="")
    html_text, status = _yahoo_get_html(session, f"https://finance.yahoo.com/quote/{enc_sym}/", timeout=14)
    if status in (403, 429):
        return {}, [], True
    if status != 200 or not html_text:
        return {}, [], False

    meta: dict[str, Any] = {}
    news_titles: list[str] = []
    seen_t: set[str] = set()

    def _add_title(raw_title: Any, pub_raw: Any = None) -> None:
        title = " ".join(str(raw_title or "").split()).strip()
        if not title or len(title) < 12 or title.lower() in seen_t:
            return
        if pub_raw is not None:
            try:
                if isinstance(pub_raw, (int, float)):
                    pub_dt = datetime.fromtimestamp(int(pub_raw), tz=timezone.utc)
                else:
                    pub_dt = datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00"))
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                if (now_utc - pub_dt).total_seconds() / 3600.0 > 72.0:
                    return
            except Exception:
                pass
        seen_t.add(title.lower())
        news_titles.append(title[:160])

    for _data_url, body in _extract_sveltekit_fetched_json(html_text):
        if not isinstance(body, dict):
            continue
        qs = body.get("quoteSummary")
        if isinstance(qs, dict):
            res_list = qs.get("result") or []
            if res_list and isinstance(res_list[0], dict):
                r0 = res_list[0]
                prof = r0.get("assetProfile") or r0.get("summaryProfile") or {}
                price = r0.get("price") or {}
                qtype_mod = r0.get("quoteType") or {}
                if isinstance(prof, dict):
                    sec = str(prof.get("sectorDisp") or prof.get("sector") or "").strip()
                    ind = str(prof.get("industryDisp") or prof.get("industry") or "").strip()
                    if sec and not meta.get("sector"):
                        meta["sector"] = sec
                    if ind and not meta.get("industry"):
                        meta["industry"] = ind
                if isinstance(price, dict):
                    cname = str(price.get("longName") or price.get("shortName") or "").strip()
                    if cname and not meta.get("company_name"):
                        meta["company_name"] = cname
                    qt = str(price.get("quoteType") or "").strip().upper()
                    if qt and not meta.get("quote_type"):
                        meta["quote_type"] = qt
                if isinstance(qtype_mod, dict):
                    cname = str(qtype_mod.get("longName") or qtype_mod.get("shortName") or "").strip()
                    if cname and not meta.get("company_name"):
                        meta["company_name"] = cname
                    qt = str(qtype_mod.get("quoteType") or "").strip().upper()
                    if qt and not meta.get("quote_type"):
                        meta["quote_type"] = qt
        qt_top = body.get("quoteType")
        if isinstance(qt_top, dict):
            res_list = qt_top.get("result") or []
            if res_list and isinstance(res_list[0], dict):
                r0 = res_list[0]
                cname = str(r0.get("longName") or r0.get("shortName") or "").strip()
                if cname and not meta.get("company_name"):
                    meta["company_name"] = cname
                qt = str(r0.get("quoteType") or "").strip().upper()
                if qt and not meta.get("quote_type"):
                    meta["quote_type"] = qt
        data_obj = body.get("data")
        if isinstance(data_obj, dict):
            for stream_key in ("tickerStream", "main", "newsStream"):
                st_obj = data_obj.get(stream_key)
                if isinstance(st_obj, dict):
                    for item in st_obj.get("stream") or []:
                        if not isinstance(item, dict):
                            continue
                        content = item.get("content") if isinstance(item.get("content"), dict) else item
                        _add_title(content.get("title"), content.get("pubDate") or content.get("providerPublishTime"))
                        if len(news_titles) >= 4:
                            break
        if isinstance(body.get("news"), list):
            for art in body["news"]:
                if isinstance(art, dict):
                    _add_title(art.get("title"), art.get("providerPublishTime") or art.get("pubDate"))
                    if len(news_titles) >= 4:
                        break

    return meta, news_titles[:4], False


def _enrich_ticker_via_yahoo_search(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
    prefer_html: bool = False,
) -> tuple[dict[str, Any], list[str], bool]:
    """Fetch canonical company metadata (`sector`, `industry`, `longname`) and live news headlines."""
    if prefer_html:
        return _enrich_ticker_via_yahoo_html(session, sym, now_utc)
    try:
        resp = _yahoo_get(
            session,
            "/v1/finance/search",
            params={"q": sym, "quotesCount": 3, "newsCount": 5},
            timeout=10,
        )
        if resp.status_code in (403, 429):
            return _enrich_ticker_via_yahoo_html(session, sym, now_utc)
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


def _tv_post_scan(
    session: requests.Session,
    payload: dict[str, Any],
    timeout: int = 12,
) -> tuple[list[dict[str, Any]], int | None, str]:
    """Issue a lightweight JSON POST to TradingView's public `/america/scan` endpoint."""
    post_fn = getattr(session, "post", None)
    if not callable(post_fn):
        return [], None, "session has no post()"
    try:
        resp = post_fn(_TRADINGVIEW_AMERICA_SCAN_URL, json=payload, timeout=timeout)
        if resp.status_code != 200:
            return [], resp.status_code, redact_secrets(f"tradingview HTTP {resp.status_code}")
        raw = resp.json()
        rows = raw.get("data") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            return [], 200, ""
        parsed: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            vals = row.get("d")
            if not isinstance(vals, list) or len(vals) < len(_TRADINGVIEW_SCAN_COLUMNS):
                continue
            item = dict(zip(_TRADINGVIEW_SCAN_COLUMNS, vals))
            item["_tv_symbol"] = str(row.get("s") or "")
            parsed.append(item)
        return parsed, 200, ""
    except Exception as exc:
        return [], None, redact_secrets(repr(exc))


def _collect_market_anomalies_via_tradingview(
    session: requests.Session,
    pinned_tickers: list[str],
    use_dynamic: bool,
    min_pct_move: float,
    eff_min_excess: float,
    min_return_z: float,
    min_rel_volume: float,
    eff_min_mcap: float,
    eff_min_dollar_vol: float,
    max_bar_age_hours: float,
    max_items: int,
    min_std_floor: float,
    eff_broad_bench: str | None,
    eff_semi_bench: str | None,
    now_utc: datetime,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Cloud-IP friendly `$0` market-wide equity valuation shock detector via TradingView Scanner.

    Used automatically whenever Yahoo Finance returns HTTP 403/429 and empty SSR `/history/` tables.
    """
    now_iso = now_utc.isoformat()
    broad_sym = eff_broad_bench or "QQQ"
    semi_sym = eff_semi_bench or "SMH"

    # 1. Verify US market freshness so weekend/holiday snapshots short-circuit cleanly as `0(ok)`
    last_trade_dt = _fetch_us_market_last_trade_utc(session, broad_sym)
    if last_trade_dt is not None:
        bar_age_h = max(0.0, (now_utc - last_trade_dt).total_seconds() / 3600.0)
        if bar_age_h > float(max_bar_age_hours):
            return [], [], CollectorStatus(
                "market_anomaly",
                True,
                "ok",
                0,
                "discovered=0, market_closed_stale_benchmark, mode=tradingview",
            )
    else:
        if _is_obvious_us_weekend_stale(now_utc):
            return [], [], CollectorStatus(
                "market_anomaly",
                True,
                "ok",
                0,
                "discovered=0, market_closed_stale_benchmark, mode=tradingview",
            )
        bar_age_h = 1.0

    # 2. Fetch QQQ & SMH benchmark daily returns in 1 tiny POST
    bench_tickers = list(
        dict.fromkeys(
            f"{ex}:{sym}"
            for sym in (broad_sym, semi_sym)
            if sym
            for ex in ("NASDAQ", "NYSE", "AMEX")
        )
    )
    bench_rows, b_code, b_err = _tv_post_scan(
        session,
        {"symbols": {"tickers": bench_tickers}, "columns": _TRADINGVIEW_SCAN_COLUMNS},
    )
    if b_code != 200:
        return [], [], CollectorStatus("market_anomaly", True, "error", 0, b_err or f"tradingview HTTP {b_code}")

    bench_pct_map: dict[str, float] = {}
    for br in bench_rows:
        sym = str(br.get("name") or "").strip().upper()
        chg = br.get("change")
        if sym and chg is not None and sym not in bench_pct_map:
            try:
                bench_pct_map[sym] = float(chg)
            except (TypeError, ValueError):
                pass

    # 3. Discover US market-wide gainers & losers (and/or pinned symbols)
    rows_by_sym: dict[str, tuple[dict[str, Any], bool]] = {}
    errors: list[str] = []

    if use_dynamic:
        scan_specs = (
            (
                [
                    {"left": "type", "operation": "equal", "right": "stock"},
                    {"left": "market_cap_basic", "operation": "greater", "right": float(eff_min_mcap)},
                    {"left": "close", "operation": "greater", "right": 5},
                    {"left": "change", "operation": "greater", "right": float(min_pct_move)},
                ],
                {"sortBy": "change", "sortOrder": "desc"},
            ),
            (
                [
                    {"left": "type", "operation": "equal", "right": "stock"},
                    {"left": "market_cap_basic", "operation": "greater", "right": float(eff_min_mcap)},
                    {"left": "close", "operation": "greater", "right": 5},
                    {"left": "change", "operation": "less", "right": -float(min_pct_move)},
                ],
                {"sortBy": "change", "sortOrder": "asc"},
            ),
        )
        for flt, sort_spec in scan_specs:
            m_rows, m_code, m_err = _tv_post_scan(
                session,
                {
                    "filter": flt,
                    "columns": _TRADINGVIEW_SCAN_COLUMNS,
                    "sort": sort_spec,
                    "range": [0, 60],
                },
            )
            if m_code != 200:
                if m_err:
                    errors.append(m_err)
                continue
            for r in m_rows:
                sym = _is_candidate_equity_symbol(r.get("name"))
                if not sym:
                    continue
                exch = str(r.get("exchange") or "").strip().upper()
                if exch not in _TRADINGVIEW_US_EXCHANGES:
                    continue
                if sym not in rows_by_sym:
                    rows_by_sym[sym] = (r, False)

    if pinned_tickers:
        us_pinned = [s for s in pinned_tickers if "." not in s][:20]
        if us_pinned:
            pin_tv_syms = [f"{ex}:{s}" for s in us_pinned for ex in ("NASDAQ", "NYSE", "AMEX")]
            p_rows, p_code, p_err = _tv_post_scan(
                session,
                {"symbols": {"tickers": pin_tv_syms}, "columns": _TRADINGVIEW_SCAN_COLUMNS},
            )
            if p_code != 200 and p_err:
                errors.append(p_err)
            for r in p_rows:
                sym = _is_candidate_equity_symbol(r.get("name"))
                if sym:
                    rows_by_sym[sym] = (r, True)

    discovered_count = len(rows_by_sym)
    if not rows_by_sym:
        if errors:
            return [], [], CollectorStatus("market_anomaly", True, "error", 0, "; ".join(errors[:2]))
        return [], [], CollectorStatus(
            "market_anomaly", True, "ok", 0, "discovered=0, shocks=0, mode=tradingview"
        )

    # 4. Compute shrunk-beta idiosyncratic excess returns & volatility-normalized z-scores
    scored_candidates: list[dict[str, Any]] = []
    checked = 0
    for sym, (row, is_pinned) in rows_by_sym.items():
        try:
            close_p = float(row.get("close") or 0.0)
            pct_change = float(row.get("change"))
            vol = float(row.get("volume") or 0.0)
        except (TypeError, ValueError):
            continue
        if close_p <= 0.0:
            continue
        checked += 1

        if not is_pinned:
            if close_p < 5.0 or (close_p * vol) < float(eff_min_dollar_vol):
                continue

        company_name = str(row.get("description") or "").strip()
        sector = str(row.get("sector") or "").strip()
        industry = str(row.get("industry") or "").strip()

        if not is_pinned and _screener_tech_tier(sym, company_name, sector, industry, set()) == 0:
            continue

        abs_pct = abs(pct_change)
        if abs_pct < float(min_pct_move):
            continue

        is_semi = (
            sym in _SEMI_BENCHMARK_KNOWN_TICKERS
            or industry.lower() in _SEMI_HARDWARE_INDUSTRIES
        )
        bench_sym = (
            semi_sym
            if (is_semi and semi_sym in bench_pct_map)
            else (broad_sym if broad_sym in bench_pct_map else (semi_sym if semi_sym in bench_pct_map else ""))
        )
        bench_pct = bench_pct_map.get(bench_sym) if bench_sym else None

        raw_beta = row.get("beta_1_year")
        beta = 1.0
        if raw_beta is not None:
            try:
                beta = max(0.3, min(2.5, 0.75 * float(raw_beta) + 0.25 * 1.0))
            except (TypeError, ValueError):
                beta = 1.0
        beta = round(beta, 2)

        excess_pct: float | None = (pct_change - beta * bench_pct) if bench_pct is not None else None
        if excess_pct is not None and abs(excess_pct) < float(eff_min_excess):
            continue

        # TradingView Volatility.M is trailing 1-month average daily range (%); divide by 1.4
        # to approximate daily close-to-close sigma without self-contaminating on today's shock.
        vol_m = row.get("Volatility.M")
        est_std = 2.5
        if vol_m is not None:
            try:
                vm_f = float(vol_m)
                if vm_f > 0.0:
                    est_std = max(float(min_std_floor), vm_f / 1.4)
            except (TypeError, ValueError):
                pass
        target_move = excess_pct if excess_pct is not None else pct_change
        return_z = target_move / est_std

        raw_rel_vol = row.get("relative_volume_10d_calc")
        try:
            rel_vol = float(raw_rel_vol) if raw_rel_vol is not None and float(raw_rel_vol) > 0.0 else 1.0
        except (TypeError, ValueError):
            rel_vol = 1.0

        if abs(return_z) < float(min_return_z) and rel_vol < float(min_rel_volume):
            continue

        mcap_val: float | None = None
        if row.get("market_cap_basic") is not None:
            try:
                mcap_val = float(row["market_cap_basic"])
            except (TypeError, ValueError):
                mcap_val = None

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
        scored_candidates.append(
            {
                "sym": sym,
                "is_pinned": is_pinned,
                "company_name": company_name,
                "sector": sector,
                "industry": industry,
                "mcap": mcap_val,
                "pct_change": pct_change,
                "bench_sym": bench_sym,
                "excess_pct": excess_pct,
                "return_z": return_z,
                "rel_vol": rel_vol,
                "beta": beta,
                "driver_move": driver_move,
                "strength": strength,
                "tier": _screener_tech_tier(sym, company_name, sector, industry, set()),
            }
        )

    scored_candidates.sort(
        key=lambda c: (c["tier"], c["strength"], c["driver_move"]),
        reverse=True,
    )

    # 5. Enrich ONLY top confirmed shocks via Yahoo quote SSR HTML (for live news headlines)
    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    enrich_limit = min(max_items, _MAX_HTML_CHART_CHECKS)
    html_rate_limited = False
    obs_dt = last_trade_dt or now_utc
    day_tag = obs_dt.strftime("%Y%m%d")
    age_h = max(1.0, min(48.0, bar_age_h if bar_age_h > 0.0 else 1.0))

    for cand in scored_candidates[: max(enrich_limit, 12)]:
        if len(catalysts) >= max_items:
            break
        sym = cand["sym"]
        company_name = cand["company_name"]
        sector = cand["sector"]
        industry = cand["industry"]
        news_titles: list[str] = []

        if not html_rate_limited and len(catalysts) < enrich_limit:
            q_meta, news_titles, s_rl = _enrich_ticker_via_yahoo_html(session, sym, now_utc)
            if s_rl:
                html_rate_limited = True
            else:
                if q_meta.get("company_name"):
                    company_name = q_meta["company_name"]
                if q_meta.get("sector"):
                    sector = q_meta["sector"]
                if q_meta.get("industry"):
                    industry = q_meta["industry"]

        if not cand["is_pinned"]:
            if not _is_tech_or_deeptech_equity(sym, company_name, sector, industry, news_titles):
                continue

        company, aliases, domain_kws = _derive_dynamic_company_aliases(
            sym=sym,
            company_name=company_name,
            industry=industry,
            news_titles=news_titles,
        )

        pct_change = cand["pct_change"]
        excess_pct = cand["excess_pct"]
        bench_sym = cand["bench_sym"]
        return_z = cand["return_z"]
        rel_vol = cand["rel_vol"]
        beta = cand["beta"]
        direction = "surges" if pct_change > 0 else "drops"
        sign = "+" if pct_change > 0 else ""
        beta_tag = f" β={beta:.1f}" if abs(beta - 1.0) >= 0.15 else ""
        url = f"https://finance.yahoo.com/quote/{sym}?anomaly={day_tag}"

        if excess_pct is not None and bench_sym:
            ex_sign = "+" if excess_pct > 0 else ""
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"({ex_sign}{excess_pct:.1f}% vs {bench_sym}{beta_tag}, z={return_z:+.1f}σ, {rel_vol:.1f}x vol)"
            )
            move_desc = (
                f"{sign}{pct_change:.2f}% move ({ex_sign}{excess_pct:.2f}% vs {bench_sym} at β={beta:.2f}; "
                f"1m vol z={return_z:+.2f}, {rel_vol:.2f}x vol)"
            )
        else:
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"(z={return_z:+.1f}σ, {rel_vol:.1f}x vol)"
            )
            move_desc = f"{sign}{pct_change:.2f}% move (1m vol z={return_z:+.2f}, {rel_vol:.2f}x vol)"

        meta_bits = [b for b in (industry or sector, _format_market_cap(cand["mcap"])) if b]
        meta_clause = f" [{', '.join(meta_bits)}]" if meta_bits else ""
        if news_titles:
            summary = f"{' | '.join(news_titles[:3])} — ${sym} ({company}){meta_clause}: {move_desc}."
        else:
            focus_terms = ", ".join(list(aliases[:4]) + list(domain_kws[:4]))
            focus_lead = f"{company}{meta_clause}: {focus_terms}" if focus_terms else f"{company}{meta_clause}"
            summary = f"{focus_lead} — ${sym}: {move_desc}."

        eng_score = round(20.0 + cand["driver_move"] * 8.0 + abs(return_z) * 12.0, 2)
        eng_shares = round(max(0.0, rel_vol - 1.0) * 20.0, 2)
        cat_id = _make_catalyst_id("market_anomaly", f"{sym}:{day_tag}")

        catalysts.append(
            MarketCatalyst(
                catalyst_id=cat_id,
                catalyst_type="ticker_anomaly",
                platform="market_anomaly",
                label=label[:220],
                url=url,
                observed_at_utc=obs_dt.isoformat(),
                ticker=sym,
                company_name=company,
                entity_aliases=list(aliases),
                domain_keywords=list(domain_kws),
                pct_change=round(pct_change, 2),
                return_z_score=round(return_z, 2),
                rel_volume=round(rel_vol, 2),
                catalyst_strength=cand["strength"],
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
                published_at_utc=obs_dt.isoformat(),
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

    detail = f"discovered={discovered_count}, checked={checked}, shocks={len(catalysts)}, mode=tradingview"
    return signals, catalysts, CollectorStatus("market_anomaly", True, "ok", len(signals), detail)


def _compute_anomaly_stats(
    bars: list[tuple[int, str, float, float]],
    bench_series: list[tuple[int, str, float]] | None,
    min_std_floor: float,
    intraday_vol_frac: float = 1.0,
    is_non_us: bool = False,
) -> tuple[float, float | None, float | None, float, float, float]:
    """Compute `(pct_change, bench_pct, excess_pct, return_z, rel_vol, beta)` strictly excluding latest bar."""
    latest_ts = bars[-1][0]
    latest_date = bars[-1][1]
    last_close = bars[-1][2]
    last_vol = bars[-1][3]
    prev_close = bars[-2][2]

    pct_change = ((last_close - prev_close) / prev_close) * 100.0

    bench_by_date: dict[str, tuple[int, float]] = (
        {d: (ts, r) for ts, d, r in bench_series} if bench_series else {}
    )

    bench_pct: float | None = None
    if bench_series:
        bench_pct = _lookup_benchmark_return(
            bar_ts=latest_ts,
            bar_date=latest_date,
            bench_series=bench_series,
            bench_by_date=bench_by_date,
            is_non_us=is_non_us,
        )

    hist_raw: list[tuple[float, float | None]] = []
    aligned_pairs: list[tuple[float, float]] = []
    for idx_b in range(1, len(bars) - 1):
        p0, p1 = bars[idx_b - 1][2], bars[idx_b][2]
        if p0 <= 0.0:
            continue
        r_s = ((p1 - p0) / p0) * 100.0
        r_b: float | None = None
        if bench_series:
            r_b = _lookup_benchmark_return(
                bar_ts=bars[idx_b][0],
                bar_date=bars[idx_b][1],
                bench_series=bench_series,
                bench_by_date=bench_by_date,
                is_non_us=is_non_us,
            )
            if r_b is not None:
                aligned_pairs.append((r_s, r_b))
        hist_raw.append((r_s, r_b))

    beta = 1.0
    n_pairs = len(aligned_pairs)
    if n_pairs >= 6:
        mean_s = sum(p[0] for p in aligned_pairs) / n_pairs
        mean_b = sum(p[1] for p in aligned_pairs) / n_pairs
        var_b = sum((p[1] - mean_b) ** 2 for p in aligned_pairs) / (n_pairs - 1)
        if var_b >= 0.05:
            cov_sb = sum((p[0] - mean_s) * (p[1] - mean_b) for p in aligned_pairs) / (n_pairs - 1)
            beta_ols = cov_sb / var_b
            prior_k = 5.0
            beta = max(0.3, min(2.5, (n_pairs * beta_ols + prior_k * 1.0) / (n_pairs + prior_k)))

    excess_pct: float | None = (
        (pct_change - beta * bench_pct) if bench_pct is not None else None
    )

    hist_series: list[float] = []
    for r_s, r_b in hist_raw:
        if bench_pct is not None and r_b is not None:
            hist_series.append(r_s - beta * r_b)
        else:
            hist_series.append(r_s)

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

    return pct_change, bench_pct, excess_pct, return_z, rel_vol, round(beta, 2)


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
    """Detect beta-adjusted idiosyncratic equity valuation shocks across the market (Layer L3)."""
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    mode_env = os.getenv("MARKET_DISCOVERY_MODE", "dynamic").strip().lower()
    if discover_market_wide is None:
        use_dynamic = mode_env != "watchlist"
    else:
        use_dynamic = bool(discover_market_wide)

    provider_pref = os.getenv("MARKET_DATA_PROVIDER", "auto").strip().lower()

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

    non_us_pinned = [sym for sym in pinned_tickers if "." in sym]

    if not use_dynamic and not pinned_tickers:
        return [], [], CollectorStatus("market_anomaly", False, "disabled", 0, "No valid tickers configured")

    # Direct TradingView mode if explicitly requested via MARKET_DATA_PROVIDER=tradingview
    if provider_pref == "tradingview":
        return _collect_market_anomalies_via_tradingview(
            session=session,
            pinned_tickers=pinned_tickers,
            use_dynamic=use_dynamic,
            min_pct_move=min_pct_move,
            eff_min_excess=eff_min_excess,
            min_return_z=min_return_z,
            min_rel_volume=min_rel_volume,
            eff_min_mcap=eff_min_mcap,
            eff_min_dollar_vol=eff_min_dollar_vol,
            max_bar_age_hours=max_bar_age_hours,
            max_items=max_items,
            min_std_floor=min_std_floor,
            eff_broad_bench=eff_broad_bench,
            eff_semi_bench=eff_semi_bench,
            now_utc=now,
        )

    errors: list[str] = []
    rate_limited = False
    use_html_mode = False

    # Stage 1: Fetch sector benchmarks (`QQQ` first, then `SMH`) BEFORE running US screeners.
    # If Yahoo JSON API AND Yahoo SSR HTML both fail on `QQQ` (e.g. cloud IP 429 + empty HTML table),
    # automatically fail over to TradingView's public US equity scanner (`mode=tradingview`).
    bench_series_map: dict[str, list[tuple[int, str, float]]] = {}
    broad_stale = False
    if eff_broad_bench:
        b_bars, _b_meta, b_code, b_err, b_html = _fetch_yahoo_chart_bars(
            session, eff_broad_bench, prefer_html=use_html_mode, now_utc=now
        )
        if b_html:
            use_html_mode = True
        if b_code in (403, 429):
            rate_limited = True
            errors.append(b_err)
        elif b_err:
            errors.append(b_err)
        elif len(b_bars) >= 2:
            bench_series_map[eff_broad_bench] = _bars_to_benchmark_series(b_bars)
            b_age_h = max(
                0.0,
                (now - datetime.fromtimestamp(b_bars[-1][0], tz=timezone.utc)).total_seconds() / 3600.0,
            )
            if b_age_h > float(max_bar_age_hours):
                broad_stale = True

    if (
        rate_limited
        and eff_broad_bench not in bench_series_map
        and provider_pref != "yahoo"
        and callable(getattr(session, "post", None))
    ):
        log.info(
            "Yahoo Finance benchmark blocked (%s); failing over to TradingView US equity scanner.",
            "; ".join(errors[:1]),
        )
        tv_sigs, tv_cats, tv_st = _collect_market_anomalies_via_tradingview(
            session=session,
            pinned_tickers=pinned_tickers,
            use_dynamic=use_dynamic,
            min_pct_move=min_pct_move,
            eff_min_excess=eff_min_excess,
            min_return_z=min_return_z,
            min_rel_volume=min_rel_volume,
            eff_min_mcap=eff_min_mcap,
            eff_min_dollar_vol=eff_min_dollar_vol,
            max_bar_age_hours=max_bar_age_hours,
            max_items=max_items,
            min_std_floor=min_std_floor,
            eff_broad_bench=eff_broad_bench,
            eff_semi_bench=eff_semi_bench,
            now_utc=now,
        )
        if tv_st.status == "ok":
            return tv_sigs, tv_cats, tv_st
        errors.append(tv_st.detail)

    if broad_stale and not non_us_pinned:
        mode_note = ", mode=html" if use_html_mode else ""
        return [], [], CollectorStatus(
            "market_anomaly",
            True,
            "ok",
            0,
            f"discovered=0, market_closed_stale_benchmark{mode_note}",
        )

    if not rate_limited and eff_semi_bench and eff_semi_bench not in bench_series_map:
        s_bars, _s_meta, s_code, s_err, s_html = _fetch_yahoo_chart_bars(
            session, eff_semi_bench, prefer_html=use_html_mode, now_utc=now
        )
        if s_html:
            use_html_mode = True
        if s_code in (403, 429):
            rate_limited = True
            errors.append(s_err)
        elif s_err:
            errors.append(s_err)
        elif len(s_bars) >= 2:
            bench_series_map[eff_semi_bench] = _bars_to_benchmark_series(s_bars)

    candidates: dict[str, dict[str, Any]] = {}
    discovered_count = 0
    screeners_ok = False

    # Stage 2: Market-wide dynamic discovery (skipped when US markets are closed / `broad_stale`)
    if use_dynamic and not broad_stale and not rate_limited:
        candidates, disc_errors, rate_limited, screeners_ok = discover_yahoo_market_movers(
            session=session,
            min_market_cap=eff_min_mcap,
            min_pct_move=min_pct_move,
            max_bar_age_hours=max_bar_age_hours,
            prefer_html=use_html_mode,
            now_utc=now,
        )
        errors.extend(disc_errors)
        discovered_count = len(candidates)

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

    active_pinned = non_us_pinned if broad_stale else pinned_tickers
    for sym in active_pinned:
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
        if rate_limited or (errors and not screeners_ok):
            return [], [], CollectorStatus("market_anomaly", True, "error", 0, "; ".join(errors[:2]))
        mode_note = ", mode=html" if use_html_mode else ""
        detail = (
            f"discovered=0, shocks=0{mode_note}"
            if not errors
            else f"discovered=0, shocks=0{mode_note} ({'; '.join(errors[:1])})"
        )
        return [], [], CollectorStatus("market_anomaly", True, "ok", 0, detail)

    batch_limit = min(eff_max_checks, _MAX_HTML_CHART_CHECKS) if use_html_mode else eff_max_checks
    ordered_cands = _select_candidate_batch(candidates, max_checks=batch_limit)

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    checked = 0
    search_rate_limited = False

    # Stage 3 & 4: Verify beta-adjusted idiosyncratic statistical shock + enrich dynamically
    for cand in ordered_cands:
        if rate_limited:
            break
        sym = cand["symbol"]
        is_non_us = "." in sym
        bars, chart_meta, status_code, err_msg, used_h = _fetch_yahoo_chart_bars(
            session, sym, prefer_html=use_html_mode, now_utc=now
        )
        if used_h:
            use_html_mode = True
        if status_code in (403, 429):
            log.warning("Market anomaly collector rate-limited: %s", err_msg)
            errors.append(err_msg)
            rate_limited = True
            break
        if status_code != 200 or not bars:
            if err_msg:
                errors.append(err_msg)
            continue

        if len(bars) < 2:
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
            if (is_semi and eff_semi_bench and eff_semi_bench in bench_series_map)
            else (
                eff_broad_bench
                if (eff_broad_bench and eff_broad_bench in bench_series_map)
                else (eff_semi_bench if (eff_semi_bench and eff_semi_bench in bench_series_map) else "")
            )
        )
        bench_series = bench_series_map.get(bench_sym) if bench_sym else None

        pct_change, bench_pct, excess_pct, return_z, rel_vol, beta = _compute_anomaly_stats(
            bars=bars,
            bench_series=bench_series,
            min_std_floor=min_std_floor,
            intraday_vol_frac=intraday_vol_frac,
            is_non_us=is_non_us,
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
            q_meta, news_titles, s_rl = _enrich_ticker_via_yahoo_search(
                session, sym, now, prefer_html=use_html_mode
            )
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
            and eff_semi_bench in bench_series_map
            and bench_sym != eff_semi_bench
        ):
            bench_sym = eff_semi_bench
            pct_change, bench_pct, excess_pct, return_z, rel_vol, beta = _compute_anomaly_stats(
                bars=bars,
                bench_series=bench_series_map[eff_semi_bench],
                min_std_floor=min_std_floor,
                intraday_vol_frac=intraday_vol_frac,
                is_non_us=is_non_us,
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
        beta_tag = f" β={beta:.1f}" if abs(beta - 1.0) >= 0.15 else ""
        if excess_pct is not None and bench_sym:
            ex_sign = "+" if excess_pct > 0 else ""
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"({ex_sign}{excess_pct:.1f}% vs {bench_sym}{beta_tag}, z={return_z:+.1f}σ, {rel_vol:.1f}{vol_suffix})"
            )
            move_desc = (
                f"{sign}{pct_change:.2f}% move ({ex_sign}{excess_pct:.2f}% vs {bench_sym} at β={beta:.2f}; "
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
    mode_note = ", mode=html" if use_html_mode else ""
    base_detail = f"discovered={discovered_count}, checked={checked}, shocks={len(catalysts)}{mode_note}"
    detail = base_detail if not errors else f"{base_detail} ({'; '.join(errors[:2])})"
    return signals, catalysts, CollectorStatus("market_anomaly", True, status, len(signals), detail)


def _parse_yes_probability(raw_prices: Any) -> float | None:
    """Safely parse Polymarket's `outcomePrices` (JSON-encoded string or list) into primary outcome probability [0, 1]."""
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


def _parse_primary_outcome_label(raw_outcomes: Any) -> str:
    """Return `outcomes[0]` label when non-binary (e.g. `'OpenAI'` on `['OpenAI', 'Google']`), else `''`."""
    outcomes = raw_outcomes
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except json.JSONDecodeError:
            return ""
    if not isinstance(outcomes, list) or not outcomes:
        return ""
    first = " ".join(str(outcomes[0] or "").split()).strip()
    if not first or first.lower() == "yes":
        return ""
    return first[:28]


def _is_near_settled_theta_decay(prob_now: float | None, prob_delta: float) -> bool:
    """Detect routine deadline-expiry theta decay (`0.10 -> 0.001`) or resolution convergence (`0.91 -> 0.999`)."""
    if prob_now is None:
        return False
    if abs(prob_delta) >= 0.35:
        return False
    return prob_now <= 0.02 or prob_now >= 0.98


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
    """Unpack Gamma `/events` payloads (nested `markets[]`) or flat market dicts cleanly."""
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
    """Detect real-money 24h odds repricing shocks on AI/tech/semiconductor/deep-tech Polymarket contracts (Layer L3)."""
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
    page_size = 50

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
        outcome_label = _parse_primary_outcome_label(mkt.get("outcomes"))
        check_text = f"{question} {outcome_label} {ev_title} {desc[:240]}"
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
        if _is_near_settled_theta_decay(prob_now, prob_delta):
            continue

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
        pct_str = f"{prob_now * 100.0:.0f}%" if prob_now is not None else "n/a"
        prob_str = f"{outcome_label} {pct_str}" if outcome_label else pct_str
        vol_k = vol_24h / 1000.0
        entities, keywords = _extract_polymarket_entities(f"{question} {outcome_label}")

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
    """Return `(matched_aliases, primary_hit)` using strict context-aware boundary matching."""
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


def _format_catalyst_metric(catalyst: MarketCatalyst, include_question: bool = False) -> str:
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
        out_m = _POLY_OUTCOME_PREFIX_RE.search(catalyst.label or "")
        out_prefix = f"{out_m.group(1).strip()} " if out_m else ""
        p_str = (
            f"{out_prefix}{catalyst.prob_now * 100.0:.0f}%, "
            if catalyst.prob_now is not None
            else (f"{out_prefix}" if out_prefix else "")
        )
        base = f"{p_str}{sign}{pp:.0f}pp/24h"
        if include_question:
            q_m = _POLY_QUESTION_AFTER_PREFIX_RE.match(catalyst.label or "")
            if q_m:
                q_clean = " ".join(q_m.group(1).split()).strip()
                if len(q_clean) > 46:
                    q_clean = q_clean[:45].rstrip(" ,;:-") + "…"
                if q_clean:
                    return f"{base} · {q_clean}"
        return base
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
    """Verify via a dedicated catalyst-causality prompt whether a DB item illuminates the market shock."""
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
    polymarket_lookback_hours: int | None = None,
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
    eff_poly_lookback = (
        int(polymarket_lookback_hours)
        if polymarket_lookback_hours is not None
        else min(int(lookback_hours), int(os.getenv("CATALYST_POLYMARKET_LOOKBACK_HOURS", "96")))
    )

    max_active_lookback = max(
        (
            eff_ticker_lookback
            if c.catalyst_type == "ticker_anomaly"
            else eff_poly_lookback
        )
        for c in catalysts
    )
    eff_load_lookback = min(int(lookback_hours), max(1, int(max_active_lookback)))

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
        if _is_automated_ci_release_url(item.url):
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
            lookback_hours=eff_load_lookback,
        )
        if not is_fresh or age_h is None:
            continue
        seen_keys.add(dk)
        eligible.append((item, age_h))

    if not eligible:
        return []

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
    sem_only_floor = 0.78 if is_dense else 0.38

    for c_idx, cat in enumerate(catalysts):
        for i_idx, (item, age_h) in enumerate(eligible):
            if cat.catalyst_type == "ticker_anomaly" and age_h > float(eff_ticker_lookback):
                continue
            if cat.catalyst_type == "polymarket_shock" and age_h > float(eff_poly_lookback):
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
        rej_dedup_key = f"rej:{alert_dedup_key}"
        if alert_dedup_key in prior_alerts or rej_dedup_key in prior_alerts:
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
                # Persist LLM rejection inside StateStore cooldown so 30-min cycles don't re-burn LLM tokens
                persist_records.append(
                    {
                        "dedup_key": rej_dedup_key,
                        "catalyst_id": cat.catalyst_id,
                        "url": item.url,
                    }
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
                catalyst_metric=_format_catalyst_metric(cat, include_question=True),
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
