"""Global Multi-Region TradingView Equity Scanner & Resilient Step 6 News Waterfall.

Zero extra pip dependencies (pure `requests` + stdlib):
1. Multi-Region TradingView Public Scanner (`america`, `taiwan`, `japan`, `korea`,
   `netherlands`, `germany`, `hongkong`, plus optional `uk`, `france`, `switzerland`):
   - Checks trading hours first: whenever it is US trading time (+ post-close grace window),
     fetches ONLY US (`america`) market data; outside US trading hours, fetches whichever
     non-US markets are currently open (can be multiple markets, e.g. Asia or Europe morning).
     Separating US trading hours from non-US markets eliminates US/international dual-listing
     overlap without any deduplication stage.
   - Converts local-currency `market_cap_basic` and daily dollar volume to USD using
     `max(volume, average_volume_10d_calc)` so institutional liquidity floors (`>= $5M`) never
     silently drop liquid stocks during the first 30-90 minutes of market open, and uses
     time-of-day normalized `relative_volume_intraday|5` during active intraday hours.
   - Verifies live session freshness (Yahoo `/quote/{probe}/` with immediate 403/429
     short-circuiting, optional Finnhub `/api/v1/quote` fallback for US, and TradingView
     benchmark/row `time` local-date holiday checks) so weekday holidays and halted stocks
     never re-alert on stale sessions.
   - Benchmarks US stocks against `SMH`/`QQQ` and non-US stocks against same-day regional
     ETFs (`TWSE:0050`, `TSE:1321`, `KRX:069500`, `EURONEXT:TDT`, `XETR:EXS1`, `HKEX:3033`).
     Mega-weight index constituents (`2330.TW`, `ASML.AS`, `000660.KS`, `005930.KS`, `0700.HK`,
     `9988.HK`) use the US session that opened in the 24 hours before theirs when available,
     or else the regional ETF with self-concentration damping. A region without a benchmark
     is skipped and reported.
2. Resilient Step 6 News Headline Waterfall (strict `<= 72h` freshness, XXE-hardened):
   - Tier 1: Yahoo `/quote/{sym}/` SSR HTML (company/sector/industry metadata + legacy stream),
     then the ticker's own `/quote/{sym}/news/` page when the quote page has no headlines,
     filtered to verify each headline actually mentions the company or ticker (blocking generic
     US homepage/sidebar stories injected onto Asian/non-US quote pages).
   - Tier 2: Finnhub Official REST API (`GET /api/v1/company-news`, `X-Finnhub-Token` header)
     when `FINNHUB_API_KEY` is configured (covering US + 37 dual-listed non-US ADRs).
   - Tier 3: Yahoo Finance RSS (`feeds.finance.yahoo.com/rss/2.0/headline?s={sym}`), zero-auth
     XML feed supporting both US and international Yahoo tickers (company/ticker verified).
   - Tier 4: Google News RSS (`news.google.com/rss/search`), zero-auth universal fallback with
     company-name relevance verification covering non-ADR Asian/European bellwethers as well.
     A headline must contain the full company name or an unmistakable ticker form (`NYSE:SNAP`).
"""

from __future__ import annotations

import html
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

import requests

from src.market_taxonomy import (
    TICKER_ENTITY_PROFILES,
    _AMBIGUOUS_SINGLE_WORD_ALIASES,
    _SEMI_BENCHMARK_KNOWN_TICKERS,
    _SEMI_HARDWARE_INDUSTRIES,
    _derive_dynamic_company_aliases,
    _format_market_cap,
    _is_candidate_equity_symbol,
    _is_tech_or_deeptech_equity,
    _make_catalyst_id,
    _screener_tech_tier,
)
from src.models import CollectorStatus, ExternalSignal, MarketCatalyst
from src.security_utils import redact_secrets, sanitize_single_line

log = logging.getLogger(__name__)

_TRADINGVIEW_AMERICA_SCAN_URL = "https://scanner.tradingview.com/america/scan"
_TRADINGVIEW_US_EXCHANGES = frozenset({"NASDAQ", "NYSE", "AMEX"})

# FactSet/TradingView sectors with zero AI, semi, biotech, quantum, space, or hyperscaler coverage.
# Deliberately keeps "Retail Trade" (AMZN, BABA/9988.HK, JD/9618.HK), "Consumer Durables"
# (TSLA, SONY, 1810.HK, 1211.HK), "Utilities" (CEG, OKLO), "Producer Manufacturing"
# (GEV, VRT, BE, ENR.DE), "Process Industries" (semi chemicals), "Health Technology",
# "Communications", and "Industrial Services".
_TRADINGVIEW_EXCLUDED_SECTORS: tuple[str, ...] = (
    "Commercial Services",
    "Consumer Non-Durables",
    "Consumer Services",
    "Distribution Services",
    "Energy Minerals",
    "Finance",
    "Health Services",
    "Miscellaneous",
    "Non-Energy Minerals",
    "Transportation",
)

# Core 15 columns (backwards-compatible with 15-item fixtures); trailing columns are optional
_TRADINGVIEW_BASE_COLUMNS: list[str] = [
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
# `time` is the epoch second at which the row's latest session opened (not its last trade);
# `average_volume_10d_calc` prevents market-open liquidity drops and `relative_volume_intraday|5`
# provides time-of-day normalized RVOL during active intraday trading.
_TRADINGVIEW_SCAN_COLUMNS: list[str] = _TRADINGVIEW_BASE_COLUMNS + [
    "currency",
    "time",
    "average_volume_10d_calc",
    "relative_volume_intraday|5",
]
# Benchmarks keep exact 19-column layout (`base + currency + time + time[1] + change[1]`)
_BENCHMARK_COLUMNS: list[str] = _TRADINGVIEW_BASE_COLUMNS + ["currency", "time", "time[1]", "change[1]"]

_FINNHUB_COMPANY_NEWS_URL = "https://finnhub.io/api/v1/company-news"
_FINNHUB_QUOTE_URL = "https://finnhub.io/api/v1/quote"
_YAHOO_RSS_HEADLINE_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
_GOOGLE_NEWS_RSS_SEARCH_URL = "https://news.google.com/rss/search"
_MAX_RSS_XML_CHARS = 1_500_000
_RSS_HEADERS: dict[str, str] = {
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

# Default post-close grace window (minutes) so 30-min daemon runs never miss closing-bell shocks
_DEFAULT_POST_CLOSE_GRACE_MINUTES = 45

# Approximate units of local currency per 1 USD for apples-to-apples institutional filtering
_FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "TWD": 32.5,
    "JPY": 155.0,
    "KRW": 1400.0,
    "EUR": 0.92,
    "HKD": 7.80,
    "GBP": 0.79,
    "GBX": 79.0,  # London Stock Exchange quotes prices in pence (1/100 GBP)
    "CHF": 0.88,
    "CNY": 7.25,
    "CAD": 1.40,
}

# Finnhub free-tier company-news API only indexes US ticker symbols. Used strictly for Step 6
# news lookups on non-US symbols (not for deduplication); excludes OTC lines such as TCEHY.
_NON_US_TO_FINNHUB_US_ADR: dict[str, str] = {
    # Taiwan
    "2330.TW": "TSM",
    "2303.TW": "UMC",
    "3711.TW": "ASX",
    "8150.TW": "IMOS",
    # Japan
    "6758.T": "SONY",
    "7203.T": "TM",
    "7267.T": "HMC",
    # Korea
    "000660.KS": "SKHY",
    "015760.KS": "KEP",
    "034220.KS": "LPL",
    # Hong Kong
    "0800.HK": "WRD",
    "1698.HK": "TME",
    "2015.HK": "LI",
    "2026.HK": "PONY",
    "2391.HK": "TUYA",
    "2518.HK": "ATHM",
    "3896.HK": "KC",
    "9618.HK": "JD",
    "9626.HK": "BILI",
    "9688.HK": "ZLAB",
    "9698.HK": "GDS",
    "9866.HK": "NIO",
    "9868.HK": "XPEV",
    "9888.HK": "BIDU",
    "9898.HK": "WB",
    "9988.HK": "BABA",
    "9999.HK": "NTES",
    # Europe
    "ALC.SW": "ALC",
    "ASML.AS": "ASML",
    "AZN.L": "AZN",
    "LKFT.AS": "LKFT",
    "LOGN.SW": "LOGI",
    "NG.L": "NGG",
    "SAP.DE": "SAP",
    "SN.L": "SNN",
    "STLAP.PA": "STLA",
    "STMPA.PA": "STM",
}

# Mega-weight home-index constituents (15%-55% of their local ETF) whose own shock moves
# their local benchmark heavily; apply 0.60x local-benchmark damping when no US session fits.
_MEGA_LOCAL_INDEX_CONSTITUENTS = frozenset(
    {
        "2330.TW",
        "005930.KS",
        "000660.KS",
        "ASML.AS",
        "0700.HK",
        "9988.HK",
    }
)


@dataclass(frozen=True)
class _TradingViewRegion:
    slug: str
    scan_url: str
    exchanges: frozenset[str]
    currency: str
    fx_per_usd: float
    min_local_close: float
    freshness_probe_sym: str
    benchmark_tv_tickers: tuple[str, ...]
    benchmark_label: str
    exchange_to_yahoo_suffix: tuple[tuple[str, str], ...]
    utc_offset_hours: int
    session_hours: float  # open to close; TradingView only says when a session opened
    timezone_name: str = ""
    open_hour: int = 9
    open_minute: int = 0
    is_us: bool = False
    hk_pad_digits: int = 0
    security_types: tuple[str, ...] = ("stock",)
    # `(column, value)` that keeps foreign cross-listings and preferred shares out of the results
    home_listing_filter: tuple[str, Any] | None = ("is_primary", True)
    extra_columns: tuple[str, ...] = ()


_TRADINGVIEW_REGION_REGISTRY: dict[str, _TradingViewRegion] = {
    "america": _TradingViewRegion(
        slug="america",
        scan_url=_TRADINGVIEW_AMERICA_SCAN_URL,
        exchanges=_TRADINGVIEW_US_EXCHANGES,
        currency="USD",
        fx_per_usd=1.0,
        min_local_close=5.0,
        freshness_probe_sym="QQQ",
        benchmark_tv_tickers=(),
        benchmark_label="QQQ",
        exchange_to_yahoo_suffix=(("NASDAQ", ""), ("NYSE", ""), ("AMEX", "")),
        utc_offset_hours=-5,
        session_hours=6.5,
        timezone_name="America/New_York",
        open_hour=9,
        open_minute=30,
        is_us=True,
        # ADRs such as TSM, ASML and ARM are typed `dr`, and often flagged as non-primary
        security_types=("stock", "dr"),
        home_listing_filter=None,
    ),
    "taiwan": _TradingViewRegion(
        slug="taiwan",
        scan_url="https://scanner.tradingview.com/taiwan/scan",
        exchanges=frozenset({"TWSE", "TPEX"}),
        currency="TWD",
        fx_per_usd=32.5,
        min_local_close=10.0,
        freshness_probe_sym="2330.TW",
        benchmark_tv_tickers=("TWSE:0050",),
        benchmark_label="TW50",
        exchange_to_yahoo_suffix=(("TWSE", ".TW"), ("TPEX", ".TWO")),
        utc_offset_hours=8,
        session_hours=4.5,
        timezone_name="Asia/Taipei",
        open_hour=9,
        open_minute=0,
    ),
    "japan": _TradingViewRegion(
        slug="japan",
        scan_url="https://scanner.tradingview.com/japan/scan",
        exchanges=frozenset({"TSE"}),
        currency="JPY",
        fx_per_usd=155.0,
        min_local_close=100.0,
        freshness_probe_sym="8035.T",
        benchmark_tv_tickers=("TSE:1321", "TSE:1306"),
        benchmark_label="N225",
        exchange_to_yahoo_suffix=(("TSE", ".T"),),
        utc_offset_hours=9,
        session_hours=6.5,
        timezone_name="Asia/Tokyo",
        open_hour=9,
        open_minute=0,
    ),
    "korea": _TradingViewRegion(
        slug="korea",
        scan_url="https://scanner.tradingview.com/korea/scan",
        exchanges=frozenset({"KRX", "KOSDAQ"}),
        currency="KRW",
        fx_per_usd=1400.0,
        min_local_close=1000.0,
        freshness_probe_sym="005930.KS",
        benchmark_tv_tickers=("KRX:069500",),
        benchmark_label="KOSPI",
        exchange_to_yahoo_suffix=(("KRX", ".KS"), ("KOSDAQ", ".KQ")),
        utc_offset_hours=9,
        session_hours=6.5,
        timezone_name="Asia/Seoul",
        open_hour=9,
        open_minute=0,
        extra_columns=("indexes",),  # see `_is_kosdaq_listing`
    ),
    "netherlands": _TradingViewRegion(
        slug="netherlands",
        scan_url="https://scanner.tradingview.com/netherlands/scan",
        exchanges=frozenset({"EURONEXT"}),
        currency="EUR",
        fx_per_usd=0.92,
        min_local_close=1.0,
        freshness_probe_sym="ASML.AS",
        benchmark_tv_tickers=("EURONEXT:TDT", "EURONEXT:IAEX"),
        benchmark_label="AEX",
        exchange_to_yahoo_suffix=(("EURONEXT", ".AS"),),
        utc_offset_hours=1,
        session_hours=8.5,
        timezone_name="Europe/Amsterdam",
        open_hour=9,
        open_minute=0,
    ),
    "germany": _TradingViewRegion(
        slug="germany",
        scan_url="https://scanner.tradingview.com/germany/scan",
        exchanges=frozenset({"XETR"}),
        currency="EUR",
        fx_per_usd=0.92,
        min_local_close=1.0,
        freshness_probe_sym="IFX.DE",
        benchmark_tv_tickers=("XETR:EXS1",),
        benchmark_label="DAX",
        exchange_to_yahoo_suffix=(("XETR", ".DE"),),
        utc_offset_hours=1,
        session_hours=8.5,
        timezone_name="Europe/Berlin",
        open_hour=9,
        open_minute=0,
    ),
    "hongkong": _TradingViewRegion(
        slug="hongkong",
        scan_url="https://scanner.tradingview.com/hongkong/scan",
        exchanges=frozenset({"HKEX"}),
        currency="HKD",
        fx_per_usd=7.80,
        min_local_close=1.0,
        freshness_probe_sym="0700.HK",
        benchmark_tv_tickers=("HKEX:3033", "HKEX:2800"),
        benchmark_label="HSTECH",
        exchange_to_yahoo_suffix=(("HKEX", ".HK"),),
        utc_offset_hours=8,
        session_hours=6.5,
        timezone_name="Asia/Hong_Kong",
        open_hour=9,
        open_minute=30,
        hk_pad_digits=4,
        # Alibaba, BYD, Baidu and JD are not `is_primary` here; HKD drops only the yuan counters
        home_listing_filter=("currency", "HKD"),
    ),
    "uk": _TradingViewRegion(
        slug="uk",
        scan_url="https://scanner.tradingview.com/uk/scan",
        exchanges=frozenset({"LSE"}),
        currency="GBX",
        fx_per_usd=79.0,
        min_local_close=50.0,
        freshness_probe_sym="AZN.L",
        benchmark_tv_tickers=("LSE:ISF",),
        benchmark_label="FTSE",
        exchange_to_yahoo_suffix=(("LSE", ".L"),),
        utc_offset_hours=0,
        session_hours=8.5,
        timezone_name="Europe/London",
        open_hour=8,
        open_minute=0,
    ),
    "france": _TradingViewRegion(
        slug="france",
        scan_url="https://scanner.tradingview.com/france/scan",
        exchanges=frozenset({"EURONEXT"}),
        currency="EUR",
        fx_per_usd=0.92,
        min_local_close=1.0,
        freshness_probe_sym="CAP.PA",
        benchmark_tv_tickers=("EURONEXT:CAC",),
        benchmark_label="CAC40",
        exchange_to_yahoo_suffix=(("EURONEXT", ".PA"),),
        utc_offset_hours=1,
        session_hours=8.5,
        timezone_name="Europe/Paris",
        open_hour=9,
        open_minute=0,
    ),
    "switzerland": _TradingViewRegion(
        slug="switzerland",
        scan_url="https://scanner.tradingview.com/switzerland/scan",
        exchanges=frozenset({"SIX"}),
        currency="CHF",
        fx_per_usd=0.88,
        min_local_close=1.0,
        freshness_probe_sym="ROG.SW",
        benchmark_tv_tickers=("SIX:CSSMI",),
        benchmark_label="SMI",
        exchange_to_yahoo_suffix=(("SIX", ".SW"),),
        utc_offset_hours=1,
        session_hours=8.5,
        timezone_name="Europe/Zurich",
        open_hour=9,
        open_minute=0,
    ),
}

DEFAULT_TRADINGVIEW_REGIONS: tuple[str, ...] = (
    "america",
    "taiwan",
    "japan",
    "korea",
    "netherlands",
    "germany",
    "hongkong",
)

_YAHOO_SUFFIX_TO_REGION_EXCHANGE: dict[str, tuple[str, str]] = {
    ".TW": ("taiwan", "TWSE"),
    ".TWO": ("taiwan", "TPEX"),
    ".T": ("japan", "TSE"),
    ".KS": ("korea", "KRX"),
    ".KQ": ("korea", "KOSDAQ"),
    ".AS": ("netherlands", "EURONEXT"),
    ".DE": ("germany", "XETR"),
    ".HK": ("hongkong", "HKEX"),
    ".L": ("uk", "LSE"),
    ".PA": ("france", "EURONEXT"),
    ".SW": ("switzerland", "SIX"),
}


def resolve_tradingview_regions(
    regions: list[str] | tuple[str, ...] | None = None,
) -> list[_TradingViewRegion]:
    """Resolve active TradingView scan regions from explicit arg or `MARKET_TRADINGVIEW_REGIONS`."""
    if regions is not None:
        raw_slugs = [str(r).strip().lower() for r in regions if str(r).strip()]
    else:
        env_raw = os.getenv("MARKET_TRADINGVIEW_REGIONS")
        if env_raw is not None:
            raw_slugs = [r.strip().lower() for r in env_raw.split(",") if r.strip()]
        else:
            raw_slugs = list(DEFAULT_TRADINGVIEW_REGIONS)

    resolved: list[_TradingViewRegion] = []
    seen: set[str] = set()
    for slug in raw_slugs:
        reg = _TRADINGVIEW_REGION_REGISTRY.get(slug)
        if reg is not None and slug not in seen:
            seen.add(slug)
            resolved.append(reg)
    if not resolved:
        resolved.append(_TRADINGVIEW_REGION_REGISTRY["america"])
    return resolved


def _region_local_now(region: _TradingViewRegion, now_utc: datetime) -> datetime:
    """Convert `now_utc` to the exchange's local wall-clock time (DST-aware with offset fallback)."""
    if ZoneInfo is not None and region.timezone_name:
        try:
            return now_utc.astimezone(ZoneInfo(region.timezone_name))
        except Exception:
            pass
    return now_utc + timedelta(hours=int(region.utc_offset_hours))


def _resolve_post_close_grace_minutes() -> int:
    raw = os.getenv("MARKET_POST_CLOSE_GRACE_MINUTES")
    if raw is None or not raw.strip():
        return _DEFAULT_POST_CLOSE_GRACE_MINUTES
    try:
        return max(0, min(180, int(raw.strip())))
    except ValueError:
        return _DEFAULT_POST_CLOSE_GRACE_MINUTES


def _is_region_market_open(
    region: _TradingViewRegion,
    now_utc: datetime,
    post_close_grace_minutes: int | None = None,
) -> bool:
    """Return True when `now_utc` falls inside the region's Mon-Fri trading hours (+ post-close grace)."""
    local_dt = _region_local_now(region, now_utc)
    if local_dt.weekday() >= 5:
        return False
    grace = (
        _resolve_post_close_grace_minutes()
        if post_close_grace_minutes is None
        else max(0, int(post_close_grace_minutes))
    )
    now_minutes = local_dt.hour * 60 + local_dt.minute
    open_minutes = region.open_hour * 60 + region.open_minute
    close_minutes = open_minutes + int(round(region.session_hours * 60)) + grace
    return open_minutes <= now_minutes <= close_minutes


def _resolve_finnhub_api_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return str(explicit_key).strip()
    return os.getenv("FINNHUB_API_KEY", "").strip()


def _resolve_finnhub_news_symbol(sym: str) -> str | None:
    """Return Finnhub-compatible US symbol (or mapped US ADR for dual-listed non-US symbols)."""
    clean = str(sym or "").strip().upper()
    if not clean:
        return None
    if "." not in clean:
        return clean
    return _NON_US_TO_FINNHUB_US_ADR.get(clean)


def _enrich_ticker_via_finnhub_news(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
    api_key: str | None = None,
) -> tuple[list[str], bool]:
    """Fetch fresh (<=72h) company news headlines from Finnhub `/api/v1/company-news` (Step 6 fallback).

    Sends credentials strictly via the `X-Finnhub-Token` HTTP header (never `?token=` in URLs).
    Returns `(news_titles, rate_limited_or_auth_failed)`.
    """
    key = _resolve_finnhub_api_key(api_key)
    if not key:
        return [], False
    fh_sym = _resolve_finnhub_news_symbol(sym)
    if not fh_sym:
        return [], False

    from_str = (now_utc - timedelta(days=3)).strftime("%Y-%m-%d")
    to_str = now_utc.strftime("%Y-%m-%d")
    try:
        try:
            resp = session.get(
                _FINNHUB_COMPANY_NEWS_URL,
                params={"symbol": fh_sym, "from": from_str, "to": to_str},
                headers={"X-Finnhub-Token": key, "Accept": "application/json"},
                timeout=10,
            )
        except TypeError:
            resp = session.get(
                _FINNHUB_COMPANY_NEWS_URL,
                params={"symbol": fh_sym, "from": from_str, "to": to_str},
                timeout=10,
            )
        if resp.status_code in (401, 403, 429):
            log.warning(
                "Finnhub company-news HTTP %s for %s; disabling Finnhub fallback for this cycle.",
                resp.status_code,
                fh_sym,
            )
            return [], True
        if resp.status_code != 200:
            return [], False

        payload = resp.json()
        if not isinstance(payload, list):
            return [], False

        fresh_items: list[tuple[int, str]] = []
        for art in payload:
            if not isinstance(art, dict):
                continue
            title = sanitize_single_line(art.get("headline") or "", max_len=160)
            if not title or len(title) < 12:
                continue
            raw_dt = art.get("datetime")
            if raw_dt is None:
                continue
            try:
                ts_int = int(raw_dt)
                pub_dt = datetime.fromtimestamp(ts_int, tz=timezone.utc)
                age_h = (now_utc - pub_dt).total_seconds() / 3600.0
                if age_h > 72.0 or age_h < -2.0:
                    continue
            except (TypeError, ValueError, OSError):
                continue
            fresh_items.append((ts_int, title))

        fresh_items.sort(key=lambda pair: pair[0], reverse=True)
        titles: list[str] = []
        seen_t: set[str] = set()
        for _ts, title in fresh_items:
            low = title.lower()
            if low in seen_t:
                continue
            seen_t.add(low)
            titles.append(title)
            if len(titles) >= 4:
                break
        return titles, False
    except Exception as exc:
        log.debug(
            "Finnhub company-news fallback failed for %s: %s",
            fh_sym,
            redact_secrets(repr(exc), extra_secrets=(key,)),
        )
        return [], False


def _parse_rss_headline_titles(
    xml_text: str,
    now_utc: datetime,
    max_age_hours: float = 72.0,
    required_terms: tuple[str, ...] = (),
) -> list[str]:
    """Parse standard RSS 2.0 XML into fresh (`<= max_age_hours`) deduplicated headline titles.

    Guards strictly against XXE/entity-expansion attacks (`<!DOCTYPE`, `<!ENTITY`, 1.5 MB cap)
    and requires valid RFC 2822 `pubDate` timestamps so undated/stale stories never leak through.
    """
    raw = (xml_text or "").strip()
    if not raw or len(raw) > _MAX_RSS_XML_CHARS:
        return []
    upper = raw.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    # Terms such as `:SNAP` or `(HLIT)` may directly follow a letter (`NYSE:SNAP`), names may not
    req_patterns = [
        re.compile(rf"{'(?<![a-z0-9])' if t[0].isalnum() else ''}{re.escape(t)}(?![a-z0-9])", re.IGNORECASE)
        for t in required_terms
        if t
    ]

    fresh_items: list[tuple[int, str]] = []
    for item in root.findall(".//item"):
        title = sanitize_single_line(html.unescape(item.findtext("title") or ""), max_len=160)
        if not title or len(title) < 12:
            continue
        pub_raw = (item.findtext("pubDate") or "").strip()
        if not pub_raw:
            continue
        try:
            pub_dt = parsedate_to_datetime(pub_raw)
            if pub_dt.tzinfo is None:
                pub_dt = pub_dt.replace(tzinfo=timezone.utc)
            else:
                pub_dt = pub_dt.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        age_h = (now_utc - pub_dt).total_seconds() / 3600.0
        if age_h > float(max_age_hours) or age_h < -2.0:
            continue
        if req_patterns and not any(pat.search(title) for pat in req_patterns):
            continue
        fresh_items.append((int(pub_dt.timestamp()), title))

    fresh_items.sort(key=lambda pair: pair[0], reverse=True)
    titles: list[str] = []
    seen: set[str] = set()
    for _ts, title in fresh_items:
        low = title.lower()
        if low in seen:
            continue
        seen.add(low)
        titles.append(title)
        if len(titles) >= 4:
            break
    return titles


def _enrich_ticker_via_yahoo_rss(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
) -> tuple[list[str], bool]:
    """Fetch fresh (<=72h) company news headlines from Yahoo Finance's zero-auth RSS 2.0 endpoint.

    Works for both US (`IONQ`, `NVDA`) and international Yahoo symbols (`2330.TW`, `6857.T`,
    `ASML.AS`, `IFX.DE`, `0981.HK`) even when Yahoo quote SSR HTML omits `tickerStream`.
    Returns `(news_titles, rate_limited)`.
    """
    clean_sym = str(sym or "").strip().upper()
    if not clean_sym:
        return [], False
    try:
        try:
            resp = session.get(
                _YAHOO_RSS_HEADLINE_URL,
                params={"s": clean_sym, "region": "US", "lang": "en-US"},
                headers=_RSS_HEADERS,
                timeout=10,
            )
        except TypeError:
            resp = session.get(
                _YAHOO_RSS_HEADLINE_URL,
                params={"s": clean_sym, "region": "US", "lang": "en-US"},
                timeout=10,
            )
        if resp.status_code in (403, 429):
            log.warning(
                "Yahoo RSS headlines HTTP %s for %s; disabling Yahoo RSS fallback for this cycle.",
                resp.status_code,
                clean_sym,
            )
            return [], True
        if resp.status_code != 200:
            return [], False
        return _parse_rss_headline_titles(str(resp.text or ""), now_utc=now_utc), False
    except Exception as exc:
        log.debug("Yahoo RSS headline fallback failed for %s: %s", clean_sym, redact_secrets(repr(exc)))
        return [], False


# TradingView names end like "XPeng, Inc. ADR Sponsored Class A", which no headline repeats. "Holdings", "Industries"
# and "Group" stay: without them SCREEN Holdings, Powell Industries and Match Group are everyday words.
_LEGAL_NAME_TAIL_RE = re.compile(
    r"[\s,]+(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|n\.?v|s\.?a|s\.?e|a\.?g|ab|asa|oyj|spa"
    r"|kgaa|pbc|sponsored|adr|ads|class|depositary|depository|registered|registry|shs|ordinary|common|pref|pfd)\b.*$",
    re.IGNORECASE,
)
_LEGAL_SUFFIX_SHORT_FORMS = {"incorporated": "Inc", "corporation": "Corp", "company": "Co", "limited": "Ltd"}

# One-word names that are also everyday words or part of another listed company's name (Siemens Energy)
_EVERYDAY_ONE_WORD_NAMES = (_AMBIGUOUS_SINGLE_WORD_ALIASES - {"meta"}) | {
    "cadence", "canon", "coherent", "disco", "fuji", "glory", "go", "ly", "m3", "max", "olympus", "shibuya", "siemens",
    "sphere",
}

# Generic geographic / corporate words that alone cannot prove a scraped Yahoo headline belongs to a ticker.
_GENERIC_COMPANY_HEADLINE_WORDS = frozenset(
    {
        "china", "chinese", "hong", "kong", "taiwan", "japan", "japanese", "korea", "korean",
        "america", "american", "united", "states", "global", "world", "international", "national",
        "general", "first", "pacific", "asia", "asian", "europe", "european", "beijing", "shanghai",
        "shenzhen", "guangzhou", "hangzhou", "suzhou", "tokyo", "seoul", "taipei", "singapore",
        "group", "holding", "holdings", "industry", "industries", "industrial", "enterprise",
        "enterprises", "capital", "venture", "ventures", "partners", "digital", "tech", "technology",
        "technologies", "system", "systems", "semiconductor", "semiconductors", "microelectronics",
        "electronic", "electronics", "electric", "electrical", "energy", "power", "advanced",
        "materials", "scientific", "medical", "pharma", "pharmaceutical", "pharmaceuticals",
        "biotech", "biotechnology", "communications", "telecom", "software", "solutions",
        "network", "networks", "device", "devices", "component", "components", "optics", "optical",
        "photonics", "precision", "robotics", "automation", "aerospace", "defense", "aviation",
        "instrument", "instruments", "equipment", "manufacturing", "research", "laboratory", "labs",
        "data", "cloud", "computing", "computer", "computers", "intelligence", "intelligent",
        "information", "security", "services", "products", "corporation", "company", "limited",
        "canadian", "display", "displays", "innovation", "innovations", "solution", "solar", "nuclear",
        "uranium", "battery", "batteries", "metals", "chemical", "chemicals", "engineering", "motors",
        "mobile", "wireless", "usa",
    }
)


def _filter_company_relevant_headlines(
    titles: list[str],
    sym: str,
    company_name: str,
) -> list[str]:
    """Filter scraped Yahoo HTML/RSS headlines so generic US homepage/sidebar stories
    (e.g. OpenAI/CrowdStrike/Bitcoin cards on Asian quote pages like `6727.HK`) are dropped."""
    if not titles:
        return []
    clean_sym = str(sym or "").strip().upper()
    base_sym = clean_sym.split(".", 1)[0]
    _query, base_terms = _build_google_news_query_and_terms(clean_sym, company_name)
    terms: list[str] = list(base_terms)
    # Matched only as written: ONTO, NET and APP are tickers, "onto", "net" and "app" are in half the sidebar.
    exact_terms: list[str] = []

    if "." in clean_sym:
        terms.append(clean_sym.lower())
    if base_sym:
        if base_sym.isdigit():
            terms.extend([f"({base_sym})", f":{base_sym}", f"{base_sym}."])
            unpadded = base_sym.lstrip("0")
            if unpadded and len(unpadded) >= 3:
                terms.extend([f"({unpadded})", f":{unpadded}"])
        elif len(base_sym) >= 3 and base_sym.lower() not in _EVERYDAY_ONE_WORD_NAMES:
            exact_terms.append(base_sym)

    full_name = " ".join(str(company_name or "").split())
    short_name = _LEGAL_NAME_TAIL_RE.sub("", full_name).strip(" ,.-") or full_name
    # Strip parenthetical city/region qualifiers like "Transwarp Technology (Shanghai)"
    no_paren = re.sub(r"\([^)]*\)", " ", short_name)
    clean_words = [w.strip(" ,.-") for w in re.split(r"[\s/]+", no_paren) if w.strip(" ,.-")]
    # Anchor on the leading distinctive brand token (e.g. "photonix", "transwarp", "SDMC", "51World")
    for w in clean_words:
        wl = w.lower()
        if wl in _EVERYDAY_ONE_WORD_NAMES or wl in _GENERIC_COMPANY_HEADLINE_WORDS:
            continue
        if len(wl) >= 5 and wl.isalpha():
            terms.append(wl)
            break
        if len(w) >= 3 and re.fullmatch(r"[A-Z0-9]*[A-Z][A-Z0-9]*|\d+[A-Za-z]{3,}", w):
            exact_terms.append(w)
            break

    patterns = [
        re.compile(rf"{'(?<![A-Za-z0-9])' if t[0].isalnum() else ''}{re.escape(t)}(?![A-Za-z0-9])", flags)
        for group, flags in ((terms, re.IGNORECASE), (exact_terms, 0))
        for t in dict.fromkeys(group)
        if t
    ]
    return [t for t in titles if any(p.search(t) for p in patterns)]


def _build_google_news_query_and_terms(sym: str, company_name: str) -> tuple[str, tuple[str, ...]]:
    """Build a focused Google News RSS search query and the terms a headline must contain one of.

    Accepted are the full company name, a curated alias, or an unmistakable ticker form such as `(HLIT)` or
    `NYSE:SNAP`. A bare one-word name is not enough for US stocks (Box, Snap, Dow and Vertex also mean something
    else) or for `_EVERYDAY_ONE_WORD_NAMES`; those need "Box, Inc" or the ticker.
    """
    clean_sym = str(sym or "").strip().upper()
    base_sym = clean_sym.split(".", 1)[0]
    is_alpha_ticker = base_sym.isalpha() and len(base_sym) <= 5
    profile = TICKER_ENTITY_PROFILES.get(clean_sym)
    full_name = " ".join(str(company_name or "").split())
    short_name = _LEGAL_NAME_TAIL_RE.sub("", full_name).strip(" ,.-") or full_name

    # Prefer curated media-friendly brand name (e.g. "TSMC", "SK Hynix", "SMIC", "Foxconn") over
    # verbose legal strings ("Taiwan Semiconductor Manufacturing Co., Ltd.") when available.
    search_name = short_name
    if profile is not None:
        search_name = profile[1][0].title() if "(" in profile[0] and profile[1] else profile[0]
    if not search_name and not is_alpha_ticker:
        return "", ()
    needs_exact_match = " " not in search_name and (
        search_name.lower() in _EVERYDAY_ONE_WORD_NAMES or (profile is None and "." not in clean_sym)
    )

    legal_names: list[str] = []
    suffix = re.match(rf"{re.escape(short_name)}[\s,]+([A-Za-z.]+)", full_name) if short_name else None
    if suffix:
        word = suffix[1].replace(".", "")  # N.V. -> NV
        for form in dict.fromkeys((word, _LEGAL_SUFFIX_SHORT_FORMS.get(word.lower(), word))):
            legal_names += [f"{short_name} {form}", f"{short_name}, {form}"]

    ticker_forms: list[str] = []
    if is_alpha_ticker:
        ticker_forms = [f":{base_sym}", f"NYSE: {base_sym}", f"NASDAQ: {base_sym}"]
        if len(base_sym) >= 3:
            # "(SNAP)" alone is also the US food aid programme, so a ticker equal to the name needs the name before it
            same = base_sym == search_name.upper()
            ticker_forms += [f"${base_sym}", f"{search_name} ({base_sym})" if same else f"({base_sym})"]

    names = [search_name, short_name, *((profile[0], *profile[1]) if profile is not None else ())]
    if needs_exact_match:
        phrases = legal_names[:1]
        if is_alpha_ticker:
            phrases += [f"{search_name or base_sym} stock", f"NYSE:{base_sym}", f"NASDAQ:{base_sym}"]
        if not phrases:
            return "", ()
        query = "(" + " OR ".join(f'"{p}"' for p in phrases) + ") when:3d"
        names = [n for n in names if n.lower() != search_name.lower()]
    elif " " in search_name:
        query = f'"{search_name}" when:3d'
    elif not is_alpha_ticker:
        query = f'"{search_name}" (stock OR shares OR earnings OR semiconductor OR chip OR AI) when:3d'
    elif search_name.upper() == base_sym:
        query = f'"{base_sym}" (stock OR shares OR earnings) when:3d'
    else:
        query = f'"{search_name}" ({base_sym} OR stock OR shares OR earnings) when:3d'

    terms = [n for n in (" ".join(str(raw or "").split()) for raw in (*names, *legal_names)) if len(n) >= 3]
    return query, tuple(dict.fromkeys(t.lower() for t in (*terms, *ticker_forms)))


def _enrich_ticker_via_google_news_rss(
    session: requests.Session,
    sym: str,
    company_name: str,
    now_utc: datetime,
) -> tuple[list[str], bool]:
    """Fetch fresh (<=72h) company news headlines from Google News RSS (universal zero-auth fallback).

    Provides headline coverage for both US stocks and non-ADR Asian/European bellwethers
    (`8035.T`, `6857.T`, `BESI.AS`, `IFX.DE`, `0981.HK`) with strict company-name relevance checks.
    Returns `(news_titles, rate_limited)`.
    """
    query, req_terms = _build_google_news_query_and_terms(sym, company_name)
    if not query:
        return [], False
    try:
        params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        try:
            resp = session.get(
                _GOOGLE_NEWS_RSS_SEARCH_URL,
                params=params,
                headers=_RSS_HEADERS,
                timeout=10,
            )
        except TypeError:
            resp = session.get(_GOOGLE_NEWS_RSS_SEARCH_URL, params=params, timeout=10)
        if resp.status_code in (403, 429):
            log.warning(
                "Google News RSS HTTP %s for %s; disabling Google News RSS fallback for this cycle.",
                resp.status_code,
                sym,
            )
            return [], True
        if resp.status_code != 200:
            return [], False
        return (
            _parse_rss_headline_titles(
                str(resp.text or ""),
                now_utc=now_utc,
                required_terms=req_terms,
            ),
            False,
        )
    except Exception as exc:
        log.debug("Google News RSS fallback failed for %s: %s", sym, redact_secrets(repr(exc)))
        return [], False


def _fetch_finnhub_last_trade_utc(
    session: requests.Session,
    sym: str,
    api_key: str | None = None,
) -> datetime | None:
    """Fallback US market freshness probe via Finnhub `/api/v1/quote` (`t` epoch timestamp)."""
    key = _resolve_finnhub_api_key(api_key)
    if not key or not sym or "." in sym:
        return None
    try:
        try:
            resp = session.get(
                _FINNHUB_QUOTE_URL,
                params={"symbol": sym.upper()},
                headers={"X-Finnhub-Token": key, "Accept": "application/json"},
                timeout=10,
            )
        except TypeError:
            resp = session.get(
                _FINNHUB_QUOTE_URL,
                params={"symbol": sym.upper()},
                timeout=10,
            )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        if not isinstance(payload, dict):
            return None
        raw_t = payload.get("t")
        if raw_t is None:
            return None
        ts = int(raw_t)
        if ts > 1_500_000_000:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        return None
    except Exception as exc:
        log.debug(
            "Finnhub quote freshness probe failed for %s: %s",
            sym,
            redact_secrets(repr(exc), extra_secrets=(key,)),
        )
        return None


def _is_obvious_region_weekend_stale(region: _TradingViewRegion, now_utc: datetime) -> bool:
    """Local-timezone weekend guard when quote freshness HTML is unavailable."""
    local_dt = _region_local_now(region, now_utc)
    wd = local_dt.weekday()
    if wd == 6 and local_dt.hour >= 4:
        return True
    if wd == 0 and local_dt.hour < 9:
        return True
    return False


def _is_kosdaq_listing(indexes: Any) -> bool:
    """TradingView files KOSDAQ stocks under `KRX`; only their index membership tells them apart."""
    return isinstance(indexes, list) and any(
        isinstance(ix, dict) and str(ix.get("proname") or "").upper().startswith("KRX:KOSDAQ")
        for ix in indexes
    )


def _normalize_tv_symbol_to_yahoo(
    raw_name: Any,
    exchange: str,
    region: _TradingViewRegion,
    indexes: Any = None,
) -> str | None:
    """Convert a TradingView row `(name, exchange)` into a canonical Yahoo-compatible ticker."""
    base = str(raw_name or "").strip().upper()
    if not base:
        return None
    exch = (exchange or "").strip().upper()
    if exch not in region.exchanges:
        return None

    if region.is_us:
        return _is_candidate_equity_symbol(base)

    suffix_map = dict(region.exchange_to_yahoo_suffix)
    suffix = suffix_map.get(exch, "")
    if exch == "KRX" and _is_kosdaq_listing(indexes):
        suffix = suffix_map.get("KOSDAQ", suffix)
    if region.hk_pad_digits > 0 and base.isdigit():
        base = base.zfill(region.hk_pad_digits)
    # Short London tickers end in a dot on TradingView (`RR.`) but not on Yahoo (`RR.L`)
    base = base.rstrip(".")

    full_sym = f"{base}{suffix}" if suffix and not base.endswith(suffix) else base
    return _is_candidate_equity_symbol(full_sym)


def _fx_rate_for_row(row: dict[str, Any], region: _TradingViewRegion) -> float:
    """Resolve local-currency-per-USD FX factor from TradingView's `currency` column or region default."""
    cur = str(row.get("currency") or "").strip().upper()
    if cur and cur in _FX_PER_USD:
        return _FX_PER_USD[cur]
    return float(region.fx_per_usd)


def _market_cap_fx_per_usd(currency: Any, price_fx_per_usd: float) -> float:
    """FX factor for `market_cap_basic`: London prices are in pence (GBX), market caps in pounds."""
    if str(currency or "").strip().upper() == "GBX":
        return _FX_PER_USD["GBP"]
    return float(price_fx_per_usd)


def _epoch_to_utc(raw: Any) -> datetime | None:
    try:
        ts = int(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc) if 1_500_000_000 < ts < 10_000_000_000 else None


def _session_last_trade(session_open: datetime, region: _TradingViewRegion, now_utc: datetime) -> datetime:
    """Latest moment a session can have traded: now while it is open, its close afterwards."""
    return min(now_utc, session_open + timedelta(hours=region.session_hours))


def _benchmark_sessions(row: dict[str, Any]) -> list[tuple[datetime | None, float]]:
    """A benchmark's current and previous session as `(opened_at, pct_change)`, newest first."""
    sessions: list[tuple[datetime | None, float]] = []
    for time_col, change_col in (("time", "change"), ("time[1]", "change[1]")):
        try:
            sessions.append((_epoch_to_utc(row.get(time_col)), float(row.get(change_col))))
        except (TypeError, ValueError):
            continue
    return sessions


def _benchmark_return_for(
    sessions: list[tuple[datetime | None, float]],
    stock_open: datetime | None,
    same_market: bool,
) -> float | None:
    """Return the benchmark move that belongs to a stock's session, without look-ahead."""
    for bench_open, pct in sessions:
        if stock_open is None or bench_open is None:
            return pct if same_market else None
        if same_market:
            if bench_open.date() == stock_open.date() or abs(stock_open - bench_open) <= timedelta(hours=12):
                return pct
        elif timedelta(0) <= stock_open - bench_open <= timedelta(hours=24):
            return pct
    return None


def _tv_post_scan(
    session: requests.Session,
    payload: dict[str, Any],
    scan_url: str = _TRADINGVIEW_AMERICA_SCAN_URL,
    timeout: int = 12,
) -> tuple[list[dict[str, Any]], int | None, str]:
    """Issue a lightweight JSON POST to a TradingView public `/{region}/scan` endpoint."""
    post_fn = getattr(session, "post", None)
    if not callable(post_fn):
        return [], None, "session has no post()"
    cols = list(payload.get("columns") or _TRADINGVIEW_SCAN_COLUMNS)
    try:
        resp = post_fn(scan_url, json=payload, timeout=timeout)
        if resp.status_code != 200:
            return [], resp.status_code, redact_secrets(f"tradingview HTTP {resp.status_code}")
        raw = resp.json()
        rows = raw.get("data") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            return [], 200, ""
        parsed: list[dict[str, Any]] = []
        min_cols = len(_TRADINGVIEW_BASE_COLUMNS)
        for row in rows:
            if not isinstance(row, dict):
                continue
            vals = row.get("d")
            if not isinstance(vals, list) or len(vals) < min_cols:
                continue
            item = dict(zip(cols, vals))
            item["_tv_symbol"] = str(row.get("s") or "")
            parsed.append(item)
        return parsed, 200, ""
    except Exception as exc:
        return [], None, redact_secrets(repr(exc))


def _summarize_errors(errors: list[str]) -> str:
    unique = list(dict.fromkeys(errors))
    more = f"; +{len(unique) - 2} more" if len(unique) > 2 else ""
    return "; ".join(unique[:2]) + more


def _merit_key(cand: dict[str, Any]) -> tuple[Any, ...]:
    return cand["tier"], cand["strength"], cand["driver_move"]


def _select_balanced_global_candidates(
    scored_candidates: list[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Select up to `max_items` candidates balancing US valuation priority with international shocks."""
    limit = max(1, int(max_items))
    us_cands = sorted([c for c in scored_candidates if c.get("is_us")], key=_merit_key, reverse=True)
    intl_cands = sorted([c for c in scored_candidates if not c.get("is_us")], key=_merit_key, reverse=True)

    if not us_cands:
        return intl_cands[:limit]
    if not intl_cands:
        return us_cands[:limit]
    if limit == 1:
        return sorted(scored_candidates, key=_merit_key, reverse=True)[:1]

    intl_reserve = min(len(intl_cands), max(1, limit // 3))
    us_reserve = min(len(us_cands), max(1, limit - intl_reserve))

    selected: list[dict[str, Any]] = []
    selected_syms: set[str] = set()

    for cand in us_cands[:us_reserve]:
        selected.append(cand)
        selected_syms.add(cand["sym"])

    per_region_count: dict[str, int] = {}
    intl_picked = 0
    for cand in intl_cands:
        if intl_picked >= intl_reserve:
            break
        reg_slug = str(cand.get("region") or "intl")
        if per_region_count.get(reg_slug, 0) >= 2:
            continue
        selected.append(cand)
        selected_syms.add(cand["sym"])
        per_region_count[reg_slug] = per_region_count.get(reg_slug, 0) + 1
        intl_picked += 1

    if intl_picked < intl_reserve:
        for cand in intl_cands:
            if intl_picked >= intl_reserve:
                break
            if cand["sym"] in selected_syms:
                continue
            selected.append(cand)
            selected_syms.add(cand["sym"])
            intl_picked += 1

    if len(selected) < limit:
        remaining = sorted(
            [c for c in scored_candidates if c["sym"] not in selected_syms],
            key=_merit_key,
            reverse=True,
        )
        for cand in remaining:
            if len(selected) >= limit:
                break
            selected.append(cand)
            selected_syms.add(cand["sym"])

    selected.sort(key=_merit_key, reverse=True)
    return selected[:limit]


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
    fetch_yahoo_last_trade_fn: Callable[[requests.Session, str], tuple[datetime | None, int | None]],
    enrich_yahoo_html_fn: Callable[[requests.Session, str, datetime], tuple[dict[str, Any], list[str], bool]],
    max_html_checks: int = 16,
    regions: list[str] | tuple[str, ...] | None = None,
    finnhub_api_key: str | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Global multi-region equity valuation shock detector via TradingView Scanner + Step 6 news waterfall."""
    now_iso = now_utc.isoformat()
    broad_sym = eff_broad_bench or "QQQ"
    semi_sym = eff_semi_bench or "SMH"
    fh_key = _resolve_finnhub_api_key(finnhub_api_key)
    grace_minutes = _resolve_post_close_grace_minutes()

    active_region_configs = resolve_tradingview_regions(regions=regions)

    pinned_by_region: dict[str, list[tuple[str, str]]] = {}
    for p_sym in pinned_tickers[:30]:
        if "." not in p_sym:
            pinned_by_region.setdefault("america", []).append((p_sym, ""))
        else:
            dot_idx = p_sym.rfind(".")
            base_part, suf_part = p_sym[:dot_idx], p_sym[dot_idx:]
            reg_ex = _YAHOO_SUFFIX_TO_REGION_EXCHANGE.get(suf_part)
            if reg_ex is not None:
                reg_slug, exch_code = reg_ex
                pinned_by_region.setdefault(reg_slug, []).append((base_part, exch_code))

    configured_slugs = {r.slug for r in active_region_configs}
    # Regions added below for a pinned symbol only get that symbol looked up, not a market-wide scan
    discovery_slugs = set(configured_slugs) if use_dynamic else set()
    for extra_slug in pinned_by_region:
        if extra_slug not in configured_slugs and extra_slug in _TRADINGVIEW_REGION_REGISTRY:
            active_region_configs.append(_TRADINGVIEW_REGION_REGISTRY[extra_slug])
            configured_slugs.add(extra_slug)

    # First check whose trading time it is:
    # - Whenever US (`america`) is in its trading window (+ post-close grace), fetch ONLY US data.
    # - Outside US trading hours, fetch whichever non-US markets are currently open (can be multiple).
    needed_regions = [
        r for r in active_region_configs
        if r.slug in discovery_slugs or r.slug in pinned_by_region
    ]
    open_regions = [
        r for r in needed_regions
        if _is_region_market_open(r, now_utc, post_close_grace_minutes=grace_minutes)
    ]
    us_open_regions = [r for r in open_regions if r.is_us]
    if us_open_regions:
        open_regions = us_open_regions
    if not open_regions:
        return [], [], CollectorStatus(
            "market_anomaly",
            True,
            "ok",
            0,
            "discovered=0, market_closed_stale_benchmark, mode=tradingview",
        )

    # 1. Per-region live-session & holiday verification (only for currently selected open regions)
    fresh_regions: list[tuple[_TradingViewRegion, datetime | None, float]] = []
    oldest_fresh_trade = now_utc - timedelta(hours=float(max_bar_age_hours))
    any_stale_confirmed = False
    us_is_fresh = False
    html_rate_limited = False

    for reg in open_regions:
        probe_sym = broad_sym if reg.is_us else reg.freshness_probe_sym
        last_trade_dt: datetime | None = None
        probe_status: int | None = None
        if not html_rate_limited:
            last_trade_dt, probe_status = fetch_yahoo_last_trade_fn(session, probe_sym)
            if probe_status in (403, 429):
                html_rate_limited = True
        else:
            probe_status = 429

        if last_trade_dt is None and reg.is_us and fh_key:
            last_trade_dt = _fetch_finnhub_last_trade_utc(session, probe_sym, api_key=fh_key)

        if last_trade_dt is not None:
            age_h = max(0.0, (now_utc - last_trade_dt).total_seconds() / 3600.0)
            # Inside open market hours, a last-trade timestamp from a prior local date means today is a holiday.
            if age_h > float(max_bar_age_hours) or (
                _region_local_now(reg, last_trade_dt).date() != _region_local_now(reg, now_utc).date()
            ):
                any_stale_confirmed = True
                continue
            fresh_regions.append((reg, last_trade_dt, age_h))
            if reg.is_us:
                us_is_fresh = True
        else:
            fresh_regions.append((reg, None, 1.0))
            if reg.is_us:
                us_is_fresh = True

    # 2. Fetch US QQQ & SMH benchmarks when US is open & fresh
    us_bench: dict[str, list[tuple[datetime | None, float]]] = {}
    regional_bench_map: dict[str, tuple[str, list[tuple[datetime | None, float]]]] = {}
    errors: list[str] = []
    successful_tv_scans = 0  # discovery and pin lookups only: a benchmark by itself finds nothing
    unanswered = 0
    tv_stopped = ""

    def scan(payload: dict[str, Any], scan_url: str) -> tuple[list[dict[str, Any]], int | None, str]:
        """POST one scan, but send nothing more this cycle once TradingView refuses or goes silent."""
        nonlocal unanswered, tv_stopped
        if tv_stopped:
            return [], None, tv_stopped
        rows, code, err = _tv_post_scan(session, payload, scan_url=scan_url)
        unanswered = unanswered + 1 if code is None else 0
        if code in (403, 429) or unanswered >= 2:
            tv_stopped = err or f"tradingview HTTP {code}"
        return rows, code, err

    if us_is_fresh:
        bench_tickers = list(
            dict.fromkeys(
                f"{ex}:{sym}"
                for sym in (broad_sym, semi_sym)
                if sym
                for ex in ("NASDAQ", "NYSE", "AMEX")
            )
        )
        bench_rows, _b_code, b_err = scan(
            {"symbols": {"tickers": bench_tickers}, "columns": _BENCHMARK_COLUMNS},
            _TRADINGVIEW_AMERICA_SCAN_URL,
        )
        for br in bench_rows:
            b_sym = str(br.get("name") or "").strip().upper()
            b_sessions = _benchmark_sessions(br)
            if b_sym and b_sessions and b_sym not in us_bench:
                us_bench[b_sym] = b_sessions
        if not us_bench:
            errors.append(f"america: {b_err or f'no data for {broad_sym}/{semi_sym}'}")

    # 3. Scan each open, fresh region for gainers, losers, regional benchmark, and pinned symbols
    rows_by_sym: dict[str, tuple[dict[str, Any], bool, _TradingViewRegion, datetime | None, float]] = {}
    scanned_region_slugs: list[str] = []

    for reg_idx, (reg, reg_last_dt, reg_age_h) in enumerate(fresh_regions):
        if tv_stopped:
            not_scanned = ",".join(r.slug for r, _dt, _age in fresh_regions[reg_idx:])
            errors.insert(0, f"stopped early, not scanned: {not_scanned}")
            break
        reg_pins = pinned_by_region.get(reg.slug) or []
        reg_scanned = False

        if reg.is_us:
            home_bench = us_bench.get(broad_sym) or us_bench.get(semi_sym) or []
        else:
            rb_rows, _rb_code, rb_err = scan(
                {"symbols": {"tickers": list(reg.benchmark_tv_tickers)}, "columns": _BENCHMARK_COLUMNS},
                reg.scan_url,
            )
            home_bench = next((found for found in map(_benchmark_sessions, rb_rows) if found), [])
            if home_bench:
                regional_bench_map[reg.slug] = (reg.benchmark_label, home_bench)
            else:
                errors.append(f"{reg.slug}: {rb_err or 'no benchmark data'}")
        if not home_bench:
            continue  # without a benchmark, a market-wide rally looks like a shock in every stock
        bench_open = home_bench[0][0]
        if bench_open is not None and (
            _session_last_trade(bench_open, reg, now_utc) < oldest_fresh_trade
            or _region_local_now(reg, bench_open).date() != _region_local_now(reg, now_utc).date()
        ):
            any_stale_confirmed = True
            continue

        scan_columns = _TRADINGVIEW_SCAN_COLUMNS + list(reg.extra_columns)
        if reg.slug in discovery_slugs:
            local_mcap_floor = float(eff_min_mcap) * _market_cap_fx_per_usd(reg.currency, reg.fx_per_usd) * 0.85
            per_region_range = [0, 200] if reg.is_us else [0, 120]
            listing_filter = [
                {"left": "type", "operation": "in_range", "right": list(reg.security_types)},
                {"left": "exchange", "operation": "in_range", "right": sorted(reg.exchanges)},
                {"left": "sector", "operation": "not_in_range", "right": list(_TRADINGVIEW_EXCLUDED_SECTORS)},
                {"left": "market_cap_basic", "operation": "greater", "right": local_mcap_floor},
                {"left": "close", "operation": "greater", "right": float(reg.min_local_close)},
            ]
            if reg.home_listing_filter is not None:
                home_col, home_val = reg.home_listing_filter
                listing_filter.append({"left": home_col, "operation": "equal", "right": home_val})
            scan_specs = (
                (
                    [*listing_filter, {"left": "change", "operation": "greater", "right": float(min_pct_move)}],
                    {"sortBy": "change", "sortOrder": "desc"},
                ),
                (
                    [*listing_filter, {"left": "change", "operation": "less", "right": -float(min_pct_move)}],
                    {"sortBy": "change", "sortOrder": "asc"},
                ),
            )
            for flt, sort_spec in scan_specs:
                m_rows, m_code, m_err = scan(
                    {
                        "filter": flt,
                        "columns": scan_columns,
                        "sort": sort_spec,
                        "range": per_region_range,
                    },
                    reg.scan_url,
                )
                if m_code != 200:
                    if m_err:
                        errors.append(f"{reg.slug}: {m_err}")
                    continue
                successful_tv_scans += 1
                reg_scanned = True
                for r in m_rows:
                    exch = str(r.get("exchange") or "").strip().upper()
                    sym = _normalize_tv_symbol_to_yahoo(r.get("name"), exch, reg, r.get("indexes"))
                    if not sym:
                        continue
                    if sym not in rows_by_sym:
                        rows_by_sym[sym] = (r, False, reg, reg_last_dt, reg_age_h)

        if reg_pins:
            pin_tv_syms: list[str] = []
            kosdaq_pins = {base_sym for base_sym, exch_hint in reg_pins if exch_hint == "KOSDAQ"}
            for base_sym, exch_hint in reg_pins:
                if reg.is_us:
                    for ex in ("NASDAQ", "NYSE", "AMEX"):
                        pin_tv_syms.append(f"{ex}:{base_sym}")
                else:
                    ex_code = exch_hint or next(iter(reg.exchanges))
                    if ex_code == "KOSDAQ":
                        ex_code = "KRX"
                    pin_tv_syms.append(f"{ex_code}:{base_sym}")
                    if ex_code == "LSE":
                        pin_tv_syms.append(f"{ex_code}:{base_sym}.")
                    if reg.hk_pad_digits > 0 and base_sym.isdigit():
                        unpadded = base_sym.lstrip("0")
                        if unpadded and unpadded != base_sym:
                            pin_tv_syms.append(f"{ex_code}:{unpadded}")
            p_rows, p_code, p_err = scan(
                {"symbols": {"tickers": list(dict.fromkeys(pin_tv_syms))}, "columns": scan_columns},
                reg.scan_url,
            )
            if p_code != 200 and p_err:
                errors.append(f"{reg.slug}: {p_err}")
            elif p_code == 200:
                successful_tv_scans += 1
                reg_scanned = True
                for r in p_rows:
                    exch = str(r.get("exchange") or "").strip().upper()
                    if not r.get("indexes") and r.get("name") in kosdaq_pins:
                        exch = "KOSDAQ"  # small caps outside every index keep the suffix they were pinned with
                    sym = _normalize_tv_symbol_to_yahoo(r.get("name"), exch, reg, r.get("indexes"))
                    if sym:
                        rows_by_sym[sym] = (r, True, reg, reg_last_dt, reg_age_h)

        if reg_scanned:
            scanned_region_slugs.append(reg.slug)

    discovered_count = len(rows_by_sym)
    reg_note = f", regions={','.join(scanned_region_slugs)}" if len(scanned_region_slugs) > 1 else ""
    if not rows_by_sym:
        if successful_tv_scans == 0 and errors:
            return [], [], CollectorStatus("market_anomaly", True, "error", 0, _summarize_errors(errors))
        outcome = "market_closed_stale_benchmark" if successful_tv_scans == 0 and any_stale_confirmed else "shocks=0"
        err_note = f" ({_summarize_errors(errors)})" if errors else ""
        return [], [], CollectorStatus(
            "market_anomaly", True, "ok", 0, f"discovered=0, {outcome}, mode=tradingview{reg_note}{err_note}"
        )

    # 4. Score candidates with exact USD liquidity/market-cap hygiene & shrunk-beta excess returns
    scored_candidates: list[dict[str, Any]] = []
    checked = 0
    without_benchmark = 0
    for sym, (row, is_pinned, reg, reg_last_dt, reg_age_h) in rows_by_sym.items():
        try:
            close_p = float(row.get("close") or 0.0)
            pct_change = float(row.get("change"))
            vol = float(row.get("volume") or 0.0)
        except (TypeError, ValueError):
            continue
        if close_p <= 0.0:
            continue
        checked += 1

        session_open = _epoch_to_utc(row.get("time"))
        last_trade_dt = reg_last_dt
        if session_open is not None:
            session_end = _session_last_trade(session_open, reg, now_utc)
            if last_trade_dt is None or not session_open <= last_trade_dt <= session_end:
                last_trade_dt = session_end
            if last_trade_dt < oldest_fresh_trade:
                continue

        fx_per_usd = _fx_rate_for_row(row, reg)
        dollar_vol_usd = (close_p * vol) / max(1e-6, fx_per_usd)
        avg_vol_10d = 0.0
        raw_avg_vol = row.get("average_volume_10d_calc")
        if raw_avg_vol is not None:
            try:
                av = float(raw_avg_vol)
                if av > 0.0:
                    avg_vol_10d = av
            except (TypeError, ValueError):
                avg_vol_10d = 0.0
        # Gate liquidity on max(today's cumulative volume, 10-day average volume) so liquid stocks
        # aren't silently dropped during the first 30-90 minutes after market open.
        eff_dollar_vol_usd = (close_p * max(vol, avg_vol_10d)) / max(1e-6, fx_per_usd)

        mcap_usd: float | None = None
        if row.get("market_cap_basic") is not None:
            try:
                raw_mcap = float(row["market_cap_basic"])
                if raw_mcap > 0.0:
                    mcap_fx = _market_cap_fx_per_usd(row.get("currency") or reg.currency, fx_per_usd)
                    mcap_usd = raw_mcap / max(1e-6, mcap_fx)
            except (TypeError, ValueError):
                mcap_usd = None

        if not is_pinned:
            if vol <= 0.0 or close_p < float(reg.min_local_close) or eff_dollar_vol_usd < float(eff_min_dollar_vol):
                continue
            if mcap_usd is not None and mcap_usd < float(eff_min_mcap):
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

        is_mega_const = sym in _MEGA_LOCAL_INDEX_CONSTITUENTS
        bench: tuple[str, float] | None = None
        if reg.is_us or is_mega_const:
            for us_sym in (semi_sym, broad_sym) if is_semi else (broad_sym, semi_sym):
                us_pct = _benchmark_return_for(us_bench.get(us_sym, []), session_open, same_market=reg.is_us)
                if us_pct is not None:
                    bench = (us_sym, us_pct)
                    break
        if bench is None and not reg.is_us:
            reg_label, reg_sessions = regional_bench_map[reg.slug]
            reg_pct = _benchmark_return_for(reg_sessions, session_open, same_market=True)
            if reg_pct is not None:
                bench = (reg_label, 0.60 * reg_pct if is_mega_const else reg_pct)
        if bench is None:
            without_benchmark += 1
            continue
        bench_sym, bench_pct = bench

        raw_beta = row.get("beta_1_year")
        beta = 1.0
        if raw_beta is not None:
            try:
                beta = max(0.3, min(2.5, 0.75 * float(raw_beta) + 0.25 * 1.0))
            except (TypeError, ValueError):
                beta = 1.0
        beta = round(beta, 2)

        excess_pct = pct_change - beta * bench_pct
        if abs(excess_pct) < float(eff_min_excess):
            continue

        vol_m = row.get("Volatility.M")
        est_std = 2.5
        if vol_m is not None:
            try:
                vm_f = float(vol_m)
                if vm_f > 0.0:
                    est_std = max(float(min_std_floor), vm_f / 1.4)
            except (TypeError, ValueError):
                pass
        return_z = excess_pct / est_std

        raw_rel_vol = row.get("relative_volume_10d_calc")
        try:
            rel_vol = float(raw_rel_vol) if raw_rel_vol is not None and float(raw_rel_vol) > 0.0 else 1.0
        except (TypeError, ValueError):
            rel_vol = 1.0

        # Use time-of-day normalized intraday RVOL during active session hours so early-session
        # volume surges aren't understated by cumulative-vs-full-day `relative_volume_10d_calc`.
        if session_open is not None and now_utc < session_open + timedelta(hours=reg.session_hours):
            raw_intra_rvol = row.get("relative_volume_intraday|5")
            if raw_intra_rvol is not None:
                try:
                    irv = float(raw_intra_rvol)
                    if irv > rel_vol:
                        rel_vol = min(irv, 25.0)
                except (TypeError, ValueError):
                    pass

        if abs(return_z) < float(min_return_z) and rel_vol < float(min_rel_volume):
            continue

        driver_move = abs(excess_pct)
        mcap_bonus = (
            min(8.0, math.log10(mcap_usd / 1e9) * 3.0)
            if (mcap_usd is not None and mcap_usd > 1e9)
            else 0.0
        )
        strength = round(
            min(
                100.0,
                22.0
                + min(38.0, driver_move * 4.2)
                + min(25.0, abs(return_z) * 8.0)
                + min(15.0, max(0.0, rel_vol - 1.0) * 10.0)
                + mcap_bonus,
            ),
            1,
        )
        scored_candidates.append(
            {
                "sym": sym,
                "is_pinned": is_pinned,
                "is_us": reg.is_us,
                "region": reg.slug,
                "obs_dt": last_trade_dt or now_utc,
                "bar_age_h": (now_utc - last_trade_dt).total_seconds() / 3600.0 if last_trade_dt else reg_age_h,
                "company_name": company_name,
                "sector": sector,
                "industry": industry,
                "mcap": mcap_usd,
                "dollar_vol_usd": dollar_vol_usd,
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

    # Select up to `max_items` slots directly (no deduplication stage needed since US trading
    # hours fetch only US and non-US hours fetch only open non-US markets), keeping spares for
    # candidates rejected during Step 6 news enrichment.
    primary_list = _select_balanced_global_candidates(scored_candidates, max_items=max_items)
    picked_syms = {c["sym"] for c in primary_list}
    us_spares = deque(
        sorted(
            (c for c in scored_candidates if c["sym"] not in picked_syms and c.get("is_us")),
            key=_merit_key,
            reverse=True,
        )
    )
    intl_spares = deque(
        sorted(
            (c for c in scored_candidates if c["sym"] not in picked_syms and not c.get("is_us")),
            key=_merit_key,
            reverse=True,
        )
    )

    # 5. Step 6 News Enrichment Waterfall:
    #    Yahoo quote HTML -> Finnhub (if key set) -> Yahoo Finance RSS -> Google News RSS.
    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    enrich_limit = max(0, min(int(max_items), int(max_html_checks)))
    n_primary_us = sum(1 for c in primary_list if c.get("is_us"))
    n_primary_intl = len(primary_list) - n_primary_us
    intl_html_reserve = (
        min(n_primary_intl, max(1, (enrich_limit + 1) // 3))
        if (n_primary_us > 0 and n_primary_intl > 0 and len(primary_list) > enrich_limit and enrich_limit >= 2)
        else 0
    )
    remaining_primary_intl = n_primary_intl
    html_enrich_calls = 0
    intl_html_calls = 0
    finnhub_rate_limited = False
    yahoo_rss_rate_limited = False
    gnews_rate_limited = False
    fallback_sources: list[str] = []

    def _note_fallback(source_name: str) -> None:
        if source_name not in fallback_sources:
            fallback_sources.append(source_name)

    queue: deque[tuple[dict[str, Any], bool]] = deque((c, True) for c in primary_list)
    max_attempts = max(int(max_items), int(max_items) + 8)
    attempts = 0

    while queue and len(catalysts) < max_items and attempts < max_attempts:
        cand, is_primary = queue.popleft()
        attempts += 1
        if is_primary and not cand.get("is_us"):
            remaining_primary_intl = max(0, remaining_primary_intl - 1)

        sym = cand["sym"]
        company_name = cand["company_name"]
        sector = cand["sector"]
        industry = cand["industry"]
        news_titles: list[str] = []

        # Tier 1: Yahoo quote HTML (metadata + legacy stream), then the ticker's Yahoo news page
        needed_for_intl = min(remaining_primary_intl, max(0, intl_html_reserve - intl_html_calls))
        allow_yahoo_html = (
            not html_rate_limited
            and html_enrich_calls < enrich_limit
            and (not cand["is_us"] or (enrich_limit - html_enrich_calls) > needed_for_intl)
        )
        if allow_yahoo_html:
            html_enrich_calls += 1
            if not cand["is_us"]:
                intl_html_calls += 1
            q_meta, raw_yahoo_titles, s_rl = enrich_yahoo_html_fn(session, sym, now_utc)
            if s_rl:
                html_rate_limited = True
            # Kept even when rate-limited: the quote page may have loaded and only the news page been refused
            company_name = q_meta.get("company_name") or company_name
            sector = q_meta.get("sector") or sector
            industry = q_meta.get("industry") or industry
            news_titles = _filter_company_relevant_headlines(raw_yahoo_titles, sym, company_name)

        # Tier 2: Finnhub official JSON API (when FINNHUB_API_KEY is configured)
        if not news_titles and fh_key and not finnhub_rate_limited:
            fh_titles, fh_rl = _enrich_ticker_via_finnhub_news(
                session=session,
                sym=sym,
                now_utc=now_utc,
                api_key=fh_key,
            )
            if fh_rl:
                finnhub_rate_limited = True
            elif fh_titles:
                news_titles = fh_titles
                _note_fallback("finnhub")

        # Tier 3: Yahoo Finance RSS 2.0 headline feed (zero-auth, US + non-US Yahoo tickers)
        if not news_titles and not yahoo_rss_rate_limited:
            yrss_titles, yrss_rl = _enrich_ticker_via_yahoo_rss(
                session=session,
                sym=sym,
                now_utc=now_utc,
            )
            if yrss_rl:
                yahoo_rss_rate_limited = True
            elif yrss_titles:
                filtered_yrss = _filter_company_relevant_headlines(yrss_titles, sym, company_name)
                if filtered_yrss:
                    news_titles = filtered_yrss
                    _note_fallback("yahoo_rss")

        # Tier 4: Google News RSS search (universal zero-auth fallback with relevance check)
        if not news_titles and not gnews_rate_limited:
            gn_titles, gn_rl = _enrich_ticker_via_google_news_rss(
                session=session,
                sym=sym,
                company_name=company_name,
                now_utc=now_utc,
            )
            if gn_rl:
                gnews_rate_limited = True
            elif gn_titles:
                news_titles = gn_titles
                _note_fallback("google_news")

        if not cand["is_pinned"]:
            if not _is_tech_or_deeptech_equity(sym, company_name, sector, industry, news_titles):
                # Prefer a spare from the same side to keep balance intact, unless only the other
                # side still has a clear tech stock: retrying unclear ones uses up the attempts.
                same_q = us_spares if cand["is_us"] else intl_spares
                other_q = intl_spares if cand["is_us"] else us_spares
                if same_q and (not other_q or same_q[0]["tier"] >= other_q[0]["tier"]):
                    queue.append((same_q.popleft(), False))
                elif other_q:
                    queue.append((other_q.popleft(), False))
                continue

        if not news_titles:
            log.info(
                "Market shock %s (%s) had 0 fresh (<=72h) headlines across HTML/Finnhub/Yahoo RSS/Google News.",
                sym,
                company_name or sym,
            )

        company, aliases, domain_kws = _derive_dynamic_company_aliases(
            sym=sym,
            company_name=company_name,
            industry=industry,
            news_titles=news_titles,
        )

        obs_dt: datetime = cand["obs_dt"]
        day_tag = obs_dt.strftime("%Y%m%d")
        age_h = max(1.0, min(48.0, cand["bar_age_h"] if cand["bar_age_h"] > 0.0 else 1.0))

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

        ex_sign = "+" if excess_pct > 0 else ""
        label = (
            f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
            f"({ex_sign}{excess_pct:.1f}% vs {bench_sym}{beta_tag}, z={return_z:+.1f}σ, {rel_vol:.1f}x vol)"
        )
        move_desc = (
            f"{sign}{pct_change:.2f}% move ({ex_sign}{excess_pct:.2f}% vs {bench_sym} at β={beta:.2f}; "
            f"1m vol z={return_z:+.2f}, {rel_vol:.2f}x vol)"
        )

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

        extra_tags = [cand["region"]] if not cand["is_us"] else []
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
                    dict.fromkeys(
                        [sym.lower(), company.lower()] + extra_tags + list(aliases[:3]) + list(domain_kws[:4])
                    )
                )[:8],
                age_hours=age_h,
            )
        )

    # Strongest first, as the Polymarket collector returns them; spares were appended last
    paired = sorted(zip(catalysts, signals), key=lambda pair: pair[0].catalyst_strength, reverse=True)
    catalysts = [cat for cat, _sig in paired]
    signals = [sig for _cat, sig in paired]

    if without_benchmark:
        errors.append(f"{without_benchmark} stock(s) had no benchmark for their session")
    fb_note = f", news_fallback={','.join(fallback_sources)}" if fallback_sources else ""
    err_note = f" ({_summarize_errors(errors)})" if errors else ""
    detail = (
        f"discovered={discovered_count}, checked={checked}, shocks={len(catalysts)}, "
        f"mode=tradingview{reg_note}{fb_note}{err_note}"
    )
    return signals, catalysts, CollectorStatus("market_anomaly", True, "ok", len(signals), detail)
