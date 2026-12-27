"""Global Multi-Region TradingView Equity Scanner & Finnhub Step 6 News/Quote Fallback.

Zero extra pip dependencies (pure `requests` + stdlib — safe for 1 vCPU / 1 GB VPS):
1. Multi-Region TradingView Public Scanner (`america`, `taiwan`, `japan`, `korea`,
   `netherlands`, `germany`, `hongkong`, plus optional `uk`, `france`, `switzerland`):
   - Converts local-currency `market_cap_basic` and daily dollar volume (`close * volume`)
     to USD so institutional floors (`>= $1B` market cap, `>= $5M` daily volume) are exact
     apples-to-apples across exchanges without dropping low-nominal Asian bellwethers
     (e.g., UMC, SMIC, Lenovo, SoftBank Corp).
   - Evaluates freshness independently per region (Yahoo `/quote/{probe}/`, optional
     Finnhub `/api/v1/quote` fallback for US, and local-timezone weekend guards) so Asian
     and European trading sessions fire normally even when US markets are closed.
   - Benchmarks US stocks against `SMH`/`QQQ` and non-US stocks against same-day regional
     ETFs (`TWSE:0050`, `TSE:1321`, `KRX:069500`, `EURONEXT:TDT`, `XETR:EXS1`, `HKEX:3033`)
     with self-concentration damping for mega-weight index constituents (`2330.TW`, `ASML.AS`,
     `000660.KS`, `005930.KS`, `0700.HK`, `9988.HK`).
   - Deduplicates dual-listed ADRs / home shares (`TSM`/`2330.TW`, `ASML`/`ASML.AS`,
     `BABA`/`9988.HK`) and applies balanced US + International slot selection with a
     log-scaled institutional market-cap conviction lift so US stocks stay well-valued
     while major international shocks are never crowded out.
2. Finnhub Official REST Fallback (`FINNHUB_API_KEY`, sent via `X-Finnhub-Token` header):
   - Step 6 News Fallback (`GET /api/v1/company-news`): triggers automatically whenever
     Yahoo `/quote/{sym}/` (or `/v1/finance/search`) returns 0 fresh headlines or hits
     HTTP `403`/`429`, mapping dual-listed non-US symbols to their US ADR ticker when
     available and strictly enforcing the 72h freshness window.
   - Step 3 US Freshness Fallback (`GET /api/v1/quote?symbol=QQQ`): supplies exact US
     last-trade timestamp if Yahoo `/quote/QQQ/` is unavailable.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import requests

from src.market_taxonomy import (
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

# Core 15 columns (backwards-compatible with 15-item fixtures) + optional 16th `currency` column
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
_TRADINGVIEW_SCAN_COLUMNS: list[str] = _TRADINGVIEW_BASE_COLUMNS + ["currency"]

_FINNHUB_COMPANY_NEWS_URL = "https://finnhub.io/api/v1/company-news"
_FINNHUB_QUOTE_URL = "https://finnhub.io/api/v1/quote"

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

# Dual-listed home-market symbols mapped to US ADR tickers (for Finnhub US news & dedup)
_NON_US_TO_FINNHUB_US_ADR: dict[str, str] = {
    "2330.TW": "TSM",
    "2303.TW": "UMC",
    "3711.TW": "ASX",
    "ASML.AS": "ASML",
    "9988.HK": "BABA",
    "9888.HK": "BIDU",
    "9618.HK": "JD",
    "6758.T": "SONY",
    "STMPA.PA": "STM",
    "AZN.L": "AZN",
}

_DUAL_LISTING_CANONICAL: dict[str, str] = {
    "TSM": "TSMC",
    "2330.TW": "TSMC",
    "UMC": "UMC",
    "2303.TW": "UMC",
    "ASX": "ASE_TECH",
    "3711.TW": "ASE_TECH",
    "ASML": "ASML",
    "ASML.AS": "ASML",
    "BABA": "ALIBABA",
    "9988.HK": "ALIBABA",
    "BIDU": "BAIDU",
    "9888.HK": "BAIDU",
    "JD": "JD",
    "9618.HK": "JD",
    "SONY": "SONY",
    "6758.T": "SONY",
    "STM": "STMICRO",
    "STMPA.PA": "STMICRO",
    "AZN": "ASTRAZENECA",
    "AZN.L": "ASTRAZENECA",
    "TCEHY": "TENCENT",
    "0700.HK": "TENCENT",
}

# Mega-weight home-index constituents (15%-55% of their local ETF) whose own shock moves
# their local benchmark heavily; apply 0.60x local-benchmark damping when US SMH is stale.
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
    is_us: bool = False
    hk_pad_digits: int = 0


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
        is_us=True,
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
        hk_pad_digits=4,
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
            ts_int = 0
            if raw_dt is not None:
                try:
                    ts_int = int(raw_dt)
                    pub_dt = datetime.fromtimestamp(ts_int, tz=timezone.utc)
                    if (now_utc - pub_dt).total_seconds() / 3600.0 > 72.0:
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
    """Local-timezone weekend guard when quote freshness HTML is unavailable.

    Sunday >= 04:00 local time through Monday < 09:00 local time is guaranteed >= 35-36h past
    Friday's local equity close (aligning exactly with Sun 09:00 UTC .. Mon 14:00 UTC for US EST).
    """
    local_dt = now_utc + timedelta(hours=int(region.utc_offset_hours))
    wd = local_dt.weekday()
    if wd == 6 and local_dt.hour >= 4:
        return True
    if wd == 0 and local_dt.hour < 9:
        return True
    return False


def _normalize_tv_symbol_to_yahoo(
    raw_name: Any,
    exchange: str,
    region: _TradingViewRegion,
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
    if region.hk_pad_digits > 0 and base.isdigit():
        base = base.zfill(region.hk_pad_digits)

    full_sym = f"{base}{suffix}" if suffix and not base.endswith(suffix) else base
    return _is_candidate_equity_symbol(full_sym)


def _fx_rate_for_row(row: dict[str, Any], region: _TradingViewRegion) -> float:
    """Resolve local-currency-per-USD FX factor from TradingView's `currency` column or region default."""
    cur = str(row.get("currency") or "").strip().upper()
    if cur and cur in _FX_PER_USD:
        return _FX_PER_USD[cur]
    return float(region.fx_per_usd)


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


def _deduplicate_dual_listed_candidates(
    scored_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse dual-listed ADR / home-exchange duplicates (e.g. `TSM` vs `2330.TW`, `ASML` vs `ASML.AS`).

    Keeps the stronger shock, preferring the US ADR when strengths are within 3.0 points
    (since US ADRs have deeper USD liquidity and richer English news coverage).
    """
    best_by_entity: dict[str, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []

    for cand in scored_candidates:
        canon = _DUAL_LISTING_CANONICAL.get(cand["sym"])
        if not canon:
            passthrough.append(cand)
            continue
        prev = best_by_entity.get(canon)
        if prev is None:
            best_by_entity[canon] = cand
            continue
        cand_is_us = bool(cand.get("is_us"))
        prev_is_us = bool(prev.get("is_us"))
        strength_diff = float(cand["strength"]) - float(prev["strength"])
        if abs(strength_diff) <= 3.0 and cand_is_us != prev_is_us:
            if cand_is_us:
                best_by_entity[canon] = cand
        elif (cand["tier"], cand["strength"], cand["driver_move"]) > (
            prev["tier"],
            prev["strength"],
            prev["driver_move"],
        ):
            best_by_entity[canon] = cand

    return passthrough + list(best_by_entity.values())


def _select_balanced_global_candidates(
    scored_candidates: list[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Select up to `max_items` candidates balancing US valuation priority with international shocks.

    - When only US OR only international shocks exist (e.g. Asia open while US is closed),
      100% of `max_items` go to the active markets.
    - When BOTH US and international shocks exist in the same cycle:
      * Reserves up to `max_items // 3` (at least 1 when `max_items >= 2`) for international
        shocks (capped at 2 per non-US country in Pass 1 for geographic diversity) so major
        TSMC / ASML / Advantest / SK Hynix / SMIC shocks are never crowded out by US volume.
      * Reserves the remaining majority (`max_items - intl_reserve`, ~67%) for US shocks so
        US stocks always remain well-valued and cannot be flooded by volatile regional small-caps.
      * Backfills any unused slots strictly by merit `(tier, strength, driver_move)`.
    """
    limit = max(1, int(max_items))
    rank_key = lambda c: (c["tier"], c["strength"], c["driver_move"])

    us_cands = sorted([c for c in scored_candidates if c.get("is_us")], key=rank_key, reverse=True)
    intl_cands = sorted([c for c in scored_candidates if not c.get("is_us")], key=rank_key, reverse=True)

    if not us_cands:
        return intl_cands[:limit]
    if not intl_cands:
        return us_cands[:limit]
    if limit == 1:
        return sorted(scored_candidates, key=rank_key, reverse=True)[:1]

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
            key=rank_key,
            reverse=True,
        )
        for cand in remaining:
            if len(selected) >= limit:
                break
            selected.append(cand)
            selected_syms.add(cand["sym"])

    selected.sort(key=rank_key, reverse=True)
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
    max_html_checks: int = 8,
    regions: list[str] | tuple[str, ...] | None = None,
    finnhub_api_key: str | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Cloud-IP friendly `$0` global multi-region equity valuation shock detector via TradingView Scanner."""
    now_iso = now_utc.isoformat()
    broad_sym = eff_broad_bench or "QQQ"
    semi_sym = eff_semi_bench or "SMH"
    fh_key = _resolve_finnhub_api_key(finnhub_api_key)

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
    for extra_slug in pinned_by_region:
        if extra_slug not in configured_slugs and extra_slug in _TRADINGVIEW_REGION_REGISTRY:
            active_region_configs.append(_TRADINGVIEW_REGION_REGISTRY[extra_slug])
            configured_slugs.add(extra_slug)

    # 1. Per-region freshness & holiday/weekend check
    fresh_regions: list[tuple[_TradingViewRegion, datetime | None, float]] = []
    any_stale_confirmed = False
    us_is_fresh = False

    for reg in active_region_configs:
        probe_sym = broad_sym if reg.is_us else reg.freshness_probe_sym
        last_trade_dt, probe_status = fetch_yahoo_last_trade_fn(session, probe_sym)
        if last_trade_dt is None and reg.is_us and fh_key:
            last_trade_dt = _fetch_finnhub_last_trade_utc(session, probe_sym, api_key=fh_key)

        if last_trade_dt is not None:
            age_h = max(0.0, (now_utc - last_trade_dt).total_seconds() / 3600.0)
            if age_h > float(max_bar_age_hours):
                any_stale_confirmed = True
                continue
            fresh_regions.append((reg, last_trade_dt, age_h))
            if reg.is_us:
                us_is_fresh = True
        else:
            if not reg.is_us and probe_status == 404:
                continue
            if _is_obvious_region_weekend_stale(reg, now_utc):
                any_stale_confirmed = True
                continue
            fresh_regions.append((reg, None, 1.0))
            if reg.is_us:
                us_is_fresh = True

    if not fresh_regions:
        detail = (
            "discovered=0, market_closed_stale_benchmark, mode=tradingview"
            if any_stale_confirmed
            else "discovered=0, shocks=0, mode=tradingview"
        )
        return [], [], CollectorStatus("market_anomaly", True, "ok", 0, detail)

    # 2. Fetch US QQQ & SMH benchmarks when US is fresh
    bench_pct_map: dict[str, float] = {}
    regional_bench_map: dict[str, tuple[str, float]] = {}
    errors: list[str] = []
    successful_tv_scans = 0

    if us_is_fresh:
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
            scan_url=_TRADINGVIEW_AMERICA_SCAN_URL,
        )
        if b_code == 200:
            successful_tv_scans += 1
            for br in bench_rows:
                sym = str(br.get("name") or "").strip().upper()
                chg = br.get("change")
                if sym and chg is not None and sym not in bench_pct_map:
                    try:
                        bench_pct_map[sym] = float(chg)
                    except (TypeError, ValueError):
                        pass
        else:
            errors.append(b_err or f"tradingview HTTP {b_code}")
            if len(fresh_regions) == 1 and fresh_regions[0][0].is_us:
                return [], [], CollectorStatus(
                    "market_anomaly", True, "error", 0, b_err or f"tradingview HTTP {b_code}"
                )

    # 3. Scan each fresh region for gainers, losers, regional benchmark, and pinned symbols
    rows_by_sym: dict[str, tuple[dict[str, Any], bool, _TradingViewRegion, datetime | None, float]] = {}
    scanned_region_slugs: list[str] = []

    for reg, reg_last_dt, reg_age_h in fresh_regions:
        reg_scanned = False

        if not reg.is_us and reg.benchmark_tv_tickers:
            rb_rows, rb_code, _rb_err = _tv_post_scan(
                session,
                {"symbols": {"tickers": list(reg.benchmark_tv_tickers)}, "columns": _TRADINGVIEW_SCAN_COLUMNS},
                scan_url=reg.scan_url,
            )
            if rb_code == 200:
                successful_tv_scans += 1
                reg_scanned = True
                for rbr in rb_rows:
                    chg = rbr.get("change")
                    if chg is not None:
                        try:
                            regional_bench_map[reg.slug] = (reg.benchmark_label, float(chg))
                            break
                        except (TypeError, ValueError):
                            pass

        if use_dynamic:
            local_mcap_floor = float(eff_min_mcap) * float(reg.fx_per_usd) * 0.85
            per_region_range = [0, 60] if reg.is_us else [0, 40]
            scan_specs = (
                (
                    [
                        {"left": "type", "operation": "equal", "right": "stock"},
                        {"left": "market_cap_basic", "operation": "greater", "right": local_mcap_floor},
                        {"left": "close", "operation": "greater", "right": float(reg.min_local_close)},
                        {"left": "change", "operation": "greater", "right": float(min_pct_move)},
                    ],
                    {"sortBy": "change", "sortOrder": "desc"},
                ),
                (
                    [
                        {"left": "type", "operation": "equal", "right": "stock"},
                        {"left": "market_cap_basic", "operation": "greater", "right": local_mcap_floor},
                        {"left": "close", "operation": "greater", "right": float(reg.min_local_close)},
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
                        "range": per_region_range,
                    },
                    scan_url=reg.scan_url,
                )
                if m_code != 200:
                    if m_err:
                        errors.append(f"{reg.slug}: {m_err}")
                    continue
                successful_tv_scans += 1
                reg_scanned = True
                for r in m_rows:
                    exch = str(r.get("exchange") or "").strip().upper()
                    sym = _normalize_tv_symbol_to_yahoo(r.get("name"), exch, reg)
                    if not sym:
                        continue
                    if sym not in rows_by_sym:
                        rows_by_sym[sym] = (r, False, reg, reg_last_dt, reg_age_h)

        reg_pins = pinned_by_region.get(reg.slug) or []
        if reg_pins:
            pin_tv_syms: list[str] = []
            for base_sym, exch_hint in reg_pins:
                if reg.is_us:
                    for ex in ("NASDAQ", "NYSE", "AMEX"):
                        pin_tv_syms.append(f"{ex}:{base_sym}")
                else:
                    ex_code = exch_hint or next(iter(reg.exchanges))
                    pin_tv_syms.append(f"{ex_code}:{base_sym}")
                    if reg.hk_pad_digits > 0 and base_sym.isdigit():
                        unpadded = base_sym.lstrip("0")
                        if unpadded and unpadded != base_sym:
                            pin_tv_syms.append(f"{ex_code}:{unpadded}")
            p_rows, p_code, p_err = _tv_post_scan(
                session,
                {"symbols": {"tickers": list(dict.fromkeys(pin_tv_syms))}, "columns": _TRADINGVIEW_SCAN_COLUMNS},
                scan_url=reg.scan_url,
            )
            if p_code != 200 and p_err:
                errors.append(f"{reg.slug}: {p_err}")
            elif p_code == 200:
                successful_tv_scans += 1
                reg_scanned = True
                for r in p_rows:
                    exch = str(r.get("exchange") or "").strip().upper()
                    sym = _normalize_tv_symbol_to_yahoo(r.get("name"), exch, reg)
                    if sym:
                        rows_by_sym[sym] = (r, True, reg, reg_last_dt, reg_age_h)

        if reg_scanned:
            scanned_region_slugs.append(reg.slug)

    discovered_count = len(rows_by_sym)
    if not rows_by_sym:
        if successful_tv_scans == 0 and errors:
            return [], [], CollectorStatus("market_anomaly", True, "error", 0, "; ".join(errors[:2]))
        reg_note = f", regions={','.join(scanned_region_slugs)}" if len(scanned_region_slugs) > 1 else ""
        return [], [], CollectorStatus(
            "market_anomaly", True, "ok", 0, f"discovered=0, shocks=0, mode=tradingview{reg_note}"
        )

    # 4. Score candidates with exact USD liquidity/market-cap hygiene & shrunk-beta excess returns
    scored_candidates: list[dict[str, Any]] = []
    checked = 0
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

        fx_per_usd = _fx_rate_for_row(row, reg)
        dollar_vol_usd = (close_p * vol) / max(1e-6, fx_per_usd)

        mcap_usd: float | None = None
        if row.get("market_cap_basic") is not None:
            try:
                raw_mcap = float(row["market_cap_basic"])
                if raw_mcap > 0.0:
                    mcap_fx = (
                        _FX_PER_USD["GBP"]
                        if str(row.get("currency") or reg.currency).upper() == "GBX"
                        else fx_per_usd
                    )
                    mcap_usd = raw_mcap / max(1e-6, mcap_fx)
            except (TypeError, ValueError):
                mcap_usd = None

        if not is_pinned:
            if close_p < float(reg.min_local_close) or dollar_vol_usd < float(eff_min_dollar_vol):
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

        bench_sym = ""
        bench_pct: float | None = None
        if reg.is_us:
            bench_sym = (
                semi_sym
                if (is_semi and semi_sym in bench_pct_map)
                else (broad_sym if broad_sym in bench_pct_map else (semi_sym if semi_sym in bench_pct_map else ""))
            )
            bench_pct = bench_pct_map.get(bench_sym) if bench_sym else None
        else:
            is_mega_const = sym in _MEGA_LOCAL_INDEX_CONSTITUENTS
            reg_b = regional_bench_map.get(reg.slug)
            if is_mega_const and us_is_fresh and (semi_sym in bench_pct_map or broad_sym in bench_pct_map):
                bench_sym = semi_sym if (is_semi and semi_sym in bench_pct_map) else (
                    broad_sym if broad_sym in bench_pct_map else semi_sym
                )
                bench_pct = bench_pct_map.get(bench_sym)
            elif reg_b is not None:
                bench_sym = reg_b[0]
                bench_pct = (0.60 * reg_b[1]) if is_mega_const else reg_b[1]
            elif semi_sym in bench_pct_map or broad_sym in bench_pct_map:
                bench_sym = semi_sym if (is_semi and semi_sym in bench_pct_map) else (
                    broad_sym if broad_sym in bench_pct_map else semi_sym
                )
                bench_pct = bench_pct_map.get(bench_sym)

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

        driver_move = abs(excess_pct) if excess_pct is not None else abs_pct
        mcap_bonus = (
            min(8.0, math.log10(mcap_usd / 1e9) * 3.0)
            if (mcap_usd is not None and mcap_usd > 1e9)
            else 0.0
        )
        strength = round(
            min(
                100.0,
                18.0
                + min(36.0, driver_move * 4.0)
                + min(23.0, abs(return_z) * 7.5)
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
                "obs_dt": reg_last_dt or now_utc,
                "bar_age_h": reg_age_h,
                "company_name": company_name,
                "sector": sector,
                "industry": industry,
                "mcap": mcap_usd,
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

    deduped_candidates = _deduplicate_dual_listed_candidates(scored_candidates)
    shortlist_budget = max(int(max_items), min(len(deduped_candidates), int(max_items) + 4))
    balanced_shortlist = _select_balanced_global_candidates(deduped_candidates, max_items=shortlist_budget)

    # 5. Step 6 News Enrichment: Yahoo `/quote/{sym}/` first, with automatic Finnhub fallback
    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    enrich_limit = min(max_items, max(max_html_checks, 8))
    html_rate_limited = False
    finnhub_rate_limited = False
    finnhub_used = False

    for cand in balanced_shortlist:
        if len(catalysts) >= max_items:
            break
        sym = cand["sym"]
        company_name = cand["company_name"]
        sector = cand["sector"]
        industry = cand["industry"]
        news_titles: list[str] = []

        if not html_rate_limited and len(catalysts) < enrich_limit:
            q_meta, news_titles, s_rl = enrich_yahoo_html_fn(session, sym, now_utc)
            if s_rl:
                html_rate_limited = True
            else:
                if q_meta.get("company_name"):
                    company_name = q_meta["company_name"]
                if q_meta.get("sector"):
                    sector = q_meta["sector"]
                if q_meta.get("industry"):
                    industry = q_meta["industry"]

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
                finnhub_used = True

        if not cand["is_pinned"]:
            if not _is_tech_or_deeptech_equity(sym, company_name, sector, industry, news_titles):
                continue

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

    reg_note = f", regions={','.join(scanned_region_slugs)}" if len(scanned_region_slugs) > 1 else ""
    fb_note = ", news_fallback=finnhub" if finnhub_used else ""
    detail = f"discovered={discovered_count}, checked={checked}, shocks={len(catalysts)}, mode=tradingview{reg_note}{fb_note}"
    return signals, catalysts, CollectorStatus("market_anomaly", True, "ok", len(signals), detail)
