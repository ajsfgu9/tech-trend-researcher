"""Phase 2 Layer L3 Global Market-Wide Valuation Shock & Polymarket Catalyst Engine.

Zero extra pip dependencies (pure `requests` + stdlib + `numpy` — safe for 1 vCPU / 1 GB VPS)
and strictly external (zero circular leakage from upstream bot SQLite databases):

1. Global Market-Wide Equity Valuation-Shock Detector (`collect_market_ticker_anomalies`):
   - Controlled via `MARKET_DATA_PROVIDER=tradingview|auto|yahoo`:
     * Default (`tradingview` when the session supports POST): queries **Global Multi-Region
       TradingView Public Scanner** (`src/market_global_scanner.py`) directly — skipping
       Yahoo `query1`/`query2` and `/quote/QQQ/history/` probes that return HTTP 429 / empty
       tables on cloud VPS IPs.
     * `auto`: tries Yahoo Finance JSON API (`query1` -> `query2`) -> Yahoo SSR HTML ->
       TradingView failover.
     * `yahoo`: Yahoo Finance only.
   - Global multi-region coverage (`america`, `taiwan`, `japan`, `korea`, `netherlands`,
     `germany`, `hongkong` via `MARKET_TRADINGVIEW_REGIONS`) with exact USD FX normalization,
     independent per-region freshness & holiday guards, regional ETF / `SMH` / `QQQ`
     beta-adjusted excess returns, dual-listing ADR & dual-class US dedup, and balanced
     US + International slot & headline-budget allocation.
   - Step 6 News Enrichment: Yahoo `/quote/{sym}/` (or `/v1/finance/search`) with automatic
     **Finnhub REST API fallback** (`/api/v1/company-news`, `FINNHUB_API_KEY` via
     `X-Finnhub-Token` header) whenever Yahoo returns 0 fresh headlines or rate-limits (`403`/`429`).
2. Polymarket Tech/AI Odds-Shock Detector (`collect_polymarket_shocks` in `src/polymarket_and_catalyst.py`).
3. Entity-Catalyst Reverse Retrieval (`retrieve_catalyst_db_context` in `src/polymarket_and_catalyst.py`),
   including SQLite `StateStore` LLM rejection caching (`rej:{dedup_key}`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import requests

from src.market_global_scanner import (
    DEFAULT_TRADINGVIEW_REGIONS,
    _DUAL_CLASS_US_CANONICAL,
    _FX_PER_USD,
    _MEGA_LOCAL_INDEX_CONSTITUENTS,
    _NON_US_TO_FINNHUB_US_ADR,
    _TRADINGVIEW_AMERICA_SCAN_URL,
    _TRADINGVIEW_BASE_COLUMNS,
    _TRADINGVIEW_REGION_REGISTRY,
    _TRADINGVIEW_SCAN_COLUMNS,
    _TRADINGVIEW_US_EXCHANGES,
    _collect_market_anomalies_via_tradingview as _collect_global_tv_anomalies,
    _company_key,
    _deduplicate_dual_listed_candidates,
    _enrich_ticker_via_finnhub_news,
    _fetch_finnhub_last_trade_utc,
    _fx_rate_for_row,
    _is_obvious_region_weekend_stale,
    _normalize_tv_symbol_to_yahoo,
    _resolve_finnhub_api_key,
    _resolve_finnhub_news_symbol,
    _select_balanced_global_candidates,
    _tv_post_scan,
    resolve_tradingview_regions,
)
from src.market_taxonomy import (
    DEFAULT_MARKET_TICKERS,
    DEFAULT_YAHOO_SCREENERS,
    FALLBACK_BELLWETHER_TICKERS,
    TICKER_ENTITY_PROFILES,
    _AMBIGUOUS_SINGLE_WORD_ALIASES,
    _ARM_SILICON_CTX_RE,
    _CONDITIONAL_TECH_INDUSTRIES,
    _CORP_SUFFIX_RE,
    _DIRECT_TECH_INDUSTRIES,
    _DIRECT_TECH_SECTORS,
    _EXCLUDED_NON_TECH_SECTORS,
    _META_COMPANY_CTX_RE,
    _NON_EQUITY_SYMBOL_RE,
    _POLY_STOPWORDS,
    _SAFE_SHORT_TECH_ALIASES,
    _SEMI_BENCHMARK_KNOWN_TICKERS,
    _SEMI_HARDWARE_INDUSTRIES,
    _TECH_DEEPTECH_TEXT_RE,
    _derive_dynamic_company_aliases,
    _format_market_cap,
    _is_candidate_equity_symbol,
    _is_tech_or_deeptech_equity,
    _make_catalyst_id,
    _median,
    _screener_tech_tier,
)
from src.models import CollectorStatus, ExternalSignal, MarketCatalyst
from src.polymarket_and_catalyst import (
    DEFAULT_POLYMARKET_TAG_SLUGS,
    _EXCESS_METRIC_RE,
    _POLY_OUTCOME_PREFIX_RE,
    _POLY_QUESTION_AFTER_PREFIX_RE,
    _POLYMARKET_EXCLUDE_RE,
    _POLYMARKET_SPORTS_TAG_SLUGS,
    _POLYMARKET_TAG_SLUG_RE,
    _POLYMARKET_TECH_RE,
    _VOLATILE_LABEL_PREFIX_RE,
    _catalyst_embedding_text,
    _extract_polymarket_entities,
    _format_catalyst_metric,
    _is_automated_ci_release_url,
    _is_excluded_polymarket_event_tags,
    _is_near_settled_theta_decay,
    _is_truthy_flag,
    _match_catalyst_entities_in_item,
    _parse_primary_outcome_label,
    _parse_yes_probability,
    _unpack_gamma_event_markets,
    _verify_catalyst_context_with_llm,
    collect_polymarket_shocks,
    retrieve_catalyst_db_context,
)
from src.security_utils import redact_secrets, validate_ticker_symbol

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


def _fetch_yahoo_last_trade_utc_with_status(
    session: requests.Session,
    bench_sym: str,
) -> tuple[datetime | None, int | None]:
    """Probe `finance.yahoo.com/quote/{bench_sym}/` and return `(last_trade_utc, http_status)`."""
    enc = quote(bench_sym or "QQQ", safe="")
    html_text, status = _yahoo_get_html(session, f"https://finance.yahoo.com/quote/{enc}/", timeout=12)
    if status != 200 or not html_text:
        return None, status
    return _extract_yahoo_last_trade_utc(_extract_sveltekit_fetched_json(html_text)), 200


def _fetch_us_market_last_trade_utc(
    session: requests.Session,
    bench_sym: str,
) -> datetime | None:
    """Probe `finance.yahoo.com/quote/{bench_sym}/` for last US regular-session close timestamp."""
    dt, _status = _fetch_yahoo_last_trade_utc_with_status(session, bench_sym)
    return dt


def _is_obvious_us_weekend_stale(now_utc: datetime) -> bool:
    """Fallback guard when Yahoo quote HTML is unavailable: Sunday >= 09:00 UTC through
    Monday < 14:00 UTC is guaranteed >= 36h past Friday's 21:00 UTC US equity close."""
    wd = now_utc.weekday()
    if wd == 6 and now_utc.hour >= 9:
        return True
    if wd == 0 and now_utc.hour < 14:
        return True
    return False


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
    """Fetch 1-month daily OHLCV bars from Yahoo Finance JSON API with automatic SSR HTML fallback."""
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
    regions: list[str] | tuple[str, ...] | None = None,
    finnhub_api_key: str | None = None,
    max_html_checks: int = _MAX_HTML_CHART_CHECKS,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Delegate to the multi-region global TradingView scanner + Finnhub Step 6 fallback."""
    return _collect_global_tv_anomalies(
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
        now_utc=now_utc,
        fetch_yahoo_last_trade_fn=_fetch_yahoo_last_trade_utc_with_status,
        enrich_yahoo_html_fn=_enrich_ticker_via_yahoo_html,
        max_html_checks=max_html_checks,
        regions=regions,
        finnhub_api_key=finnhub_api_key,
    )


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
    tradingview_regions: list[str] | tuple[str, ...] | None = None,
    finnhub_api_key: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect beta-adjusted idiosyncratic equity valuation shocks across US & global markets (Layer L3)."""
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    mode_env = os.getenv("MARKET_DISCOVERY_MODE", "dynamic").strip().lower()
    if discover_market_wide is None:
        use_dynamic = mode_env != "watchlist"
    else:
        use_dynamic = bool(discover_market_wide)

    # Default directly to TradingView when the session supports POST (skips Yahoo Step 1/2
    # query1/query2/history 429 probes on cloud VPS IPs), while preserving Yahoo-only `get`-only
    # stubs and explicit `MARKET_DATA_PROVIDER=auto|yahoo`.
    raw_provider = os.getenv("MARKET_DATA_PROVIDER")
    if raw_provider is not None and raw_provider.strip():
        provider_pref = raw_provider.strip().lower()
    else:
        provider_pref = "tradingview" if callable(getattr(session, "post", None)) else "yahoo"

    fh_key = _resolve_finnhub_api_key(finnhub_api_key)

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

    # Direct TradingView path (default when session supports POST, or MARKET_DATA_PROVIDER=tradingview)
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
            regions=tradingview_regions,
            finnhub_api_key=fh_key,
        )

    errors: list[str] = []
    rate_limited = False
    use_html_mode = False

    # Stage 1: Fetch sector benchmarks (`QQQ` first, then `SMH`) BEFORE running US screeners.
    # Only entered when `MARKET_DATA_PROVIDER=auto|yahoo` (or `get`-only sessions).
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
            "Yahoo Finance benchmark blocked (%s); failing over to TradingView global equity scanner.",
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
            regions=tradingview_regions,
            finnhub_api_key=fh_key,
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
    finnhub_rate_limited = False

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

        # Step 6 Finnhub news fallback when Yahoo search/HTML returns 0 headlines or rate-limits
        if not news_titles and fh_key and not finnhub_rate_limited:
            fh_titles, fh_rl = _enrich_ticker_via_finnhub_news(
                session=session,
                sym=sym,
                now_utc=now,
                api_key=fh_key,
            )
            if fh_rl:
                finnhub_rate_limited = True
            elif fh_titles:
                news_titles = fh_titles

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

        cat_id = _make_catalyst_id("market_anomaly", f"{_company_key(sym)}:{day_tag}")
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
