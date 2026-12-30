"""Phase 2 Layer L3 Global TradingView Valuation Shock & Polymarket Catalyst Engine.

Zero extra pip dependencies (pure `requests` + stdlib + `numpy`) and strictly external
(zero circular leakage from upstream bot SQLite databases):

1. Global Market-Wide Equity Valuation-Shock Detector (`collect_market_ticker_anomalies`):
   - Queries **TradingView's Public Multi-Region Equity Scanner** (`src/market_global_scanner.py`)
     directly with zero Yahoo Finance market-data/chart/screener dependency.
   - Checks trading hours first: whenever it is US trading time (+ post-close grace window),
     fetches ONLY US (`america`) market data; outside US trading hours, fetches whichever
     configured non-US markets (`taiwan`, `japan`, `korea`, `netherlands`, `germany`,
     `hongkong`, plus optional `uk`, `france`, `switzerland`) are currently open (multiple
     markets allowed), with exact USD FX normalization (`max(volume, average_volume_10d_calc)`),
     intraday RVOL (`relative_volume_intraday|5`), live-session/holiday checks, and
     session-aligned regional ETF / `SMH` / `QQQ` beta-adjusted excess returns.
   - Step 6 News Enrichment Waterfall: Yahoo `/quote/{sym}/` metadata + legacy stream, then
     the ticker's own `/quote/{sym}/news/` page ->
     **Finnhub REST API** (`/api/v1/company-news`, `FINNHUB_API_KEY` via `X-Finnhub-Token`) ->
     **Yahoo Finance RSS** (`feeds.finance.yahoo.com/rss/2.0/headline`) ->
     **Google News RSS** (`news.google.com/rss/search`), with strict `<= 72h` freshness and
     XXE guards.
2. Polymarket Tech/AI Odds-Shock Detector (`collect_polymarket_shocks` in `src/polymarket_and_catalyst.py`).
3. Entity-Catalyst Reverse Retrieval (`retrieve_catalyst_db_context` in `src/polymarket_and_catalyst.py`),
   including SQLite `StateStore` LLM rejection caching (`rej:{dedup_key}`) and fail-closed
   retry-then-Telegram-report LLM verification.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from src.market_global_scanner import (
    DEFAULT_TRADINGVIEW_REGIONS,
    _FX_PER_USD,
    _MEGA_LOCAL_INDEX_CONSTITUENTS,
    _NON_US_TO_FINNHUB_US_ADR,
    _TRADINGVIEW_AMERICA_SCAN_URL,
    _TRADINGVIEW_BASE_COLUMNS,
    _TRADINGVIEW_EXCLUDED_SECTORS,
    _TRADINGVIEW_REGION_REGISTRY,
    _TRADINGVIEW_SCAN_COLUMNS,
    _TRADINGVIEW_US_EXCHANGES,
    _build_google_news_query_and_terms,
    _collect_market_anomalies_via_tradingview as _collect_global_tv_anomalies,
    _enrich_ticker_via_finnhub_news,
    _enrich_ticker_via_google_news_rss,
    _enrich_ticker_via_yahoo_rss,
    _fetch_finnhub_last_trade_utc,
    _fx_rate_for_row,
    _is_obvious_region_weekend_stale,
    _is_region_market_open,
    _normalize_tv_symbol_to_yahoo,
    _parse_rss_headline_titles,
    _resolve_finnhub_api_key,
    _resolve_finnhub_news_symbol,
    _select_balanced_global_candidates,
    _tv_post_scan,
    resolve_tradingview_regions,
)
from src.market_taxonomy import (
    DEFAULT_MARKET_TICKERS,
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
    _is_amd_company_mention,
    _is_candidate_equity_symbol,
    _is_nvidia_rubin_mention,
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
    _verify_catalyst_context_with_status,
    collect_polymarket_shocks,
    retrieve_catalyst_db_context,
)
from src.security_utils import validate_ticker_symbol

log = logging.getLogger(__name__)

# Browser-like UA & headers for TradingView scans and Step 6 quote-page/RSS headline enrichment
YAHOO_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
YAHOO_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": YAHOO_BROWSER_USER_AGENT,
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}
_YAHOO_HTML_HEADERS: dict[str, str] = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}
_MAX_YAHOO_HTML_CHARS = 3_500_000
_MAX_HTML_HEADLINE_CHECKS = 16


# Story list on `finance.yahoo.com/quote/{sym}/news/`: headline, then "Zacks • 7d ago" (also `m`, `h` and `mo`)
_YAHOO_STORY_MARKER = 'data-testid="storyitem"'
_YAHOO_STORY_TITLE_RE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.DOTALL)
_YAHOO_STORY_BYLINE_RE = re.compile(r'class="publishing[^"]*"[^>]*>(.*?)</div>', re.DOTALL)
_YAHOO_STORY_AGE_RE = re.compile(r"\b(\d+)(m|h|d) ago\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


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
    """Fetch a `finance.yahoo.com` quote SSR page, blocking `/lookup/` and off-host consent redirects."""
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


def _parse_yahoo_news_page_titles(html_text: str) -> list[str]:
    """Return up to 4 headlines younger than 72h from a ticker's Yahoo `/news/` page, in Yahoo's order."""
    titles: list[str] = []
    for item in html_text.split(_YAHOO_STORY_MARKER)[1:]:
        head = _YAHOO_STORY_TITLE_RE.search(item)
        byline = _YAHOO_STORY_BYLINE_RE.search(item)
        age = _YAHOO_STORY_AGE_RE.search(_HTML_TAG_RE.sub(" ", byline[1])) if byline else None
        if not head or not age:
            continue
        # Yahoo rounds ages down, so "3d ago" is already past 72h
        if int(age[1]) * {"m": 1 / 60, "h": 1, "d": 24}[age[2]] >= 72:
            continue
        title = " ".join(unescape(_HTML_TAG_RE.sub(" ", head[1])).split())[:160]
        if len(title) >= 12 and title not in titles:
            titles.append(title)
        if len(titles) >= 4:
            break
    return titles


def _enrich_ticker_via_yahoo_html(
    session: requests.Session,
    sym: str,
    now_utc: datetime,
) -> tuple[dict[str, Any], list[str], bool]:
    """Scrape company metadata (`sector`, `industry`, `longName`) and live headlines from Yahoo quote HTML.

    When the quote page has no headlines, the ticker's `/news/` page is read as well. If only that page is
    refused (403/429), the metadata is still returned together with `rate_limited=True`.
    """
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

    if news_titles:
        return meta, news_titles[:4], False

    news_html, news_status = _yahoo_get_html(
        session, f"https://finance.yahoo.com/quote/{enc_sym}/news/", timeout=14
    )
    return meta, _parse_yahoo_news_page_titles(news_html), news_status in (403, 429)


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
    max_html_checks: int = _MAX_HTML_HEADLINE_CHECKS,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Delegate to the multi-region global TradingView scanner + Step 6 news waterfall."""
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
    discover_market_wide: bool | None = None,
    broad_benchmark: str | None = None,
    semi_benchmark: str | None = None,
    tradingview_regions: list[str] | tuple[str, ...] | None = None,
    finnhub_api_key: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect beta-adjusted idiosyncratic equity valuation shocks across US & global markets via TradingView (Layer L3)."""
    now = now_utc or datetime.now(timezone.utc)

    mode_env = os.getenv("MARKET_DISCOVERY_MODE", "dynamic").strip().lower()
    if discover_market_wide is None:
        use_dynamic = mode_env != "watchlist"
    else:
        use_dynamic = bool(discover_market_wide)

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
    try:
        eff_max_headline_checks = max(
            0,
            int(os.getenv("MARKET_MAX_HEADLINE_CHECKS", str(_MAX_HTML_HEADLINE_CHECKS))),
        )
    except ValueError:
        eff_max_headline_checks = _MAX_HTML_HEADLINE_CHECKS
    eff_broad_bench = validate_ticker_symbol(
        broad_benchmark if broad_benchmark is not None else os.getenv("MARKET_BENCHMARK_BROAD", "QQQ")
    )
    eff_semi_bench = validate_ticker_symbol(
        semi_benchmark if semi_benchmark is not None else os.getenv("MARKET_BENCHMARK_SEMI", "SMH")
    )

    if tickers is None:
        raw_tickers = list(DEFAULT_MARKET_TICKERS)
    else:
        raw_tickers = list(tickers)

    pinned_tickers: list[str] = []
    seen_pinned: set[str] = set()
    for raw_t in raw_tickers:
        sym = validate_ticker_symbol(raw_t)
        if sym and sym not in seen_pinned:
            seen_pinned.add(sym)
            pinned_tickers.append(sym)

    if not use_dynamic and not pinned_tickers:
        return [], [], CollectorStatus("market_anomaly", False, "disabled", 0, "No valid tickers configured")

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
        max_html_checks=eff_max_headline_checks,
    )
