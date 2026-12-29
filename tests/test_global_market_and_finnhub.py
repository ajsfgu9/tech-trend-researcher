"""Regression tests for global multi-region TradingView equity scanning and Step 6 news waterfall."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import pytest

from src.market_catalysts import (
    _NON_US_TO_FINNHUB_US_ADR,
    _TRADINGVIEW_REGION_REGISTRY,
    _build_google_news_query_and_terms,
    _derive_dynamic_company_aliases,
    _enrich_ticker_via_finnhub_news,
    _enrich_ticker_via_google_news_rss,
    _enrich_ticker_via_yahoo_html,
    _enrich_ticker_via_yahoo_rss,
    _is_region_market_open,
    _normalize_tv_symbol_to_yahoo,
    _parse_rss_headline_titles,
    _resolve_finnhub_news_symbol,
    _select_balanced_global_candidates,
    collect_market_ticker_anomalies,
)
from src.security_utils import redact_secrets


class _DummyResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        text: str = "",
        url: str = "",
    ) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.url = url

    def json(self) -> Any:
        return self._payload


def _sveltekit_html(scripts: list[tuple[str, dict[str, Any]]]) -> str:
    tags = [
        f'<script type="application/json" data-sveltekit-fetched data-url="{url}">'
        + json.dumps({"status": 200, "body": json.dumps(body)})
        + "</script>"
        for url, body in scripts
    ]
    return f"<html><body>{''.join(tags)}</body></html>"


def _quote_time_html(sym: str, ts_epoch: int) -> str:
    return _sveltekit_html(
        [
            (
                f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{sym}",
                {"quoteSummary": {"result": [{"price": {"regularMarketTime": {"raw": ts_epoch}}}]}},
            )
        ]
    )


def _metadata_only_html(sym: str, long_name: str, sector: str, industry: str) -> str:
    """Reproduces live late-2026 Yahoo `/quote/{sym}/` SSR HTML: metadata present, zero `tickerStream`."""
    return _sveltekit_html(
        [
            (
                f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{sym}",
                {
                    "quoteSummary": {
                        "result": [
                            {
                                "assetProfile": {"sectorDisp": sector, "industryDisp": industry},
                                "price": {"longName": long_name, "quoteType": "EQUITY"},
                            }
                        ]
                    }
                },
            )
        ]
    )


def _headline_html(title: str, pub_iso: str) -> str:
    return _sveltekit_html(
        [
            (
                "https://finance.yahoo.com/xhr/ncp?queryRef=tickerStream",
                {"data": {"tickerStream": {"stream": [{"content": {"title": title, "pubDate": pub_iso}}]}}},
            )
        ]
    )


def _rss_xml(items: list[tuple[str, datetime]]) -> str:
    body = "".join(
        f"<item><title>{title}</title><pubDate>{format_datetime(dt)}</pubDate></item>"
        for title, dt in items
    )
    return f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>{body}</channel></rss>'


def test_always_starts_from_tradingview_with_zero_yahoo_market_data_calls(monkeypatch) -> None:
    """collect_market_ticker_anomalies unconditionally starts from TradingView (even if a legacy
    MARKET_DATA_PROVIDER=yahoo env var is present) and never queries query1/query2 or /history/."""
    monkeypatch.setenv("MARKET_DATA_PROVIDER", "yahoo")
    now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)
    fresh_ts = int((now - timedelta(minutes=5)).timestamp())
    seen_gets: list[str] = []

    class DirectTVSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            seen_gets.append(url)
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url or "/history/" in url:
                raise AssertionError(f"Must never call Yahoo market data URL {url}!")
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "/quote/PHOTX/" in url:
                return _DummyResponse(
                    200,
                    text=_headline_html("Photonix ships 200G EML lasers for 1.6T clusters", (now - timedelta(hours=1)).isoformat()),
                    url=url,
                )
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.3, 18_000_000, 1.0, 1.0, 2.0, 1.2, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                    {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi ETF", "NASDAQ", "fund", 450.0, -0.5, 5_000_000, 1.0, 1.8, 3.2, 1.9, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                ]})
            is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
            if is_gainers:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:PHOTX", "d": ["PHOTX", "Photonix Optical Systems Inc.", "NASDAQ", "stock", 84.5, 9.2, 3_500_000, 3.1, 8.9, 3.5, 1.6, 7_200_000_000, "Electronic Technology", "Semiconductors", "delayed", "USD"]},
                ]})
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        DirectTVSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        now_utc=now,
    )
    assert st.status == "ok" and "mode=tradingview" in st.detail
    assert len(cats) == 1 and cats[0].ticker == "PHOTX"
    assert not any("query1" in u or "query2" in u or "/history/" in u for u in seen_gets)


def test_step6_rss_and_google_news_waterfall_recovers_headlines_when_yahoo_html_has_no_stream() -> None:
    """Reproduces the live IONQ/HLIT VPS run: Yahoo `/quote/{sym}/` returns HTTP 200 metadata with
    zero `tickerStream` headlines and no Finnhub key is set.
    1) IONQ recovers fresh (<72h) headlines via Yahoo Finance RSS while skipping >72h stale items.
    2) HLIT recovers fresh (<72h) headlines via Google News RSS when Yahoo RSS returns empty,
       filtering out unrelated articles that do not mention Harmonic/HLIT.
    3) XXE payloads (`<!DOCTYPE`/`<!ENTITY`) are rejected cleanly."""
    now = datetime(2026, 12, 29, 15, 50, 0, tzinfo=timezone.utc)
    fresh_dt = now - timedelta(hours=2)
    stale_dt = now - timedelta(hours=96)
    fresh_ts = int((now - timedelta(minutes=5)).timestamp())

    xxe = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss><channel><item><title>&xxe; IonQ surges 15% today</title></item></channel></rss>'
    assert _parse_rss_headline_titles(xxe, now_utc=now) == []

    class LiveYahooNoStreamSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            params = params or {}
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "/quote/IONQ/" in url:
                return _DummyResponse(200, text=_metadata_only_html("IONQ", "IonQ, Inc.", "Technology", "Computer Hardware"), url=url)
            if "/quote/HLIT/" in url:
                return _DummyResponse(200, text=_metadata_only_html("HLIT", "Harmonic Inc.", "Technology", "Communication Equipment"), url=url)
            if "feeds.finance.yahoo.com/rss/2.0/headline" in url:
                if params.get("s") == "IONQ":
                    return _DummyResponse(
                        200,
                        text=_rss_xml([
                            ("IonQ Old Recap From Last Week", stale_dt),
                            ("IonQ Surges 14% After Next-Gen Trapped-Ion Quantum Networking Deal", fresh_dt),
                        ]),
                    )
                return _DummyResponse(200, text=_rss_xml([]))
            if "news.google.com/rss/search" in url:
                q = str(params.get("q") or "")
                if "Harmonic" in q:
                    return _DummyResponse(
                        200,
                        text=_rss_xml([
                            ("Symphony Orchestra Plays Classical Music - Arts Daily", fresh_dt),
                            ("Harmonic (HLIT) Shares Climb on DOCSIS 4.0 Cable Deployment Win - Reuters", fresh_dt),
                        ]),
                    )
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.0, 18e6, 1.0, 1.0, 2.0, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                    {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi", "NASDAQ", "fund", 450.0, -0.8, 5e6, 1.0, 1.5, 2.5, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                ]})
            if any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or []):
                return _DummyResponse(200, {"data": [
                    {"s": "NYSE:IONQ", "d": ["IONQ", "IonQ, Inc.", "NYSE", "stock", 42.0, 13.6, 15e6, 1.3, 8.0, 7.5, 2.5, 13.7e9, "Electronic Technology", "Computer Processing Hardware", "delayed", "USD", fresh_ts, 12e6, 3.4]},
                    {"s": "NASDAQ:HLIT", "d": ["HLIT", "Harmonic Inc.", "NASDAQ", "stock", 11.0, 4.3, 900_000, 1.5, 3.0, 3.2, 1.5, 1.2e9, "Electronic Technology", "Telecommunications Equipment", "delayed", "USD", fresh_ts, 1.2e6, 2.6]},
                ]})
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        LiveYahooNoStreamSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        finnhub_api_key="",
        now_utc=now,
    )
    assert st.status == "ok"
    assert "news_fallback=yahoo_rss,google_news" in st.detail
    by_sym = {c.ticker: c for c in cats}
    assert set(by_sym) == {"IONQ", "HLIT"}
    assert "IonQ Surges 14% After Next-Gen Trapped-Ion Quantum Networking Deal" in by_sym["IONQ"].summary[:160]
    assert "Old Recap" not in by_sym["IONQ"].summary
    assert "Harmonic (HLIT) Shares Climb on DOCSIS 4.0 Cable Deployment Win" in by_sym["HLIT"].summary[:160]
    assert "Symphony Orchestra" not in by_sym["HLIT"].summary
    # Intraday RVOL (`relative_volume_intraday|5`) uplifted partial-day RVOL during open hours
    assert by_sym["IONQ"].rel_volume == 3.4
    assert by_sym["HLIT"].rel_volume == 2.6

    # Direct helper rate-limit circuit breakers
    class RateLimitedRssStub:
        def get(self, url, params=None, headers=None, timeout=10) -> _DummyResponse:
            return _DummyResponse(429, text="Too Many Requests")

    assert _enrich_ticker_via_yahoo_rss(RateLimitedRssStub(), "IONQ", now) == ([], True)  # type: ignore[arg-type]
    assert _enrich_ticker_via_google_news_rss(RateLimitedRssStub(), "6857.T", "Advantest Corporation", now) == ([], True)  # type: ignore[arg-type]


def _yahoo_news_page(stories: list[tuple[str, str]]) -> str:
    """Same markup as live `/quote/{sym}/news/` pages: headline, then publisher and rounded-down age."""
    return "<html><body><h3>U.S. markets close in 5h</h3>" + "".join(
        f'<section class="container yf-28d2hc" data-testid="storyitem" role="article"><a href="https://example.com/">'
        f'<h3 class="clamp yf-28d2hc">{title}</h3> </a> <div class="footer yf-28d2hc"> <div class="publishing yf-bmkwve">'
        f'Zacks <i aria-hidden="true">•</i> {age} ago</div> <div class="taxonomy-links"></div></div></section>'
        for title, age in stories
    ) + "</body></html>"


def _us_mover_rows(fresh_ts: int, movers: list[list[Any]]) -> Any:
    """TradingView stub: QQQ/SMH flat, plus the given US movers."""

    def post(url: str, json=None, timeout=12) -> _DummyResponse:
        body = json or {}
        if "symbols" in body:
            return _DummyResponse(200, {"data": [
                {"s": f"NASDAQ:{s}", "d": [s, s, "NASDAQ", "fund", 500.0, 0.0, 18e6, 1.0, 1.0, 2.0, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]}
                for s in ("QQQ", "SMH")
            ]})
        if any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or []):
            return _DummyResponse(200, {"data": [{"s": f"NYSE:{m[0]}", "d": m} for m in movers]})
        return _DummyResponse(200, {"data": []})

    return post


def test_yahoo_news_page_fills_headlines_missing_from_the_quote_page() -> None:
    """Live 2026-12-29 case: XPeng's quote page has no headlines, so a carmaker cannot count as tech. Its news page
    does list the AI chip deal. Only stories younger than 72h count, and no RSS or Google request is needed."""
    now = datetime(2026, 12, 29, 16, 0, 0, tzinfo=timezone.utc)
    fresh_ts = int((now - timedelta(minutes=5)).timestamp())
    gets: list[str] = []
    news_page = _yahoo_news_page([
        ("XPeng Rises 5% on Turing AI Chip Pact That Pushes “Beyond Passenger Vehicles”", "51m"),
        ("XPeng &amp; Senior Auto <b>Widen</b> Robotaxi Tie-Up", "2d"),
        ("XPeng Recall Story Already Older Than Three Days", "3d"),
        ("XPeng Story From Last Month", "1mo"),
    ])

    class XPengSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            gets.append(url)
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if url.endswith("/quote/XPEV/news/"):
                return _DummyResponse(200, text=news_page, url=url)
            if url.endswith("/quote/XPEV/"):
                return _DummyResponse(200, text=_metadata_only_html("XPEV", "XPeng Inc.", "Consumer Cyclical", "Auto Manufacturers"), url=url)
            return _DummyResponse(404)

        post = staticmethod(_us_mover_rows(fresh_ts, [
            ["XPEV", "XPeng, Inc. ADR Sponsored Class A", "NYSE", "dr", 20.0, 5.0, 9e6, 1.9, 2.4, 2.6, 1.0, 19e9, "Consumer Durables", "Motor Vehicles", "delayed", "USD", fresh_ts, 8e6, 2.0],
        ]))

    _sigs, cats, st = collect_market_ticker_anomalies(
        XPengSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        finnhub_api_key="",
        now_utc=now,
    )
    assert st.status == "ok"
    assert [c.ticker for c in cats] == ["XPEV"]
    assert cats[0].summary.startswith(
        "XPeng Rises 5% on Turing AI Chip Pact That Pushes “Beyond Passenger Vehicles” | XPeng & Senior Auto Widen Robotaxi Tie-Up — "
    )
    assert "Three Days" not in cats[0].summary and "Last Month" not in cats[0].summary
    assert not [u for u in gets if "feeds.finance.yahoo.com" in u or "news.google.com" in u]


def test_refused_yahoo_news_page_keeps_company_details_and_stops_yahoo_pages() -> None:
    """A 429 on the news page must not throw away the quote page's industry, and must end Yahoo page requests."""
    now = datetime(2026, 12, 29, 16, 0, 0, tzinfo=timezone.utc)
    fresh_ts = int((now - timedelta(minutes=5)).timestamp())
    stock_pages: list[str] = []

    class RefusedNewsPageSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "finance.yahoo.com/quote/" in url:
                stock_pages.append(url.split("/quote/")[1])
                if url.endswith("/news/"):
                    return _DummyResponse(429, text="Too Many Requests")
                return _DummyResponse(200, text=_metadata_only_html("HLIT", "Harmonic Inc.", "Technology", "Communication Equipment"), url=url)
            return _DummyResponse(404)

        post = staticmethod(_us_mover_rows(fresh_ts, [
            ["HLIT", "Harmonic Inc.", "NASDAQ", "stock", 11.0, 9.3, 9e6, 3.5, 3.0, 3.2, 1.5, 1.2e9, "Electronic Technology", "Telecommunications Equipment", "delayed", "USD", fresh_ts, 1.2e6, 3.6],
            ["NLST", "Netlist, Inc.", "NASDAQ", "stock", 6.0, 6.3, 9e6, 2.5, 3.0, 3.2, 1.5, 2.4e9, "Electronic Technology", "Semiconductors", "delayed", "USD", fresh_ts, 1.2e6, 2.6],
        ]))

    assert _enrich_ticker_via_yahoo_html(RefusedNewsPageSession(), "HLIT", now) == (  # type: ignore[arg-type]
        {"company_name": "Harmonic Inc.", "sector": "Technology", "industry": "Communication Equipment", "quote_type": "EQUITY"}, [], True,
    )
    stock_pages.clear()
    _sigs, cats, _st = collect_market_ticker_anomalies(
        RefusedNewsPageSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        finnhub_api_key="",
        now_utc=now,
    )
    assert stock_pages == ["HLIT/", "HLIT/news/"]
    assert {c.ticker for c in cats} == {"HLIT", "NLST"}
    assert "Communication Equipment" in next(c.summary for c in cats if c.ticker == "HLIT")


@pytest.mark.parametrize(
    ("sym", "tradingview_name", "right", "wrong"),
    [
        ("POWL", "Powell Industries, Inc.", "Powell Industries posts record $934 million in new orders for Q3FY26 - scanx.trade",
         "Powell River Chamber of Commerce president reflects on 2026 - Powell River Peak"),
        ("VERX", "Vertex, Inc. Class A", "Vertex (NASDAQ:VERX) Shares Gap Up - Should You Buy? - MarketBeat",
         "Vertex Pharmaceuticals: Alyftrek Growth Strengthens The Bull Case (NASDAQ:VRTX) - Seeking Alpha"),
        ("SNAP", "Snap, Inc. Class A", "Snap (SNAP) Bought Back 99M Shares and Gave Staff 104M - FourWeekMBA",
         "More Minnesotans lost food aid (SNAP) benefits in 2026, straining food shelves - MPR News"),
        ("BOX", "Box, Inc. Class A", "Form 4 Box Inc: Olivia Nottebohm (COO) For: 24 December - Investing.com",
         "Disney Stock Slips 0.71% as Doomsday Lifts Studio Box Office Past $6B - EBC Financial Group"),
        ("DOW", "Dow, Inc.", "Dow Inc. stock outperforms competitors on strong trading day - MarketWatch",
         "US Stock Market Today: Dow Jones, S&amp;P 500, Nasdaq trade flat - CNBC TV18"),
        ("RACE", "Ferrari N.V.", "Ferrari NV Sets Out Buyback Programme for 2027 - GlobeNewswire",
         "Ferrari driver shares podium with team mate in Abu Dhabi - BBC Sport"),
        ("XPEV", "XPeng, Inc. ADR Sponsored Class A", "XPENG (NYSE:XPEV) Shares Gap Up - Time to Buy? - MarketBeat",
         "Tesla and BYD shares slide as EV demand cools - Reuters"),
        ("7735.T", "SCREEN HOLDINGS CO LTD", "SCREEN Holdings lifts outlook on chip tool demand - Nikkei Asia",
         "iPhone Home Screen Editing Revamp Reported in iOS 27 - remio"),
        ("6146.T", "DISCO CORP", "Disco Corp. shares climb on HBM grinder orders - Reuters",
         "Vinyl stock sells out as disco makes a comeback - The Guardian"),
        ("6857.T", "ADVANTEST CORP", "Advantest raises outlook as AI chip testing booms - Nikkei Asia",
         "Tokyo stocks close lower as chip shares fall - Kyodo News"),
    ],
)
def test_google_headline_must_name_the_company_or_its_ticker(sym: str, tradingview_name: str, right: str, wrong: str) -> None:
    """Wrong headlines here are ones Google really returned on 2026-12-29 for the shortened name, or of that kind."""
    now = datetime(2026, 12, 29, 16, 0, 0, tzinfo=timezone.utc)

    class GoogleStub:
        def get(self, url, params=None, headers=None, timeout=10) -> _DummyResponse:
            return _DummyResponse(200, text=_rss_xml([(wrong, now - timedelta(hours=1)), (right, now - timedelta(hours=2))]))

    assert _enrich_ticker_via_google_news_rss(GoogleStub(), sym, tradingview_name, now) == ([right], False)  # type: ignore[arg-type]
    query, _terms = _build_google_news_query_and_terms(sym, tradingview_name)
    assert not {"sponsored", "adr", "class"} & set(query.lower().replace('"', " ").split())


def test_global_tradingview_scans_asia_and_europe_when_us_is_closed_and_normalizes_fx() -> None:
    """During Asia open hours (Mon 05:00 UTC) when US markets are closed by market-hour schedule:
    1) US receives ZERO Yahoo probes and ZERO TradingView scans.
    2) Multiple open Asian markets — Taiwan (`2330.TW` TSMC) & Japan (`6857.T` Advantest) — fire
       together with exact USD market-cap conversion (`$850B`, `$58B`), local penny-stock floors,
       and microcap rejection (`<$1B USD`).
    3) HKEX numeric tickers zero-pad cleanly (`981` -> `0981.HK`)."""
    now = datetime(2026, 12, 28, 5, 0, 0, tzinfo=timezone.utc)
    fresh_asia_trade = int((now - timedelta(minutes=15)).timestamp())

    assert _is_region_market_open(_TRADINGVIEW_REGION_REGISTRY["taiwan"], now) is True
    assert _is_region_market_open(_TRADINGVIEW_REGION_REGISTRY["japan"], now) is True
    assert _is_region_market_open(_TRADINGVIEW_REGION_REGISTRY["america"], now) is False

    assert _normalize_tv_symbol_to_yahoo("981", "HKEX", _TRADINGVIEW_REGION_REGISTRY["hongkong"]) == "0981.HK"
    assert _normalize_tv_symbol_to_yahoo("2330", "TWSE", _TRADINGVIEW_REGION_REGISTRY["taiwan"]) == "2330.TW"
    assert _normalize_tv_symbol_to_yahoo("6857", "TSE", _TRADINGVIEW_REGION_REGISTRY["japan"]) == "6857.T"

    tv_urls_called: list[str] = []

    class AsiaOpenUSClosedSession:
        def get(
            self,
            url: str,
            params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout: int = 12,
            allow_redirects: bool = True,
        ) -> _DummyResponse:
            if "/quote/QQQ/" in url:
                raise AssertionError("Must NOT probe QQQ when US market is closed!")
            if "/quote/2330.TW/" in url:
                return _DummyResponse(200, text=_quote_time_html("2330.TW", fresh_asia_trade), url=url)
            if "/quote/8035.T/" in url:
                return _DummyResponse(200, text=_quote_time_html("8035.T", fresh_asia_trade), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            tv_urls_called.append(url)
            body = json or {}
            if "america/scan" in url:
                raise AssertionError("Must NOT scan US TradingView when US market is closed!")

            if "taiwan/scan" in url:
                if "symbols" in body:
                    return _DummyResponse(
                        200,
                        {"data": [{"s": "TWSE:0050", "d": ["0050", "Yuanta Taiwan Top 50", "TWSE", "fund", 195.0, 2.2, 12_000_000, 1.2, 1.5, 1.8, 1.0, None, "Miscellaneous", "ETF", "delayed", "TWD"]}]},
                    )
                is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
                if is_gainers:
                    return _DummyResponse(
                        200,
                        {
                            "data": [
                                {"s": "TWSE:2330", "d": ["2330", "Taiwan Semiconductor Manufacturing", "TWSE", "stock", 1060.0, 6.4, 48_000_000, 2.5, 4.1, 2.8, 1.1, 27_625_000_000_000.0, "Electronic Technology", "Semiconductors", "delayed", "TWD"]},
                                {"s": "TWSE:9999", "d": ["9999", "Tiny Taipei Micro Semi", "TWSE", "stock", 50.0, 9.8, 5_000_000, 3.0, 8.0, 3.0, 1.0, 20_000_000_000.0, "Electronic Technology", "Semiconductors", "delayed", "TWD"]},
                            ]
                        },
                    )
                return _DummyResponse(200, {"data": []})

            if "japan/scan" in url:
                if "symbols" in body:
                    return _DummyResponse(
                        200,
                        {"data": [{"s": "TSE:1321", "d": ["1321", "Nikkei 225 ETF", "TSE", "fund", 41000.0, 0.4, 500_000, 1.0, 1.2, 1.9, 1.0, None, "Miscellaneous", "ETF", "delayed", "JPY"]}]},
                    )
                is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
                if is_gainers:
                    return _DummyResponse(
                        200,
                        {
                            "data": [
                                {"s": "TSE:6857", "d": ["6857", "Advantest Corporation", "TSE", "stock", 9200.0, 8.5, 11_000_000, 2.8, 7.2, 3.4, 1.4, 9_000_000_000_000.0, "Electronic Technology", "Electronic Production Equipment", "delayed", "JPY"]},
                            ]
                        },
                    )
                return _DummyResponse(200, {"data": []})

            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        AsiaOpenUSClosedSession(),  # type: ignore[arg-type]
        tradingview_regions=["america", "taiwan", "japan"],
        now_utc=now,
    )
    assert st.status == "ok"
    assert "mode=tradingview" in st.detail
    assert "regions=taiwan,japan" in st.detail
    assert not any("america/scan" in u for u in tv_urls_called)
    tickers = {c.ticker for c in cats}
    assert tickers == {"2330.TW", "6857.T"}
    assert "9999.TW" not in tickers

    tsmc_cat = next(c for c in cats if c.ticker == "2330.TW")
    assert "$850.0B" in tsmc_cat.summary
    assert "vs TW50" in tsmc_cat.label
    assert "cowos" in tsmc_cat.entity_aliases

    adv_cat = next(c for c in cats if c.ticker == "6857.T")
    assert "$58.1B" in adv_cat.summary
    assert "vs N225" in adv_cat.label


def test_adr_aliases_finnhub_lookup_table_and_balanced_selector() -> None:
    """1) Curated ADR aliases (`SKHY`, `BABA`) stay intact.
    2) Full 37-company Finnhub ADR lookup table resolves Taiwan/Japan/Korea/HK/Europe symbols
       while excluding OTC-only `0700.HK` (`TCEHY`).
    3) `_select_balanced_global_candidates` reserves ~67% US and ~33% international when given a mixed pool."""
    _, skhy_aliases, _ = _derive_dynamic_company_aliases("SKHY", "SK Hynix Inc.", "Semiconductors")
    _, baba_aliases, _ = _derive_dynamic_company_aliases("BABA", "Alibaba Group Holding", "Internet Software/Services")
    assert "hbm4" in skhy_aliases and "sk hynix" in skhy_aliases
    assert "qwen" in baba_aliases and "alicloud" in baba_aliases

    assert len(_NON_US_TO_FINNHUB_US_ADR) == 37
    assert _resolve_finnhub_news_symbol("2330.TW") == "TSM"
    assert _resolve_finnhub_news_symbol("000660.KS") == "SKHY"
    assert _resolve_finnhub_news_symbol("SAP.DE") == "SAP"
    assert _resolve_finnhub_news_symbol("9866.HK") == "NIO"
    assert _resolve_finnhub_news_symbol("9999.HK") == "NTES"
    assert _resolve_finnhub_news_symbol("LOGN.SW") == "LOGI"
    assert _resolve_finnhub_news_symbol("7203.T") == "TM"
    assert _resolve_finnhub_news_symbol("0700.HK") is None  # OTC TCEHY excluded from Finnhub

    mixed_pool = [
        {"sym": f"US{i}", "is_us": True, "region": "america", "tier": 2, "strength": 95.0 - i, "driver_move": 10.0 - 0.5 * i}
        for i in range(8)
    ] + [
        {"sym": "ASML.AS", "is_us": False, "region": "netherlands", "tier": 2, "strength": 82.0, "driver_move": 7.0},
        {"sym": "ASM.AS", "is_us": False, "region": "netherlands", "tier": 2, "strength": 81.0, "driver_move": 6.8},
        {"sym": "BESI.AS", "is_us": False, "region": "netherlands", "tier": 2, "strength": 80.5, "driver_move": 6.6},
        {"sym": "IFX.DE", "is_us": False, "region": "germany", "tier": 2, "strength": 80.0, "driver_move": 6.5},
        {"sym": "ENR.DE", "is_us": False, "region": "germany", "tier": 2, "strength": 79.0, "driver_move": 6.2},
    ]
    chosen = _select_balanced_global_candidates(mixed_pool, max_items=6)
    assert len(chosen) == 6
    us_chosen = [c for c in chosen if c["is_us"]]
    intl_chosen = [c for c in chosen if not c["is_us"]]
    assert len(us_chosen) == 4 and len(intl_chosen) == 2
    assert {c["sym"] for c in us_chosen} == {"US0", "US1", "US2", "US3"}


def test_us_hours_fetch_only_us_full_enrichment_budget_and_step1_429_stops_amplification() -> None:
    """1) During US trading hours (15:30 UTC), even with `netherlands` and `germany` configured,
       ONLY `america` is fetched (zero European probes or scans), and the upgraded 16-check budget
       enriches all 12 shocks without starving slots #9-#12.
    2) When Yahoo Step 1 returns 429 on QQQ, Step 5 routes directly to Finnhub with zero redundant
       Yahoo calls."""
    now = datetime(2026, 12, 22, 15, 30, 0, tzinfo=timezone.utc)  # NY 10:30 AM (EU also open, must be skipped)
    fresh_ts = int((now - timedelta(minutes=10)).timestamp())
    pub_iso = (now - timedelta(hours=2)).isoformat()
    yahoo_news_calls: list[str] = []
    scanned_urls: list[str] = []

    class USOnlySession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "/quote/IFX.DE/" in url or "/quote/ASML.AS/" in url:
                raise AssertionError(f"Must NOT probe non-US market {url} during US trading hours!")
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "/quote/" in url:
                sym = url.rstrip("/").rsplit("/", 1)[-1]
                yahoo_news_calls.append(sym)
                return _DummyResponse(200, text=_headline_html(f"{sym} Yahoo live chip breakthrough headline", pub_iso), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            scanned_urls.append(url)
            if "america/scan" not in url:
                raise AssertionError(f"Must NOT scan {url} during US trading hours!")
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.1, 18e6, 1.0, 1.0, 2.0, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                    {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi", "NASDAQ", "fund", 450.0, 0.1, 5e6, 1.0, 1.5, 2.5, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                ]})
            if any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or []):
                return _DummyResponse(200, {"data": [
                    {"s": f"NASDAQ:US{i:02d}X", "d": [f"US{i:02d}X", f"US Semi {i} Corp", "NASDAQ", "stock", 120.0, 12.0 - 0.2 * i, 20e6, 2.5, 6.0, 2.5, 1.0, 80e9, "Electronic Technology", "Semiconductors", "delayed", "USD", fresh_ts]}
                    for i in range(12)
                ]})
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        USOnlySession(),  # type: ignore[arg-type]
        max_items=12,
        tradingview_regions=["america", "netherlands", "germany"],
        finnhub_api_key="fh_budget_key_123456",
        now_utc=now,
    )
    assert st.status == "ok" and len(cats) == 12
    assert all("america/scan" in u for u in scanned_urls)
    assert len(yahoo_news_calls) == 12
    assert all("Yahoo live chip breakthrough" in c.summary for c in cats)

    yahoo_429_gets: list[str] = []
    fh_quote_calls = 0

    class Step1RateLimitedSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            nonlocal fh_quote_calls
            if "finance.yahoo.com" in url:
                yahoo_429_gets.append(url)
                return _DummyResponse(429, text="Blocked", url=url)
            if "finnhub.io/api/v1/quote" in url:
                fh_quote_calls += 1
                assert (headers or {}).get("X-Finnhub-Token") == "fh_key_999999"
                return _DummyResponse(200, {"c": 680.0, "t": fresh_ts})
            if "finnhub.io/api/v1/company-news" in url:
                return _DummyResponse(200, [{"headline": "Finnhub direct headline after Step 1 Yahoo 429", "datetime": fresh_ts}])
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            return USOnlySession().post(url, json=json, timeout=timeout)

    sigs2, cats2, st2 = collect_market_ticker_anomalies(
        Step1RateLimitedSession(),  # type: ignore[arg-type]
        max_items=6,
        tradingview_regions=["america", "netherlands", "germany"],
        finnhub_api_key="fh_key_999999",
        now_utc=now,
    )
    assert st2.status == "ok" and "news_fallback=finnhub" in st2.detail
    assert len(yahoo_429_gets) == 1
    assert fh_quote_calls == 1
    assert any("Finnhub direct headline after Step 1 Yahoo 429" in c.summary for c in cats2)


def test_finnhub_step6_news_fallback_adr_mapping_and_429_circuit_breaker() -> None:
    """Verifies X-Finnhub-Token header auth (never ?token=), 72h freshness + non-null timestamp
    filter, restored ADR mappings (`2330.TW` -> `TSM`, `SAP.DE` -> `SAP`, `9866.HK` -> `NIO`),
    secret redaction, and Finnhub 401/429 per-cycle circuit breaking."""
    now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)
    fresh_ts = int((now - timedelta(hours=3)).timestamp())
    stale_ts = int((now - timedelta(hours=96)).timestamp())
    secret_key = "fh_test_secret_token_987654"

    assert secret_key not in redact_secrets(f"Finnhub failed with {secret_key}", extra_secrets=(secret_key,))

    captured_fh_calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    class FinnhubFallbackSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "finnhub.io/api/v1/company-news" in url:
                captured_fh_calls.append((url, dict(params or {}), dict(headers or {})))
                sym = (params or {}).get("symbol")
                if sym == "MU":
                    return _DummyResponse(200, [
                        {"headline": "Undated Micron blurb with null datetime", "datetime": None},
                        {"headline": "Old Micron quarterly recap from last week", "datetime": stale_ts},
                        {"headline": "Micron HBM4 12-Hi qualification passes NVIDIA Rubin thermal validation", "datetime": fresh_ts},
                    ])
                if sym == "TSM":
                    return _DummyResponse(200, [
                        {"headline": "TSMC expands CoWoS-L 3.5x reticle packaging capacity 40% for 2027", "datetime": fresh_ts},
                    ])
                if sym == "SAP":
                    return _DummyResponse(200, [
                        {"headline": "SAP S/4HANA cloud AI backlog accelerates 28% in Q4 enterprise bookings", "datetime": fresh_ts},
                    ])
                if sym == "NIO":
                    return _DummyResponse(200, [
                        {"headline": "NIO unveils 5nm Shenji autonomous driving chip mass production ramp", "datetime": fresh_ts},
                    ])
                return _DummyResponse(200, [])
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "/quote/MU/" in url:
                return _DummyResponse(429, text="Rate limited on quote HTML", url=url)
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.2, 18_000_000, 1.0, 1.0, 2.0, 1.2, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                    {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi ETF", "NASDAQ", "fund", 450.0, -0.5, 5_000_000, 1.0, 1.8, 3.2, 1.9, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                ]})
            is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
            if is_gainers:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:MU", "d": ["MU", "Micron Technology, Inc.", "NASDAQ", "stock", 108.0, 9.4, 42_000_000, 3.0, 8.2, 3.4, 1.5, 120_000_000_000.0, "Electronic Technology", "Semiconductors", "delayed", "USD"]},
                ]})
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        FinnhubFallbackSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        finnhub_api_key=secret_key,
        now_utc=now,
    )
    assert st.status == "ok" and "news_fallback=finnhub" in st.detail
    assert len(cats) == 1 and cats[0].ticker == "MU"
    assert "Micron HBM4 12-Hi qualification passes NVIDIA Rubin" in sigs[0].summary[:220]
    assert "Old Micron quarterly recap" not in sigs[0].summary
    assert "Undated Micron blurb" not in sigs[0].summary
    assert len(captured_fh_calls) == 1
    fh_url, fh_params, fh_headers = captured_fh_calls[0]
    assert "token=" not in fh_url and "token" not in fh_params
    assert fh_headers.get("X-Finnhub-Token") == secret_key

    tw_titles, tw_rl = _enrich_ticker_via_finnhub_news(FinnhubFallbackSession(), "2330.TW", now, api_key=secret_key)  # type: ignore[arg-type]
    assert tw_rl is False and tw_titles == ["TSMC expands CoWoS-L 3.5x reticle packaging capacity 40% for 2027"]

    sap_titles, sap_rl = _enrich_ticker_via_finnhub_news(FinnhubFallbackSession(), "SAP.DE", now, api_key=secret_key)  # type: ignore[arg-type]
    assert sap_rl is False and sap_titles == ["SAP S/4HANA cloud AI backlog accelerates 28% in Q4 enterprise bookings"]

    nio_titles, nio_rl = _enrich_ticker_via_finnhub_news(FinnhubFallbackSession(), "9866.HK", now, api_key=secret_key)  # type: ignore[arg-type]
    assert nio_rl is False and nio_titles == ["NIO unveils 5nm Shenji autonomous driving chip mass production ramp"]

    class Finnhub401Stub:
        def get(self, url, params=None, headers=None, timeout=10) -> _DummyResponse:
            return _DummyResponse(401, text="Invalid API key")

    bad_titles, bad_rl = _enrich_ticker_via_finnhub_news(Finnhub401Stub(), "MU", now, api_key=secret_key)  # type: ignore[arg-type]
    assert bad_titles == [] and bad_rl is True


def test_pr22_us_only_stub_compatibility_and_holiday_short_circuit_preserved() -> None:
    """Guarantees existing PR #22 US-only TradingView mock sessions still execute exact weekend/holiday
    short-circuit and exact 3-POST active US scan during US market hours."""
    dec26_now = datetime(2026, 12, 26, 12, 3, 11, tzinfo=timezone.utc)  # Saturday
    dec24_close = int(datetime(2026, 12, 24, 18, 0, 0, tzinfo=timezone.utc).timestamp())

    class HolidayUSStub:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", dec24_close), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            raise AssertionError("Should not POST to TradingView on weekend/holiday!")

    sigs_h, cats_h, st_h = collect_market_ticker_anomalies(HolidayUSStub(), now_utc=dec26_now)  # type: ignore[arg-type]
    assert st_h.status == "ok" and sigs_h == [] and cats_h == []
    assert "market_closed_stale_benchmark" in st_h.detail and "mode=tradingview" in st_h.detail

    active_now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)  # Thu 12:30 ET (US open)
    fresh_trade = int((active_now - timedelta(minutes=5)).timestamp())
    tv_posts = 0

    class Active15ColUSStub:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_trade), url=url)
            if "/quote/PHOTX/" in url:
                return _DummyResponse(
                    200,
                    text=_headline_html("Photonix ships 200G EML silicon photonics lasers for 1.6T AI clusters", (active_now - timedelta(hours=2)).isoformat()),
                    url=url,
                )
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            nonlocal tv_posts
            tv_posts += 1
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(200, {"data": [
                    {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.84, 0.53, 18_400_000, 1.0, 0.92, 2.02, 1.36, None, "Miscellaneous", "ETF", "delayed"]},
                    {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi ETF", "NASDAQ", "fund", 448.65, -0.67, 4_500_000, 1.0, 1.95, 3.72, 2.09, None, "Miscellaneous", "ETF", "delayed"]},
                ]})
            is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
            if is_gainers:
                return _DummyResponse(200, {"data": [
                    {"s": "OTC:VZHGF", "d": ["VZHGF", "VZ Holding AG", "OTC", "stock", 200.3, 120.2, 175, 1.97, 54.6, 0.0, 1.16, 8_400_000_000, "Finance", "Investment Managers", "delayed"]},
                    {"s": "NASDAQ:PHOTX", "d": ["PHOTX", "Photonix Optical Systems Inc.", "NASDAQ", "stock", 84.5, 9.2, 3_500_000, 3.1, 8.9, 3.5, 1.6, 7_200_000_000, "Electronic Technology", "Semiconductors", "delayed"]},
                ]})
            return _DummyResponse(200, {"data": []})

    sigs_a, cats_a, st_a = collect_market_ticker_anomalies(Active15ColUSStub(), now_utc=active_now)  # type: ignore[arg-type]
    assert st_a.status == "ok" and tv_posts == 3
    assert len(sigs_a) == 1 and cats_a[0].ticker == "PHOTX"
    assert "vs SMH" in cats_a[0].label
    assert "Photonix ships 200G EML silicon photonics lasers" in sigs_a[0].summary[:220]
