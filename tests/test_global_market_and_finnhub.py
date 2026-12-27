"""Regression tests for global multi-region TradingView equity scanning and Finnhub Step 6 fallback."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from src.market_catalysts import (
    _deduplicate_dual_listed_candidates,
    _enrich_ticker_via_finnhub_news,
    _normalize_tv_symbol_to_yahoo,
    _select_balanced_global_candidates,
    _TRADINGVIEW_REGION_REGISTRY,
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


def test_global_tradingview_scans_asia_and_europe_when_us_is_closed_and_normalizes_fx() -> None:
    """When US markets are closed (QQQ stale >36h) while Taiwan & Japan are actively trading:
    1) US TradingView scan is skipped cleanly (no stale US alerts).
    2) Taiwan (`2330.TW` TSMC) & Japan (`6857.T` Advantest) fire with exact USD market-cap
       conversion (`$850B`, `$58B`), local penny-stock floors, and microcap rejection (`<$1B USD`).
    3) HKEX numeric tickers zero-pad cleanly (`981` -> `0981.HK`)."""
    now = datetime(2026, 12, 28, 6, 0, 0, tzinfo=timezone.utc)
    stale_us_close = int((now - timedelta(hours=60)).timestamp())
    fresh_asia_trade = int((now - timedelta(minutes=15)).timestamp())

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
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(200, text="<html><body>Empty history</body></html>", url=url)
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", stale_us_close), url=url)
            if "/quote/2330.TW/" in url:
                return _DummyResponse(200, text=_quote_time_html("2330.TW", fresh_asia_trade), url=url)
            if "/quote/8035.T/" in url:
                return _DummyResponse(200, text=_quote_time_html("8035.T", fresh_asia_trade), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            tv_urls_called.append(url)
            body = json or {}
            if "america/scan" in url:
                raise AssertionError("Must NOT scan US TradingView when QQQ is >36h stale!")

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


def test_balanced_global_allocation_preserves_us_valuation_and_international_shocks_with_adr_dedup() -> None:
    """1) Dual-listed ADR + home listing (`TSM` vs `2330.TW`) collapse to 1 item without duplicates.
    2) When 8 US shocks and 6 international shocks compete for `max_items=6`, US retains ~67% (4 slots)
       while international keeps ~33% (2 slots, diversified across regions) so neither crowds out the other."""
    dual = [
        {"sym": "2330.TW", "is_us": False, "region": "taiwan", "tier": 2, "strength": 85.0, "driver_move": 7.0},
        {"sym": "TSM", "is_us": True, "region": "america", "tier": 2, "strength": 84.0, "driver_move": 6.8},
        {"sym": "ASML.AS", "is_us": False, "region": "netherlands", "tier": 2, "strength": 91.0, "driver_move": 11.0},
        {"sym": "ASML", "is_us": True, "region": "america", "tier": 2, "strength": 82.0, "driver_move": 6.0},
    ]
    deduped = _deduplicate_dual_listed_candidates(dual)
    deduped_syms = {c["sym"] for c in deduped}
    assert deduped_syms == {"TSM", "ASML.AS"}

    mixed_pool = [
        {"sym": f"US{i}", "is_us": True, "region": "america", "tier": 2, "strength": 95.0 - i, "driver_move": 10.0 - 0.5 * i}
        for i in range(8)
    ] + [
        {"sym": "2330.TW", "is_us": False, "region": "taiwan", "tier": 2, "strength": 82.0, "driver_move": 7.0},
        {"sym": "2454.TW", "is_us": False, "region": "taiwan", "tier": 2, "strength": 81.0, "driver_move": 6.8},
        {"sym": "3711.TW", "is_us": False, "region": "taiwan", "tier": 2, "strength": 80.5, "driver_move": 6.6},
        {"sym": "6857.T", "is_us": False, "region": "japan", "tier": 2, "strength": 80.0, "driver_move": 6.5},
        {"sym": "000660.KS", "is_us": False, "region": "korea", "tier": 2, "strength": 79.0, "driver_move": 6.2},
    ]
    chosen = _select_balanced_global_candidates(mixed_pool, max_items=6)
    assert len(chosen) == 6
    us_chosen = [c for c in chosen if c["is_us"]]
    intl_chosen = [c for c in chosen if not c["is_us"]]
    assert len(us_chosen) == 4
    assert len(intl_chosen) == 2
    assert {c["sym"] for c in us_chosen} == {"US0", "US1", "US2", "US3"}


def test_finnhub_step6_news_fallback_and_adr_mapping_with_header_auth_and_redaction() -> None:
    """When Yahoo Step 6 `/quote/{sym}/` returns 429 or 0 fresh headlines, Finnhub `/api/v1/company-news`
    supplies fresh (<=72h) headlines using `X-Finnhub-Token` header auth (never `?token=`), maps
    `2330.TW` -> `TSM`, skips >72h stale articles, and redacts `FINNHUB_API_KEY` from logs."""
    now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)
    fresh_ts = int((now - timedelta(hours=3)).timestamp())
    stale_ts = int((now - timedelta(hours=96)).timestamp())
    secret_key = "fh_test_secret_token_987654"

    assert secret_key not in redact_secrets(f"Finnhub failed with {secret_key}", extra_secrets=(secret_key,))

    captured_fh_calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    class FinnhubFallbackSession:
        def get(
            self,
            url: str,
            params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout: int = 12,
            allow_redirects: bool = True,
        ) -> _DummyResponse:
            if "finnhub.io/api/v1/company-news" in url:
                captured_fh_calls.append((url, dict(params or {}), dict(headers or {})))
                sym = (params or {}).get("symbol")
                if sym == "MU":
                    return _DummyResponse(
                        200,
                        [
                            {"headline": "Old Micron quarterly recap from last week", "datetime": stale_ts},
                            {"headline": "Micron HBM4 12-Hi qualification passes NVIDIA Rubin thermal validation", "datetime": fresh_ts},
                        ],
                    )
                if sym == "TSM":
                    return _DummyResponse(
                        200,
                        [
                            {"headline": "TSMC expands CoWoS-L 3.5x reticle packaging capacity 40% for 2027", "datetime": fresh_ts},
                        ],
                    )
                return _DummyResponse(200, [])
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(200, text="<html><body>Empty</body></html>", url=url)
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_ts), url=url)
            if "/quote/MU/" in url:
                return _DummyResponse(429, text="Rate limited on quote HTML", url=url)
            return _DummyResponse(404)

        def post(self, url: str, json: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            body = json or {}
            if "symbols" in body:
                return _DummyResponse(
                    200,
                    {
                        "data": [
                            {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.2, 18_000_000, 1.0, 1.0, 2.0, 1.2, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                            {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi ETF", "NASDAQ", "fund", 450.0, -0.5, 5_000_000, 1.0, 1.8, 3.2, 1.9, None, "Miscellaneous", "ETF", "delayed", "USD"]},
                        ]
                    },
                )
            is_gainers = any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or [])
            if is_gainers:
                return _DummyResponse(
                    200,
                    {
                        "data": [
                            {"s": "NASDAQ:MU", "d": ["MU", "Micron Technology, Inc.", "NASDAQ", "stock", 108.0, 9.4, 42_000_000, 3.0, 8.2, 3.4, 1.5, 120_000_000_000.0, "Electronic Technology", "Semiconductors", "delayed", "USD"]},
                        ]
                    },
                )
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        FinnhubFallbackSession(),  # type: ignore[arg-type]
        tradingview_regions=["america"],
        finnhub_api_key=secret_key,
        now_utc=now,
    )
    assert st.status == "ok"
    assert "news_fallback=finnhub" in st.detail
    assert len(cats) == 1 and cats[0].ticker == "MU"
    assert "Micron HBM4 12-Hi qualification passes NVIDIA Rubin" in sigs[0].summary[:220]
    assert "Old Micron quarterly recap" not in sigs[0].summary
    assert len(captured_fh_calls) == 1
    fh_url, fh_params, fh_headers = captured_fh_calls[0]
    assert "token=" not in fh_url and "token" not in fh_params
    assert fh_headers.get("X-Finnhub-Token") == secret_key

    tw_titles, tw_rl = _enrich_ticker_via_finnhub_news(
        FinnhubFallbackSession(),  # type: ignore[arg-type]
        "2330.TW",
        now,
        api_key=secret_key,
    )
    assert tw_rl is False
    assert tw_titles == ["TSMC expands CoWoS-L 3.5x reticle packaging capacity 40% for 2027"]


def test_pr22_us_only_stub_compatibility_and_holiday_short_circuit_preserved() -> None:
    """Guarantees existing PR #22 US-only TradingView mock sessions (returning 404 for unknown
    non-US probes and 15-column rows without `currency`) still execute exact holiday short-circuit
    and exact 3-POST active US scan."""
    dec26_now = datetime(2026, 12, 26, 12, 3, 11, tzinfo=timezone.utc)
    dec24_close = int(datetime(2026, 12, 24, 18, 0, 0, tzinfo=timezone.utc).timestamp())

    class HolidayUSStub:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(200, text="<html>Empty</html>", url=url)
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", dec24_close), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            raise AssertionError("Should not POST to TradingView on stale holiday!")

    sigs_h, cats_h, st_h = collect_market_ticker_anomalies(HolidayUSStub(), now_utc=dec26_now)  # type: ignore[arg-type]
    assert st_h.status == "ok" and sigs_h == [] and cats_h == []
    assert "market_closed_stale_benchmark" in st_h.detail and "mode=tradingview" in st_h.detail

    active_now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)
    fresh_trade = int((active_now - timedelta(minutes=5)).timestamp())
    tv_posts = 0

    class Active15ColUSStub:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(200, text="<html>Empty</html>", url=url)
            if "/quote/QQQ/" in url:
                return _DummyResponse(200, text=_quote_time_html("QQQ", fresh_trade), url=url)
            if "/quote/PHOTX/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        ("https://finance.yahoo.com/xhr/ncp?queryRef=tickerStream", {"data": {"tickerStream": {"stream": [{"content": {"title": "Photonix ships 200G EML silicon photonics lasers for 1.6T AI clusters", "pubDate": (active_now - timedelta(hours=2)).isoformat()}}]}}})
                    ]),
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
