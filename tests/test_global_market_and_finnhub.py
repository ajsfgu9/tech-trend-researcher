"""Regression tests for global multi-region TradingView equity scanning and Finnhub Step 6 fallback."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from src.market_catalysts import (
    _TRADINGVIEW_REGION_REGISTRY,
    _deduplicate_by_company_name,
    _derive_dynamic_company_aliases,
    _enrich_ticker_via_finnhub_news,
    _is_region_market_open,
    _normalize_tv_symbol_to_yahoo,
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


def _headline_html(title: str, pub_iso: str) -> str:
    return _sveltekit_html(
        [
            (
                "https://finance.yahoo.com/xhr/ncp?queryRef=tickerStream",
                {"data": {"tickerStream": {"stream": [{"content": {"title": title, "pubDate": pub_iso}}]}}},
            )
        ]
    )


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


def test_global_tradingview_scans_asia_and_europe_when_us_is_closed_and_normalizes_fx() -> None:
    """During Asia open hours (Mon 05:00 UTC) when US markets are closed by market-hour schedule:
    1) US receives ZERO Yahoo probes and ZERO TradingView scans.
    2) Taiwan (`2330.TW` TSMC) & Japan (`6857.T` Advantest) fire with exact USD market-cap
       conversion (`$850B`, `$58B`), local penny-stock floors, and microcap rejection (`<$1B USD`).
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


def test_dynamic_company_name_volume_dedup_balanced_allocation_and_adr_aliases() -> None:
    """1) Dynamic company-name deduplication drops the lower USD trading volume listing with ZERO
       hardcoded ticker maps (`TSM`/`2330.TW`, `ASML`/`ASML.AS`, `GOOG`/`GOOGL`).
    2) Unrelated companies sharing generic/industry words (`Applied Materials` vs
       `Applied Optoelectronics`, `Amazon.com` vs `JD.com`, `Taiwan Semiconductor` vs
       `BE Semiconductor`) are NEVER falsely collapsed.
    3) Curated ADR aliases (`SKHY`, `BABA`) stay intact, and balanced slot allocation reserves
       ~67% US and ~33% international."""
    _, skhy_aliases, _ = _derive_dynamic_company_aliases("SKHY", "SK Hynix Inc.", "Semiconductors")
    _, baba_aliases, _ = _derive_dynamic_company_aliases("BABA", "Alibaba Group Holding", "Internet Software/Services")
    assert "hbm4" in skhy_aliases and "sk hynix" in skhy_aliases
    assert "qwen" in baba_aliases and "alicloud" in baba_aliases

    pool = [
        {"sym": "2330.TW", "company_name": "Taiwan Semiconductor Manufacturing Co., Ltd.", "dollar_vol_usd": 1.6e9, "is_us": False, "region": "taiwan", "tier": 2, "strength": 85.0, "driver_move": 7.0},
        {"sym": "TSM", "company_name": "Taiwan Semiconductor Manufacturing Company Ltd.", "dollar_vol_usd": 2.9e9, "is_us": True, "region": "america", "tier": 2, "strength": 84.0, "driver_move": 6.8},
        {"sym": "ASML.AS", "company_name": "ASML Holding N.V.", "dollar_vol_usd": 950e6, "is_us": False, "region": "netherlands", "tier": 2, "strength": 91.0, "driver_move": 11.0},
        {"sym": "ASML", "company_name": "ASML Holding N.V. - NY Registry Shares", "dollar_vol_usd": 420e6, "is_us": True, "region": "america", "tier": 2, "strength": 82.0, "driver_move": 6.0},
        {"sym": "GOOG", "company_name": "Alphabet Inc.", "dollar_vol_usd": 2.1e9, "is_us": True, "region": "america", "tier": 2, "strength": 88.0, "driver_move": 7.5},
        {"sym": "GOOGL", "company_name": "Alphabet Inc. Class A", "dollar_vol_usd": 3.4e9, "is_us": True, "region": "america", "tier": 2, "strength": 87.0, "driver_move": 7.2},
        # Unrelated firms sharing generic words must all survive
        {"sym": "AMAT", "company_name": "Applied Materials, Inc.", "dollar_vol_usd": 1.2e9, "is_us": True, "region": "america", "tier": 2, "strength": 80.0, "driver_move": 6.0},
        {"sym": "AAOI", "company_name": "Applied Optoelectronics, Inc.", "dollar_vol_usd": 80e6, "is_us": True, "region": "america", "tier": 2, "strength": 79.0, "driver_move": 5.8},
        {"sym": "AMZN", "company_name": "Amazon.com, Inc.", "dollar_vol_usd": 4.5e9, "is_us": True, "region": "america", "tier": 2, "strength": 86.0, "driver_move": 6.5},
        {"sym": "JD", "company_name": "JD.com, Inc.", "dollar_vol_usd": 600e6, "is_us": True, "region": "america", "tier": 2, "strength": 78.0, "driver_move": 5.5},
        {"sym": "BESI.AS", "company_name": "BE Semiconductor Industries N.V.", "dollar_vol_usd": 120e6, "is_us": False, "region": "netherlands", "tier": 2, "strength": 81.0, "driver_move": 6.2},
    ]
    deduped = _deduplicate_by_company_name(pool)
    assert {c["sym"] for c in deduped} == {"TSM", "ASML.AS", "GOOGL", "AMAT", "AAOI", "AMZN", "JD", "BESI.AS"}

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


def test_step6_html_budget_reserves_international_headlines_and_step1_429_stops_amplification() -> None:
    """1) During EU+US overlap (15:30 UTC), at max_items=12 (8 US + 4 Germany) with 8-call Yahoo HTML
       cap, US shocks cannot starve non-ADR German shocks of Yahoo headlines: 3 German shocks get
       Yahoo headlines while remaining US shocks fall back cleanly to Finnhub.
    2) When Yahoo Step 1 returns 429 on QQQ, remaining open regions are NOT probed on Yahoo and Step 5
       routes directly to Finnhub with zero redundant Yahoo calls."""
    now = datetime(2026, 12, 22, 15, 30, 0, tzinfo=timezone.utc)  # NY 10:30 AM + Berlin/Amsterdam 16:30 CET
    fresh_ts = int((now - timedelta(minutes=10)).timestamp())
    pub_iso = (now - timedelta(hours=2)).isoformat()
    yahoo_news_calls: list[str] = []
    finnhub_news_calls: list[str] = []

    class SharedBudgetSession:
        def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _DummyResponse:
            if "finnhub.io/api/v1/company-news" in url:
                sym = str((params or {}).get("symbol") or "")
                finnhub_news_calls.append(sym)
                return _DummyResponse(200, [{"headline": f"{sym} Finnhub breaking semiconductor earnings surge", "datetime": fresh_ts}])
            if "/quote/QQQ/" in url or "/quote/IFX.DE/" in url or "/quote/ASML.AS/" in url:
                return _DummyResponse(200, text=_quote_time_html("PROBE", fresh_ts), url=url)
            if "/quote/" in url:
                sym = url.rstrip("/").rsplit("/", 1)[-1]
                yahoo_news_calls.append(sym)
                return _DummyResponse(200, text=_headline_html(f"{sym} Yahoo live chip breakthrough headline", pub_iso), url=url)
            return _DummyResponse(404)

        def post(self, url: str, json=None, timeout=12) -> _DummyResponse:
            body = json or {}
            if "america/scan" in url:
                if "symbols" in body:
                    return _DummyResponse(200, {"data": [
                        {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 680.0, 0.1, 18e6, 1.0, 1.0, 2.0, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                        {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi", "NASDAQ", "fund", 450.0, 0.1, 5e6, 1.0, 1.5, 2.5, 1.0, None, "Misc", "ETF", "delayed", "USD", fresh_ts]},
                    ]})
                if any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or []):
                    return _DummyResponse(200, {"data": [
                        {"s": f"NASDAQ:US{i:02d}X", "d": [f"US{i:02d}X", f"US Semi {i} Corp", "NASDAQ", "stock", 120.0, 12.0 - 0.2 * i, 20e6, 2.5, 6.0, 2.5, 1.0, 80e9, "Electronic Technology", "Semiconductors", "delayed", "USD", fresh_ts]}
                        for i in range(10)
                    ]})
                return _DummyResponse(200, {"data": []})
            if "germany/scan" in url:
                if "symbols" in body:
                    return _DummyResponse(200, {"data": [
                        {"s": "XETR:EXS1", "d": ["EXS1", "DAX ETF", "XETR", "fund", 180.0, 0.1, 5e5, 1.0, 1.0, 1.8, 1.0, None, "Misc", "ETF", "delayed", "EUR", fresh_ts]},
                    ]})
                if any(f.get("operation") == "greater" and f.get("left") == "change" for f in body.get("filter") or []):
                    return _DummyResponse(200, {"data": [
                        {"s": f"XETR:DE{i:02d}X", "d": [f"DE{i:02d}X", f"Bavaria{i} Wafer AG", "XETR", "stock", 85.0, 7.5 - 0.1 * i, 4e6, 2.2, 5.0, 2.8, 1.0, 40e9, "Electronic Technology", "Semiconductors", "delayed", "EUR", fresh_ts]}
                        for i in range(4)
                    ]})
                return _DummyResponse(200, {"data": []})
            return _DummyResponse(200, {"data": []})

    sigs, cats, st = collect_market_ticker_anomalies(
        SharedBudgetSession(),  # type: ignore[arg-type]
        max_items=12,
        tradingview_regions=["america", "germany"],
        finnhub_api_key="fh_budget_key_123456",
        now_utc=now,
    )
    assert st.status == "ok" and len(cats) == 12
    assert len(yahoo_news_calls) == 8
    de_yahoo = [s for s in yahoo_news_calls if s.endswith(".DE")]
    assert len(de_yahoo) == 3
    assert len(finnhub_news_calls) == 3
    de_cats_with_news = [c for c in cats if c.ticker.endswith(".DE") and "Yahoo live chip breakthrough" in c.summary]
    assert len(de_cats_with_news) == 3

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
            return SharedBudgetSession().post(url, json=json, timeout=timeout)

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
    """Verifies X-Finnhub-Token header auth (never ?token=), 72h freshness filter, ADR mapping
    (`2330.TW` -> `TSM`), secret redaction, and Finnhub 401/429 per-cycle circuit breaking."""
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
                        {"headline": "Old Micron quarterly recap from last week", "datetime": stale_ts},
                        {"headline": "Micron HBM4 12-Hi qualification passes NVIDIA Rubin thermal validation", "datetime": fresh_ts},
                    ])
                if sym == "TSM":
                    return _DummyResponse(200, [
                        {"headline": "TSMC expands CoWoS-L 3.5x reticle packaging capacity 40% for 2027", "datetime": fresh_ts},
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

    active_now = datetime(2026, 12, 24, 17, 30, 0, tzinfo=timezone.utc)  # Thu 12:30 ET (US open, EU/Asia closed)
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
