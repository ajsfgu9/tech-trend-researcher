"""Regression tests for Phase 2: Dynamic Market-Wide Valuation Shocks, Polymarket Catalyst
Triggers, Entity-Catalyst Reverse Retrieval, and Isolated Cross-Bot Specialist Convergence Radar."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from src.llm_client import DualLLMClient
from src.market_catalysts import (
    DEFAULT_MARKET_TICKERS,
    _catalyst_embedding_text,
    _derive_dynamic_company_aliases,
    _estimate_intraday_volume_fraction,
    _format_catalyst_metric,
    _match_catalyst_entities_in_item,
    collect_market_ticker_anomalies,
    collect_polymarket_shocks,
    retrieve_catalyst_db_context,
)
from src.models import (
    BotDBItem,
    ExternalSignal,
    ExternalTrendCluster,
    MarketCatalyst,
    SourceDBConfig,
    get_platform_causal_layer,
)
from src.researcher import run_pipeline
from src.security_utils import validate_ticker_symbol
from src.similarity import EmbeddingEngine
from src.specialist_convergence import _publisher_family_key, detect_specialist_convergence
from src.state_store import StateStore
from src.telegram_notifier import format_telegram_report_html


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _chart_payload(
    ts: list[int],
    closes: list[float],
    vols: list[float],
    inst_type: str = "EQUITY",
    reg_period: dict[str, int] | None = None,
    reg_mkt_time: int | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {"instrumentType": inst_type}
    if reg_period is not None:
        meta["currentTradingPeriod"] = {"regular": reg_period}
    if reg_mkt_time is not None:
        meta["regularMarketTime"] = reg_mkt_time
    return {
        "chart": {
            "result": [
                {
                    "meta": meta,
                    "timestamp": ts,
                    "indicators": {"quote": [{"close": closes, "volume": vols}]},
                }
            ]
        }
    }


def test_ticker_validator_and_market_anomaly_collector_filters_normal_and_stale_bars() -> None:
    assert validate_ticker_symbol("$nvda") == "NVDA"
    assert validate_ticker_symbol("2330.TW") == "2330.TW"
    assert validate_ticker_symbol("BRK-B") == "BRK-B"
    assert validate_ticker_symbol("../etc/passwd") is None
    assert validate_ticker_symbol("NVDA?foo=1") is None
    assert validate_ticker_symbol("http://evil.com") is None
    assert get_platform_causal_layer("market_anomaly") == "L3"
    assert get_platform_causal_layer("polymarket") == "L3"

    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    called_urls: list[str] = []

    class FakeYahooSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            called_urls.append(url)
            base_ts = [int((now - timedelta(days=22 - i)).timestamp()) for i in range(20)]
            base_closes = [100.0 + (1.0 if i % 2 == 0 else -0.8) for i in range(20)]
            base_vols = [10_000_000] * 20
            if url.endswith("/ASML"):
                ts = base_ts + [int((now - timedelta(hours=2)).timestamp())]
                closes = base_closes + [base_closes[-1] * 0.938]  # -6.2% drop
                vols = base_vols + [28_000_000]  # 2.8x vol
            elif url.endswith("/NVDA"):
                ts = base_ts + [int((now - timedelta(hours=2)).timestamp())]
                closes = base_closes + [base_closes[-1] * 1.008]  # +0.8% normal
                vols = base_vols + [10_500_000]
            elif url.endswith("/OKLO"):
                # High-beta ticker swinging ±6.5% routinely (z < 1.8 and normal 1.0x volume -> NOT an anomaly)
                hb_closes = [100.0 * (1.06 if i % 2 == 0 else 0.94) for i in range(20)]
                ts = base_ts + [int((now - timedelta(hours=2)).timestamp())]
                closes = hb_closes + [hb_closes[-1] * 1.065]
                vols = base_vols + [10_000_000]
            elif url.endswith("/TSM"):
                ts = base_ts + [int((now - timedelta(hours=60)).timestamp())]  # Stale weekend bar
                closes = base_closes + [base_closes[-1] * 1.07]
                vols = base_vols + [25_000_000]
            elif url.endswith("/MU"):
                return _DummyResponse(429, text="Too Many Requests")
            else:
                return _DummyResponse(200, {"chart": {"result": []}})
            return _DummyResponse(
                200,
                {
                    "chart": {
                        "result": [
                            {
                                "timestamp": ts,
                                "indicators": {"quote": [{"close": closes, "volume": vols}]},
                            }
                        ]
                    }
                },
            )

    sigs, cats, st = collect_market_ticker_anomalies(
        FakeYahooSession(),  # type: ignore[arg-type]
        tickers=["ASML", "NVDA", "OKLO", "TSM", "../evil", "MU", "AMD"],
        now_utc=now,
    )
    assert st.status == "ok"
    assert len(sigs) == 1 and len(cats) == 1
    assert cats[0].ticker == "ASML"
    assert cats[0].pct_change is not None and cats[0].pct_change < -6.0
    assert cats[0].rel_volume is not None and cats[0].rel_volume >= 2.7
    assert sigs[0].platform == "market_anomaly"
    assert not any(u.endswith("/AMD") for u in called_urls)


def test_dynamic_market_wide_discovery_beta_adjustment_tech_budget_and_headline_first_match_text() -> None:
    """Market-wide Yahoo screener discovery catches novel tech movers outside any static watchlist,
    drops non-tech screener movers BEFORE spending chart calls, suppresses macro-beta drops vs SMH,
    normalizes intraday partial-day volume pace, and leads ExternalSignal.summary with live Yahoo
    headlines so ExternalSignal.match_text() (`summary[:220]`) preserves them for Output 1 clustering."""
    assert DEFAULT_MARKET_TICKERS == ()
    now = datetime(2026, 12, 14, 15, 30, 0, tzinfo=timezone.utc)  # 10:30 AM EST (1h into 6.5h session)
    reg_start = int(datetime(2026, 12, 14, 14, 30, 0, tzinfo=timezone.utc).timestamp())
    reg_end = int(datetime(2026, 12, 14, 21, 0, 0, tzinfo=timezone.utc).timestamp())
    today_ts = int(now.timestamp())
    base_ts = [int((now - timedelta(days=22 - i)).timestamp()) for i in range(20)]
    ts_all = base_ts + [today_ts]
    base_closes = [100.0 + (0.6 if i % 2 == 0 else -0.5) for i in range(20)]
    base_vols = [10_000_000] * 20
    chart_calls: list[str] = []

    class FakeDynamicYahooSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            params = params or {}
            if "/screener/predefined/saved" in url:
                scr = params.get("scrIds")
                if scr == "day_gainers":
                    non_tech_flood = [
                        {
                            "symbol": f"BURGR{i}",
                            "quoteType": "EQUITY",
                            "longName": f"Burger Fiesta Holdings {i} Corp.",
                            "sector": "Consumer Cyclical",
                            "industry": "Restaurants",
                            "marketCap": 4_200_000_000,
                            "regularMarketChangePercent": 25.0 + i * 0.1,
                            "regularMarketTime": today_ts,
                        }
                        for i in range(20)
                    ]
                    return _DummyResponse(
                        200,
                        {
                            "finance": {
                                "result": [
                                    {
                                        "quotes": non_tech_flood
                                        + [
                                            {
                                                "symbol": "PHOTX",
                                                "quoteType": "EQUITY",
                                                "longName": "Photonix Optical Systems Inc.",
                                                "sector": "Technology",
                                                "industry": "Semiconductors",
                                                "marketCap": 6_500_000_000,
                                                "regularMarketChangePercent": 5.8,
                                                "regularMarketTime": today_ts,
                                            },
                                            {
                                                "symbol": "PNNY",
                                                "quoteType": "EQUITY",
                                                "longName": "Penny Quantum Corp.",
                                                "sector": "Technology",
                                                "industry": "Semiconductors",
                                                "marketCap": 120_000_000,
                                                "regularMarketChangePercent": 35.0,
                                                "regularMarketTime": today_ts,
                                            },
                                            {
                                                "symbol": "SOXL",
                                                "quoteType": "ETF",
                                                "longName": "Direxion Daily Semiconductor Bull 3X",
                                                "marketCap": 9_000_000_000,
                                                "regularMarketChangePercent": 10.0,
                                                "regularMarketTime": today_ts,
                                            },
                                        ]
                                    }
                                ]
                            }
                        },
                    )
                if scr == "day_losers":
                    return _DummyResponse(
                        200,
                        {
                            "finance": {
                                "result": [
                                    {
                                        "quotes": [
                                            {
                                                "symbol": "NVDA",
                                                "quoteType": "EQUITY",
                                                "longName": "NVIDIA Corporation",
                                                "sector": "Technology",
                                                "industry": "Semiconductors",
                                                "marketCap": 3_200_000_000_000,
                                                "regularMarketChangePercent": -4.2,
                                                "regularMarketTime": today_ts,
                                            }
                                        ]
                                    }
                                ]
                            }
                        },
                    )
                return _DummyResponse(200, {"finance": {"result": [{"quotes": []}]}})

            if "/trending/US" in url:
                return _DummyResponse(
                    200,
                    {"finance": {"result": [{"quotes": [{"symbol": "MICRO"}]}]}},
                )

            if "/v8/finance/chart/" in url:
                chart_calls.append(url)
                if url.endswith("/QQQ"):
                    return _DummyResponse(
                        200,
                        _chart_payload(ts_all, base_closes + [base_closes[-1] * 0.985], base_vols + [40_000_000], "ETF"),
                    )
                if url.endswith("/SMH"):
                    return _DummyResponse(
                        200,
                        _chart_payload(ts_all, base_closes + [base_closes[-1] * 0.962], base_vols + [25_000_000], "ETF"),
                    )
                if url.endswith("/PHOTX"):
                    hb_closes = [100.0 * (1.04 if i % 2 == 0 else 0.96) for i in range(20)]
                    return _DummyResponse(
                        200,
                        _chart_payload(
                            ts_all,
                            hb_closes + [hb_closes[-1] * 1.058],
                            base_vols + [5_000_000],
                            reg_period={"start": reg_start, "end": reg_end},
                            reg_mkt_time=today_ts,
                        ),
                    )
                if url.endswith("/NVDA"):
                    return _DummyResponse(
                        200,
                        _chart_payload(ts_all, base_closes + [base_closes[-1] * 0.958], base_vols + [22_000_000]),
                    )
                if url.endswith("/MICRO"):
                    return _DummyResponse(200, _chart_payload(ts_all, [2.0] * 20 + [2.5], [100_000] * 20 + [400_000]))

            if "/v1/finance/search" in url and params.get("q") == "PHOTX":
                return _DummyResponse(
                    200,
                    {
                        "quotes": [
                            {
                                "symbol": "PHOTX",
                                "longname": "Photonix Optical Systems Inc.",
                                "sector": "Technology",
                                "industry": "Semiconductors",
                                "quoteType": "EQUITY",
                            }
                        ],
                        "news": [
                            {
                                "title": "Photonix ships 200G EML silicon photonics lasers for 1.6T optical transceivers",
                                "providerPublishTime": today_ts,
                            }
                        ],
                    },
                )
            return _DummyResponse(404)

    sigs, cats, st = collect_market_ticker_anomalies(
        FakeDynamicYahooSession(),  # type: ignore[arg-type]
        max_chart_checks=5,
        now_utc=now,
    )
    assert st.status == "ok"
    assert not any("BURGR" in u for u in chart_calls)
    assert len(sigs) == 1 and len(cats) == 1
    c = cats[0]
    assert c.ticker == "PHOTX"
    assert "vs SMH" in c.label
    assert c.rel_volume is not None and c.rel_volume >= 1.9
    assert "vol pace" in c.label
    assert "Photonix ships 200G EML silicon photonics lasers" in sigs[0].summary[:220]
    assert "Photonix ships 200G EML silicon photonics lasers" in sigs[0].match_text()
    assert "photonix optical" in c.entity_aliases or "photonix optical systems" in c.entity_aliases
    assert "silicon photonics" in c.domain_keywords
    assert sigs[0].platform == "market_anomaly"

    open_5m = datetime(2026, 12, 14, 14, 35, 0, tzinfo=timezone.utc)
    assert (
        _estimate_intraday_volume_fraction(
            {"currentTradingPeriod": {"regular": {"start": reg_start, "end": reg_end}}, "regularMarketTime": int(open_5m.timestamp())},
            int(open_5m.timestamp()),
            open_5m,
        )
        == 0.20
    )
    after_close = datetime(2026, 12, 14, 21, 30, 0, tzinfo=timezone.utc)
    assert (
        _estimate_intraday_volume_fraction(
            {"currentTradingPeriod": {"regular": {"start": reg_start, "end": reg_end}}, "regularMarketTime": int(after_close.timestamp())},
            int(after_close.timestamp()),
            after_close,
        )
        == 1.0
    )


def test_shrunk_ols_beta_suppresses_high_beta_macro_move_and_aligns_non_us_asia_dates() -> None:
    """1) Empirical-Bayes shrunk OLS beta suppresses a 2.2-beta stock moving -6.1% on a -3.0% benchmark day
    while preserving a true -10.5% idiosyncratic shock on the same beta.
    2) Non-US Asia symbols (`2330.TW`, `6857.T`) closing on Thu Dec 24 align to Wed Dec 23 US SMH close
    rather than silently turning off excess-return filtering."""
    now = datetime(2026, 12, 14, 22, 0, 0, tzinfo=timezone.utc)
    ts_21 = [int((now - timedelta(days=20 - i)).timestamp()) for i in range(21)]
    smh_rets = [1.8, -1.5, 2.2, -1.9, 1.4, -2.1, 1.7, -1.2, 2.5, -1.8, 1.6, -2.0, 1.3, -1.7, 2.1, -1.4, 1.9, -1.6, 1.5, -3.0]
    smh_closes = [100.0]
    for r in smh_rets:
        smh_closes.append(smh_closes[-1] * (1.0 + r / 100.0))

    # HIGHB tracks 2.2x benchmark every day; today drops -6.1% on -3.0% benchmark -> pure beta, NOT a shock
    hb_closes = [100.0]
    for r in smh_rets[:-1]:
        hb_closes.append(hb_closes[-1] * (1.0 + (2.2 * r) / 100.0))
    hb_closes.append(hb_closes[-1] * (1.0 - 0.061))

    # SHOCKB has the same 2.2x beta history, but drops -10.5% today -> genuine idiosyncratic shock
    sb_closes = list(hb_closes[:-1]) + [hb_closes[-2] * (1.0 - 0.105)]
    vols = [10_000_000] * 20 + [22_000_000]

    class BetaSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            if "/v8/finance/chart/QQQ" in url or "/v8/finance/chart/SMH" in url:
                return _DummyResponse(200, _chart_payload(ts_21, smh_closes, vols, "ETF"))
            if "/v8/finance/chart/HIGHB" in url:
                return _DummyResponse(200, _chart_payload(ts_21, hb_closes, vols))
            if "/v8/finance/chart/SHOCKB" in url:
                return _DummyResponse(200, _chart_payload(ts_21, sb_closes, vols))
            return _DummyResponse(200, {"quotes": [], "news": []})

    _, bcats, _ = collect_market_ticker_anomalies(
        BetaSession(),  # type: ignore[arg-type]
        tickers=["HIGHB", "SHOCKB"],
        discover_market_wide=False,
        now_utc=now,
    )
    assert [c.ticker for c in bcats] == ["SHOCKB"]
    assert "β=" in bcats[0].label and "β=" in bcats[0].summary

    # Non-US Asia session (Thu Dec 24 05:30 UTC) vs prior US SMH close (Wed Dec 23 21:00 UTC)
    asia_now = datetime(2026, 12, 24, 9, 30, 0, tzinfo=timezone.utc)
    us_ts = [int((datetime(2026, 12, 23, 21, 0, 0, tzinfo=timezone.utc) - timedelta(days=19 - i)).timestamp()) for i in range(20)]
    us_closes = [100.0]
    for i in range(18):
        us_closes.append(us_closes[-1] * (1.008 if i % 2 == 0 else 0.992))
    us_closes.append(us_closes[-1] * 0.962)  # SMH -3.8% on Wed Dec 23

    tw_ts = [int((datetime(2026, 12, 24, 5, 30, 0, tzinfo=timezone.utc) - timedelta(days=19 - i)).timestamp()) for i in range(20)]
    tw_macro = list(us_closes[:-1]) + [us_closes[-2] * 0.960]  # -4.0% mirroring SMH -3.8% -> suppressed
    jp_shock = list(us_closes[:-1]) + [us_closes[-2] * 1.045]  # +4.5% vs SMH -3.8% -> +8.3% excess -> fires

    class AsiaAlignSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            if "/chart/QQQ" in url or "/chart/SMH" in url:
                return _DummyResponse(200, _chart_payload(us_ts, us_closes, [10_000_000] * 20, "ETF"))
            if "/chart/2330.TW" in url:
                return _DummyResponse(200, _chart_payload(tw_ts, tw_macro, [10_000_000] * 19 + [25_000_000]))
            if "/chart/6857.T" in url:
                return _DummyResponse(200, _chart_payload(tw_ts, jp_shock, [10_000_000] * 19 + [25_000_000]))
            return _DummyResponse(200, {"quotes": [], "news": []})

    _, acats, _ = collect_market_ticker_anomalies(
        AsiaAlignSession(),  # type: ignore[arg-type]
        tickers=["2330.TW", "6857.T"],
        discover_market_wide=False,
        now_utc=asia_now,
    )
    assert [c.ticker for c in acats] == ["6857.T"]
    assert "vs SMH" in acats[0].label


def test_screener_403_auth_block_still_merges_fallback_bellwethers_alongside_trending() -> None:
    """When Yahoo screener/predefined/saved returns HTTP 401/403 while trending/US still returns
    retail tickers, FALLBACK_BELLWETHER_TICKERS MUST still merge so bellwether coverage isn't lost."""
    now = datetime(2026, 12, 14, 22, 0, 0, tzinfo=timezone.utc)
    base_ts = [int((now - timedelta(days=22 - i)).timestamp()) for i in range(20)]
    ts_all = base_ts + [int((now - timedelta(hours=1)).timestamp())]
    base_closes = [100.0 + (0.5 if i % 2 == 0 else -0.4) for i in range(20)]
    base_vols = [10_000_000] * 20
    chart_calls: list[str] = []

    class AuthBlockedScreenerSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            if "/screener/predefined/saved" in url:
                return _DummyResponse(403, text="Forbidden - crumb required")
            if "/trending/US" in url:
                return _DummyResponse(
                    200,
                    {"finance": {"result": [{"quotes": [{"symbol": "MEME1"}, {"symbol": "MEME2"}]}]}},
                )
            if "/v8/finance/chart/" in url:
                chart_calls.append(url)
                if url.endswith("/QQQ") or url.endswith("/SMH"):
                    return _DummyResponse(200, _chart_payload(ts_all, base_closes + [base_closes[-1]], base_vols + [10_000_000], "ETF"))
                if url.endswith("/ASML"):
                    return _DummyResponse(200, _chart_payload(ts_all, base_closes + [base_closes[-1] * 0.93], base_vols + [28_000_000]))
                return _DummyResponse(200, _chart_payload(ts_all, base_closes + [base_closes[-1] * 1.005], base_vols + [10_000_000]))
            if "/v1/finance/search" in url:
                return _DummyResponse(
                    200,
                    {
                        "quotes": [{"symbol": "ASML", "longname": "ASML Holding N.V.", "sector": "Technology", "industry": "Semiconductor Equipment & Materials", "quoteType": "EQUITY"}],
                        "news": [],
                    },
                )
            return _DummyResponse(404)

    sigs, cats, st = collect_market_ticker_anomalies(
        AuthBlockedScreenerSession(),  # type: ignore[arg-type]
        max_chart_checks=20,
        now_utc=now,
    )
    assert st.status == "ok"
    assert any(u.endswith("/ASML") for u in chart_calls)
    assert len(sigs) == 1 and len(cats) == 1
    assert cats[0].ticker == "ASML"


def test_weekend_stale_benchmark_short_circuits_in_one_call_before_screeners() -> None:
    """When QQQ's latest bar is >36h old (weekend/holiday) and no non-US tickers are pinned,
    short-circuit immediately in 1 HTTP call without polling screeners, trending/US, SMH, or US stocks."""
    now = datetime(2026, 12, 13, 15, 0, 0, tzinfo=timezone.utc)
    old_ts = [int((now - timedelta(days=23 - i)).timestamp()) for i in range(20)] + [
        int((now - timedelta(hours=48)).timestamp())
    ]
    closes = [100.0] * 20 + [108.0]
    vols = [10_000_000] * 21
    called_urls: list[str] = []

    class WeekendYahooSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            called_urls.append(url)
            if "/chart/QQQ" in url:
                return _DummyResponse(200, _chart_payload(old_ts, closes, vols, "ETF"))
            raise AssertionError(f"Should not call {url} after QQQ is detected stale!")

    sigs, cats, st = collect_market_ticker_anomalies(WeekendYahooSession(), now_utc=now)  # type: ignore[arg-type]
    assert st.status == "ok"
    assert sigs == [] and cats == []
    assert "market_closed_stale_benchmark" in st.detail
    assert len(called_urls) == 1 and called_urls[0].endswith("/QQQ")


def test_dynamic_aliases_block_short_ambiguous_tokens_and_dedicated_catalyst_llm_prompt() -> None:
    """Verify safe alias derivation (never emitting 'ai', 'on', 'block', 'arm'), defense-in-depth
    entity matching, cache-stable embedding strings, 72h equity lookback, and dedicated LLM prompt."""
    _, arm_aliases, _ = _derive_dynamic_company_aliases(
        "ARM", "Arm Holdings plc", "Semiconductors", ["Arm Neoverse V3 server CPU wins hyperscaler deal"]
    )
    assert "arm" not in arm_aliases
    assert "arm holdings" in arm_aliases

    for sym, raw_name in [("AI", ""), ("ON", ""), ("SQ", "Block"), ("XYZ", "Block, Inc.")]:
        _, bad_aliases, _ = _derive_dynamic_company_aliases(sym, raw_name)
        assert bad_aliases == []

    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    fresh_10h = (now - timedelta(hours=10)).isoformat()
    stale_100h = (now - timedelta(hours=100)).isoformat()

    bad_cat = MarketCatalyst(
        catalyst_id="cat_ai",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$AI (AI) surges +8.0%",
        url="https://finance.yahoo.com/quote/AI?anomaly=20261214",
        observed_at_utc=now.isoformat(),
        ticker="AI",
        company_name="AI",
        entity_aliases=["ai", "on", "block"],
    )
    prose_item = BotDBItem(
        "ai_hardware", 99, "ai_hardware:99", "https://example.com/prose-ai",
        "AI accelerator running on block-sparse attention",
        "Tech", "rss", fresh_10h, "AI", "memory", "AI block", 9.0, "Notes.", "Thesis.", "", fresh_10h,
    )
    assert _match_catalyst_entities_in_item(bad_cat, prose_item)[0] == []

    cat1 = MarketCatalyst(
        catalyst_id="cat_photx",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$PHOTX (Photonix Optical Systems Inc.) surges +11.4% (+15.2% vs SMH, z=+4.1σ, 2.9x vol)",
        url="https://finance.yahoo.com/quote/PHOTX?anomaly=20261214",
        observed_at_utc=now.isoformat(),
        ticker="PHOTX",
        company_name="Photonix Optical Systems Inc.",
        entity_aliases=["photonix optical", "photonix optical systems"],
        domain_keywords=["silicon photonics", "optical transceiver"],
        pct_change=11.4,
        return_z_score=4.1,
        rel_volume=2.9,
        catalyst_strength=92.0,
        summary="Photonix ships 200G EML silicon photonics lasers — $PHOTX (Photonix Optical Systems Inc.): +11.40% move.",
    )
    cat2 = MarketCatalyst(
        **{
            **cat1.to_dict(),
            "label": "$PHOTX (Photonix Optical Systems Inc.) surges +12.9% (+16.7% vs SMH, z=+4.6σ, 3.3x vol)",
            "summary": "Photonix ships 200G EML silicon photonics lasers — $PHOTX (Photonix Optical Systems Inc.): +12.90% move.",
        }
    )
    assert _catalyst_embedding_text(cat1) == _catalyst_embedding_text(cat2)
    assert "11.4%" not in _catalyst_embedding_text(cat1)

    items = [
        BotDBItem(
            "ai_hardware", 1, "ai_hardware:1", "https://semiengineering.com/photonix-200g-eml",
            "Photonix Optical Breaks 200G EML Laser Yield Bottleneck for 1.6T Transceivers",
            "Semiconductor Engineering", "specialist_rss", fresh_10h, "Optical Interconnects",
            "200G InP EML laser yield", "Photonix Optical 200G EML", 9.4,
            "Unlocks 1.6T AI cluster optics.", "Thesis.", "", fresh_10h,
        ),
        BotDBItem(
            "ai_hardware", 2, "ai_hardware:2", "https://semiengineering.com/photonix-old",
            "Photonix Optical Historical Packaging Background Survey",
            "Semiconductor Engineering", "specialist_rss", stale_100h, "Optical Interconnects",
            "Old survey", "Photonix Optical", 9.0, "Background.", "Thesis.", "", stale_100h,
        ),
    ]

    captured_prompts: list[str] = []

    class CatalystLLMVerifier:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            captured_prompts.append(json["messages"][1]["content"])
            return _DummyResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"is_true_catalyst_context": true, "match_type": "direct", "rationale": "200G EML breakthrough directly explains valuation surge."}'
                            }
                        }
                    ]
                },
            )

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=CatalystLLMVerifier(),  # type: ignore[arg-type]
        max_retries=1,
    )
    matches = retrieve_catalyst_db_context(
        catalysts=[cat1],
        db_items=items,
        llm_client=llm,
        lookback_hours=168,
        ticker_lookback_hours=72,
        now_utc=now,
    )
    assert [m["db_item_id"] for m in matches] == [1]
    assert matches[0]["llm_verified"] is True
    assert "+15.2% vs SMH" in matches[0]["catalyst_metric"]
    assert len(captured_prompts) == 1
    assert "Photonix ships 200G EML silicon photonics lasers" in captured_prompts[0]
    assert "is_true_catalyst_context" in captured_prompts[0]


def test_polymarket_events_tag_queries_theta_decay_and_non_binary_outcome_labels() -> None:
    """Verify Gamma `/events` + tag lanes bypass sports pagination bloat, skip closed sub-markets
    and near-settled deadline theta decay (0.10->0.001, 0.91->0.999) while keeping genuine >=35pp
    resolution surprises, and explicitly label non-binary head-to-head contracts with outcomes[0]."""
    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    seen_calls: list[tuple[str, dict[str, Any]]] = []

    class SportsFloodEventsSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> _DummyResponse:
            p = dict(params or {})
            seen_calls.append((url, p))
            tag = p.get("tag_slug")
            offset = int(p.get("offset") or 0)
            if tag == "ai" and offset == 0:
                return _DummyResponse(
                    200,
                    [
                        {
                            "id": "ev_ai_1",
                            "slug": "best-ai-model-2027",
                            "title": "Top Frontier AI Model Releases 2027",
                            "description": "Resolves based on verified open-weight or API frontier launches.",
                            "volume24hr": 120000.0,
                            "tags": [{"slug": "ai"}, {"slug": "tech"}],
                            "markets": [
                                {
                                    "id": "m_closed",
                                    "question": "Will DeepSeek release DeepSeek V4.2 before Nov 2026?",
                                    "slug": "deepseek-v42-nov-2026",
                                    "closed": True,
                                    "active": True,
                                    "outcomePrices": '["0.0", "1.0"]',
                                    "oneDayPriceChange": -0.50,
                                    "volume24hr": 90000.0,
                                },
                                {
                                    "id": "m_theta_low",
                                    "question": "Will OpenAI release GPT-6 before Dec 14?",
                                    "slug": "openai-gpt6-theta-low",
                                    "closed": False,
                                    "active": True,
                                    "outcomePrices": '["0.001", "0.999"]',
                                    "oneDayPriceChange": -0.099,
                                    "volume24hr": 50000.0,
                                },
                                {
                                    "id": "m_theta_hi",
                                    "question": "Will NVIDIA lead AI GPU share in 2026?",
                                    "slug": "nvidia-share-theta-hi",
                                    "closed": False,
                                    "active": True,
                                    "outcomePrices": '["0.999", "0.001"]',
                                    "oneDayPriceChange": 0.089,
                                    "volume24hr": 70000.0,
                                },
                                {
                                    "id": "m_open",
                                    "question": "Will DeepSeek release DeepSeek V4.2 open weights before Jan 2027?",
                                    "slug": "deepseek-v42-jan-2027",
                                    "closed": False,
                                    "active": True,
                                    "outcomePrices": '["0.74", "0.26"]',
                                    "oneDayPriceChange": 0.18,
                                    "volume24hr": 38000.0,
                                },
                                {
                                    "id": "m_h2h",
                                    "question": "Which AI lab tops Chatbot Arena in Jan 2027?",
                                    "slug": "chatbot-arena-openai-vs-google",
                                    "closed": False,
                                    "active": True,
                                    "outcomes": '["OpenAI", "Google"]',
                                    "outcomePrices": '["0.68", "0.32"]',
                                    "oneDayPriceChange": 0.14,
                                    "volume24hr": 52000.0,
                                },
                                {
                                    "id": "m_surprise",
                                    "question": "Will Anthropic ship Claude 5 before Jan 2027?",
                                    "slug": "claude5-surprise-launch",
                                    "closed": False,
                                    "active": True,
                                    "outcomePrices": '["0.99", "0.01"]',
                                    "oneDayPriceChange": 0.69,  # Genuine +69pp surprise announcement
                                    "volume24hr": 95000.0,
                                },
                            ],
                        }
                    ],
                )
            if tag == "tech" and offset == 0:
                return _DummyResponse(
                    200,
                    [
                        {
                            "id": "ev_chip_1",
                            "slug": "us-asml-euv-export-curbs",
                            "title": "Will the US tighten ASML EUV lithography export curbs?",
                            "description": "Resolves Yes if BIS publishes new High-NA EUV semiconductor export controls.",
                            "volume24hr": 45000.0,
                            "tags": [{"slug": "tech"}],
                            "markets": [
                                {
                                    "id": "m_asml",
                                    "question": "Will US tighten ASML EUV export controls before Q2 2027?",
                                    "slug": "us-asml-euv-export-curbs",
                                    "closed": False,
                                    "active": True,
                                    "outcomePrices": '["0.61", "0.39"]',
                                    "oneDayPriceChange": 0.14,
                                    "volume24hr": 45000.0,
                                }
                            ],
                        }
                    ],
                )
            if tag == "science":
                return _DummyResponse(200, [])
            if tag is None:
                games = [
                    {
                        "id": f"ev_nba_{offset}_{i}",
                        "slug": f"nba-game-{offset}-{i}",
                        "title": f"NBA Game {offset}-{i} Spread & Totals",
                        "volume24hr": 500000.0,
                        "tags": [{"slug": "sports"}, {"slug": "nba"}],
                        "markets": [
                            {
                                "id": f"m_nba_{offset}_{i}",
                                "question": f"Will AI-powered analytics pick NBA Game {i}?",
                                "slug": f"nba-{offset}-{i}",
                                "outcomePrices": '["0.50", "0.50"]',
                                "oneDayPriceChange": 0.25,
                                "volume24hr": 500000.0,
                            }
                        ],
                    }
                    for i in range(50)
                ]
                return _DummyResponse(200, games)
            return _DummyResponse(200, [])

    sigs, cats, st = collect_polymarket_shocks(SportsFloodEventsSession(), now_utc=now)  # type: ignore[arg-type]
    assert st.status == "ok"
    assert all(u.endswith("/events") for u, _ in seen_calls)
    tags_called = [p.get("tag_slug") for _, p in seen_calls]
    assert "tech" in tags_called and "ai" in tags_called and "science" in tags_called and None in tags_called
    assert len(sigs) == 4 and len(cats) == 4
    urls = [c.url for c in cats]
    assert not any("nov-2026" in u for u in urls)
    assert not any("theta-low" in u or "theta-hi" in u for u in urls)
    assert any("claude5-surprise-launch" in u for u in urls)
    assert any("deepseek-v42-jan-2027" in u for u in urls)
    assert any("us-asml-euv-export-curbs" in u for u in urls)

    h2h_cat = next(c for c in cats if "chatbot-arena-openai-vs-google" in c.url)
    assert "OpenAI 68%" in h2h_cat.label
    assert _format_catalyst_metric(h2h_cat) == "OpenAI 68%, +14pp/24h"
    assert "openai" in h2h_cat.entity_aliases

    ds_sig = next(s for s in sigs if "DeepSeek" in s.title)
    assert "Resolves based on verified open-weight" in ds_sig.summary[:220]


def test_polymarket_shocks_keeps_tech_repricing_multi_outcome_submarkets_and_excludes_noise() -> None:
    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)

    class FakePolySession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> _DummyResponse:
            return _DummyResponse(
                200,
                [
                    {
                        "id": "m1",
                        "question": "Will DeepSeek release DeepSeek V4.2 open weights before January 2027?",
                        "slug": "deepseek-v42-before-jan-2027",
                        "events": [{"slug": "best-ai-model-2027"}],
                        "description": "Resolves Yes if DeepSeek publishes FP8 MoE open weights on Hugging Face.",
                        "outcomePrices": '["0.72", "0.28"]',
                        "oneDayPriceChange": 0.19,
                        "volume24hr": 85000.0,
                    },
                    {
                        "id": "m2",
                        "question": "Will Anthropic release Claude 5 before January 2027?",
                        "slug": "anthropic-claude-5-before-jan-2027",
                        "events": [{"slug": "best-ai-model-2027"}],
                        "description": "Resolves Yes if Anthropic releases Claude 5.",
                        "outcomePrices": '["0.58", "0.42"]',
                        "oneDayPriceChange": 0.14,
                        "volume24hr": 62000.0,
                    },
                    {
                        "id": "m3",
                        "question": "Will Bitcoin reach $150,000 before January 2027?",
                        "slug": "btc-150k",
                        "outcomePrices": '["0.45", "0.55"]',
                        "oneDayPriceChange": 0.22,
                        "volume24hr": 500000.0,
                    },
                    {
                        "id": "m4",
                        "question": "Will OpenAI release GPT-6 in Q1 2027?",
                        "slug": "openai-gpt6-q1",
                        "outcomePrices": ["0.31", "0.69"],
                        "oneDayPriceChange": 0.02,
                        "volume24hr": 120000.0,
                    },
                    {
                        "id": "m5",
                        "question": "Will NVIDIA ship Rubin GPU before July 2027?",
                        "slug": "nvidia-rubin-low-vol",
                        "outcomePrices": '["0.60", "0.40"]',
                        "oneDayPriceChange": 0.15,
                        "volume24hr": 2000.0,
                    },
                    {
                        "id": "m6",
                        "question": "Will AI token launch above $5B?",
                        "slug": "ai-token-airdrop",
                        "description": "Resolves based on FDV after token airdrop.",
                        "outcomePrices": '["0.50", "0.50"]',
                        "oneDayPriceChange": 0.20,
                        "volume24hr": 90000.0,
                    },
                ],
            )

    sigs, cats, st = collect_polymarket_shocks(FakePolySession(), now_utc=now)  # type: ignore[arg-type]
    assert st.status == "ok"
    assert len(sigs) == 2 and len(cats) == 2
    assert all(c.platform == "polymarket" for c in cats)
    assert all(s.age_hours == 24.0 for s in sigs)
    assert "FP8 MoE open weights on Hugging Face" in sigs[0].summary[:220]
    assert "FP8 MoE open weights on Hugging Face" in sigs[0].match_text()
    labels = [c.label for c in cats]
    assert any("DeepSeek" in lbl for lbl in labels)
    assert any("Anthropic" in lbl for lbl in labels)
    assert cats[0].prob_now == 0.72
    assert cats[0].prob_delta_24h == 0.19
    assert "deepseek" in cats[0].entity_aliases


def test_entity_catalyst_reverse_retrieval_respects_context_guards_exclusions_cooldown_and_llm_gate(tmp_path) -> None:
    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    fresh_6h = (now - timedelta(hours=6)).isoformat()

    catalysts = [
        MarketCatalyst(
            catalyst_id="cat_asml",
            catalyst_type="ticker_anomaly",
            platform="market_anomaly",
            label="$ASML (ASML) drops -6.2% (z=-3.1σ, 2.8x vol)",
            url="https://finance.yahoo.com/quote/ASML?anomaly=20261214",
            observed_at_utc=now.isoformat(),
            ticker="ASML",
            company_name="ASML",
            entity_aliases=["asml", "high-na", "euv"],
            domain_keywords=["lithography", "pellicle"],
            pct_change=-6.2,
            return_z_score=-3.1,
            rel_volume=2.8,
            catalyst_strength=88.0,
            summary="ASML drops -6.2% on 2.8x volume.",
        ),
        MarketCatalyst(
            catalyst_id="cat_arm",
            catalyst_type="ticker_anomaly",
            platform="market_anomaly",
            label="$ARM (Arm Holdings) drops -5.4% (z=-2.5σ, 2.2x vol)",
            url="https://finance.yahoo.com/quote/ARM?anomaly=20261214",
            observed_at_utc=now.isoformat(),
            ticker="ARM",
            company_name="Arm Holdings",
            entity_aliases=["arm holdings", "arm neoverse", "arm64"],
            domain_keywords=["cpu", "silicon"],
            pct_change=-5.4,
            return_z_score=-2.5,
            rel_volume=2.2,
            catalyst_strength=80.0,
            summary="ARM drops -5.4%.",
        ),
        MarketCatalyst(
            catalyst_id="cat_poly_ds",
            catalyst_type="polymarket_shock",
            platform="polymarket",
            label="Polymarket (72%, +19pp/24h, $85k vol): Will DeepSeek release V4.2?",
            url="https://polymarket.com/event/deepseek-v42",
            observed_at_utc=now.isoformat(),
            entity_aliases=["deepseek"],
            domain_keywords=["deepseek", "v4.2", "open", "weights"],
            prob_now=0.72,
            prob_delta_24h=0.19,
            volume_24h_usd=85000.0,
            catalyst_strength=85.0,
            summary="DeepSeek V4.2 Polymarket odds surged +19pp.",
        ),
    ]

    db_items = [
        BotDBItem(
            "ai_hardware", 1, "ai_hardware:1", "https://semiengineering.com/asml-high-na-pellicle",
            "ASML High-NA EUV Pellicle Transmission Drops 14% at 0.55 NA",
            "Semiconductor Engineering", "specialist_rss", fresh_6h, "Lithography",
            "High-NA EUV pellicle transmission", "ASML EXE:5000 High-NA EUV",
            9.4, "Caps 1.4nm foundry wafer throughput.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "frontier_deeptech", 2, "frontier_deeptech:2", "https://arxiv.org/abs/2612.99001",
            "Bimanual Robotic Arm Manipulation With Meta-Learning Policy",
            "arXiv / cs.RO", "research", fresh_6h, "Robotics",
            "Robotic arm dexterity", "Bimanual robotic arm",
            9.2, "Improves humanoid grasping.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_software_stack", 3, "ai_software_stack:3", "https://github.com/deepseek-ai/DeepSeek-V4",
            "DeepSeek V4.2 Open-Weight Sparse MoE Architecture Benchmarks",
            "GitHub", "rss", fresh_6h, "Models",
            "Sparse MoE FP8 decode efficiency", "DeepSeek V4.2",
            9.3, "Cuts decode cost 40%.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_hardware", 4, "ai_hardware:4", "https://already-in-track2a.example.com/asml-dup",
            "ASML High-NA EUV Already Matched In Track 2A",
            "TrendForce", "specialist_rss", fresh_6h, "Lithography",
            "High-NA EUV", "ASML High-NA", 9.5, "Already surfaced.", "Thesis.", "", fresh_6h,
        ),
    ]

    store = StateStore(str(tmp_path / "cat_cd.db"))
    matches = retrieve_catalyst_db_context(
        catalysts=catalysts,
        db_items=db_items,
        exclude_urls={"https://already-in-track2a.example.com/asml-dup"},
        state_store=store,
        cooldown_hours=36,
        now_utc=now,
    )
    ids = {m["db_item_id"] for m in matches}
    assert ids == {1, 3}
    assert 2 not in ids
    assert 4 not in ids

    repeat_matches = retrieve_catalyst_db_context(
        catalysts=catalysts,
        db_items=db_items,
        exclude_urls={"https://already-in-track2a.example.com/asml-dup"},
        state_store=store,
        cooldown_hours=36,
        now_utc=now + timedelta(minutes=30),
    )
    assert repeat_matches == []

    class RejectDeepSeekSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompt = json["messages"][1]["content"]
            accept = "asml" in prompt.lower()
            return _DummyResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"is_true_catalyst_context": true, "match_type": "direct", "rationale": "Direct ASML link."}'
                                    if accept
                                    else '{"is_true_catalyst_context": false, "match_type": "none", "rationale": "Unrelated."}'
                                )
                            }
                        }
                    ]
                },
            )

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=RejectDeepSeekSession(),  # type: ignore[arg-type]
        max_retries=1,
    )
    llm_matches = retrieve_catalyst_db_context(
        catalysts=catalysts,
        db_items=db_items,
        exclude_urls={"https://already-in-track2a.example.com/asml-dup"},
        llm_client=llm,
        now_utc=now,
    )
    assert [m["db_item_id"] for m in llm_matches] == [1]
    assert llm_matches[0]["llm_verified"] is True


def test_specialist_convergence_detects_independent_multi_venue_waves_and_rejects_echoes(tmp_path) -> None:
    now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    fresh_6h = (now - timedelta(hours=6)).isoformat()

    blog_with_gh_src = BotDBItem(
        "ai_software_stack", 99, "ai_software_stack:99",
        "https://blog.example.com/posts/fp4-kernel",
        "FP4 Kernel Post", "GitHub Blog Syndication", "rss", fresh_6h,
        "Kernels", "FP4", "FP4", 8.5, "Notes.", "Thesis.", "", fresh_6h,
    )
    assert _publisher_family_key(blog_with_gh_src) == "blog.example.com"

    items = [
        BotDBItem(
            "ai_hardware", 10, "ai_hardware:10", "https://semiengineering.com/hbm4-hybrid-bonding-yield",
            "HBM4 16-Hi Hybrid Bonding Micro-Bump Warpage Cuts Yield 22%",
            "Semiconductor Engineering", "specialist_rss", fresh_6h, "Memory",
            "HBM4 16-Hi hybrid bonding warpage yield ceiling", "HBM4 16-Hi hybrid bonding",
            9.5, "Caps 2027 HBM4 memory stack output.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_software_stack", 11, "ai_software_stack:11", "https://trendforce.com/hbm4-hybrid-bonding-warpage",
            "HBM4 16-Hi Hybrid Bonding Warpage Yield Constraints Delay Accelerator Memory Supply",
            "TrendForce", "specialist_rss", fresh_6h, "Memory Supply",
            "HBM4 16-Hi hybrid bonding warpage yield ceiling", "HBM4 16-Hi hybrid bonding",
            9.1, "Tightens AI GPU HBM4 memory bandwidth availability.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_hardware", 20, "ai_hardware:20", "https://arxiv.org/abs/2612.55555",
            "Cryogenic Superconducting Josephson Junction Flux Noise Study",
            "arXiv / quant-ph", "research", fresh_6h, "Quantum",
            "Flux noise coherence", "Josephson junction", 9.0, "Coherence limit.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "frontier_deeptech", 21, "frontier_deeptech:21", "https://arxiv.org/pdf/2612.55555",
            "Cryogenic Superconducting Josephson Junction Flux Noise Study",
            "arXiv / cond-mat", "research", fresh_6h, "Quantum",
            "Flux noise coherence", "Josephson junction", 8.9, "Coherence limit.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_hardware", 30, "ai_hardware:30", "https://www.digitimes.com/news/a20261214VL001/glass-a.html",
            "TGV Glass Core Substrate Cracking Analysis Part 1",
            "DIGITIMES", "specialist_rss", fresh_6h, "Packaging",
            "TGV glass substrate cracking", "TGV glass substrate", 8.8, "Yield risk.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "ai_hardware", 31, "ai_hardware:31", "https://www.digitimes.com/news/a20261214VL002/glass-b.html",
            "TGV Glass Core Substrate Cracking Supply Update Part 2",
            "DIGITIMES", "specialist_rss", fresh_6h, "Packaging",
            "TGV glass substrate cracking", "TGV glass substrate", 8.7, "Supply delay.", "Thesis.", "", fresh_6h,
        ),
    ]

    store = StateStore(str(tmp_path / "conv_cd.db"))
    clusters = detect_specialist_convergence(
        db_items=items,
        external_trends=[],
        embedding_engine=None,
        state_store=store,
        cooldown_hours=48,
        now_utc=now,
    )
    assert len(clusters) == 1
    c0 = clusters[0]
    assert c0["independent_publishers"] == 2
    assert c0["item_count"] == 2
    assert set(c0["publishers"]) == {"semiengineering.com", "trendforce.com"}
    assert set(c0["bots"]) == {"ai_hardware", "ai_software_stack"}
    assert c0["already_in_output1"] is False
    assert c0["convergence_score"] >= 60.0

    repeat = detect_specialist_convergence(
        db_items=items,
        external_trends=[],
        embedding_engine=None,
        state_store=store,
        cooldown_hours=48,
        now_utc=now + timedelta(minutes=30),
    )
    assert repeat == []

    ext_paraphrased_url = ExternalTrendCluster(
        cluster_id="ext_hbm4_url",
        label="Completely different headline discussing memory stacks",
        signals=[
            ExternalSignal(
                "hn_hbm4", "hacker_news", "HN", "https://semiengineering.com/hbm4-hybrid-bonding-yield",
                "Completely different headline discussing memory stacks", "Memory stack debate",
                fresh_6h, now.isoformat(), score=220.0, comments=80.0, age_hours=3.0,
            )
        ],
        platforms=["hacker_news"],
        trend_score=84.0,
        top_terms=["memory", "stack"],
    )
    confirmed = detect_specialist_convergence(
        db_items=items,
        external_trends=[ext_paraphrased_url],
        embedding_engine=None,
        now_utc=now,
    )
    assert len(confirmed) == 1
    assert confirmed[0]["already_in_output1"] is True


def test_phase2_end_to_end_pipeline_zero_circular_leakage_and_telegram_rendering(tmp_path) -> None:
    """When Output 1 is empty, Specialist Convergence (2C) and Catalyst Context still surface
    cleanly without ever leaking DB records into Output 1 or Track 2A."""
    now = datetime.now(timezone.utc)
    fresh_4h = (now - timedelta(hours=4)).isoformat()

    def _mk_db(path: str, rows: list[tuple[Any, ...]]) -> None:
        conn = sqlite3.connect(path)
        conn.execute(
            """
            CREATE TABLE items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE, title TEXT, source TEXT, source_type TEXT,
                published_at TEXT, category TEXT, hardware_domain TEXT,
                bottleneck_addressed TEXT, specific_tech TEXT, relevance_score REAL,
                why_it_matters TEXT, ai_revolution_thesis TEXT, raw_summary TEXT, created_at TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO items (
                url, title, source, source_type, published_at, category, hardware_domain,
                bottleneck_addressed, specific_tech, relevance_score, why_it_matters,
                ai_revolution_thesis, raw_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        conn.close()

    hw_db = str(tmp_path / "hw.db")
    dt_db = str(tmp_path / "dt.db")
    _mk_db(
        hw_db,
        [
            (
                "https://semiengineering.com/asml-high-na-pellicle-2026",
                "ASML High-NA EUV Pellicle Transmission Drops 14% at 0.55 NA Pitch",
                "Semiconductor Engineering", "specialist_rss", fresh_4h, "lithography", "Lithography",
                "High-NA EUV pellicle transmission loss", "ASML High-NA EUV pellicle", 9.5,
                "Limits 1.4nm wafer throughput.", "Thesis.", "Summary.", fresh_4h,
            )
        ],
    )
    _mk_db(
        dt_db,
        [
            (
                "https://trendforce.com/asml-high-na-pellicle-yield",
                "ASML High-NA EUV Pellicle Transmission Loss Pressures 0.55 NA Foundry Yields",
                "TrendForce", "specialist_rss", fresh_4h, "lithography", "Lithography",
                "High-NA EUV pellicle transmission loss", "ASML High-NA EUV pellicle", 9.1,
                "Slows High-NA foundry deployment.", "Thesis.", "Summary.", fresh_4h,
            )
        ],
    )

    asml_cat = MarketCatalyst(
        catalyst_id="cat_asml_e2e",
        catalyst_type="ticker_anomaly",
        platform="market_anomaly",
        label="$ASML (ASML) drops -6.2% (z=-3.1σ, 2.8x vol)",
        url="https://finance.yahoo.com/quote/ASML?anomaly=20261214",
        observed_at_utc=now.isoformat(),
        ticker="ASML",
        company_name="ASML",
        entity_aliases=["asml", "high-na", "euv"],
        domain_keywords=["lithography", "pellicle"],
        pct_change=-6.2,
        return_z_score=-3.1,
        rel_volume=2.8,
        catalyst_strength=88.0,
        summary="ASML drops -6.2% on 2.8x volume.",
    )

    payload, md = run_pipeline(
        db_configs=[SourceDBConfig("ai_hardware", hw_db), SourceDBConfig("frontier_deeptech", dt_db)],
        state_db_path=str(tmp_path / "state.db"),
        output_json_path=str(tmp_path / "report.json"),
        dashboard_md_path=str(tmp_path / "dash.md"),
        llm_client=DualLLMClient(provider="none"),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        external_signals_override=[],
        market_catalysts_override=[asml_cat],
        trigger_reason="test_phase2",
    )

    assert payload["output_1_external_trends"] == []
    out2 = payload["output_2_database_viral_matches"]
    assert out2["has_viral_db_matches"] == "NO"
    assert out2["matched_count"] == 0

    assert out2["catalyst_context_count"] >= 1
    assert out2["specialist_convergence_count"] == 1
    assert "Output 2A-Catalyst" in md
    assert "Output 2C: Independent Specialist Convergence Radar" in md

    html_msg = format_telegram_report_html(payload, trigger_reason="test_phase2")
    assert "MARKET / POLYMARKET CATALYST CONTEXT" in html_msg
    assert "PART 2C: SPECIALIST CONVERGENCE" in html_msg
    assert "EARLY" in html_msg
