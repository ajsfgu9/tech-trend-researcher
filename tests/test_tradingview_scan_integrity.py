"""Regression tests for the global TradingView scan, run against a fake that evaluates each request.

The fake applies the request's `filter`, `sort`, `range` and `columns` as TradingView does, so these
tests notice when the scanner asks for the wrong rows. Its field behaviour was checked against the
live service in December 2026: `time` is when a session opened, KOSDAQ stocks are filed under `KRX`,
US-listed ADRs are typed `dr`, London market caps are in pounds, and Alibaba or BYD are not
`is_primary` in Hong Kong.
"""

from __future__ import annotations

import json as jsonlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pytest

from src.market_catalysts import collect_market_ticker_anomalies

UTC = timezone.utc
ASIA_OPEN = datetime(2026, 12, 22, 4, 0, tzinfo=UTC)  # Tue: Tokyo/Seoul 13:00, Taipei/HK 12:00
EUROPE_OPEN = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)  # Tue: Amsterdam/Berlin 11:00, London 10:00
EU_US_OVERLAP = datetime(2026, 12, 22, 15, 30, tzinfo=UTC)  # Tue: NY 10:30, Amsterdam/Berlin 16:30, London 15:30
US_ONLY_OPEN = datetime(2026, 12, 22, 18, 30, tzinfo=UTC)  # Tue: NY 13:30 (EU & Asia closed)

_OPEN_UTC = {
    "america": (14, 30),
    "taiwan": (1, 0),
    "japan": (0, 0),
    "korea": (0, 0),
    "hongkong": (1, 30),
    "netherlands": (8, 0),
    "germany": (8, 0),
    "uk": (8, 0),
}
_CHRISTMAS = datetime(2026, 12, 25, tzinfo=UTC).date()


def _session_opens(region: str, now: datetime) -> list[datetime]:
    """The market's last two session opens, newest first."""
    hour, minute = _OPEN_UTC[region]
    day = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    opens: list[datetime] = []
    while len(opens) < 2:
        if day <= now and day.weekday() < 5 and day.date() != _CHRISTMAS:
            opens.append(day)
        day -= timedelta(days=1)
    return opens


def _stock(name: str, exchange: str, change: float, **fields: Any) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"{name} Chip Works",
        "exchange": exchange,
        "type": "stock",
        "close": 120.0,
        "change": change,
        "volume": 90_000_000,
        "relative_volume_10d_calc": 1.8,
        "Volatility.D": 3.0,
        "Volatility.M": 2.8,
        "beta_1_year": 1.0,
        "market_cap_basic": 60e9,
        "sector": "Electronic Technology",
        "industry": "Semiconductors",
        "update_mode": "delayed",
        "currency": "USD",
        "is_primary": True,
        **fields,
    }


def _etf(name: str, exchange: str, change: float, previous: float = 0.0, **fields: Any) -> dict[str, Any]:
    fields = {"type": "fund", "market_cap_basic": None, "change[1]": previous, **fields}
    return _stock(name, exchange, change, **fields)


def _us_benchmarks(change: float = 0.1, previous: float = 0.0) -> list[dict[str, Any]]:
    return [_etf("QQQ", "NASDAQ", change, previous), _etf("SMH", "NASDAQ", change, previous)]


class _Response:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "", url: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = text
        self.url = url
        self._payload = payload

    def json(self) -> Any:
        return self._payload


_OPERATIONS: dict[str, Callable[[Any, Any], bool]] = {
    "equal": lambda value, right: value == right,
    "greater": lambda value, right: value is not None and value > right,
    "less": lambda value, right: value is not None and value < right,
    "in_range": lambda value, right: value in right,
    "not_in_range": lambda value, right: value not in right,
}


class _FakeMarkets:
    """TradingView answers from `rows`; Yahoo answers only on last-trade quote pages (or 429)."""

    def __init__(
        self,
        now: datetime,
        rows: dict[str, list[dict[str, Any]]],
        fail: Callable[[str, dict[str, Any]], int | None] | None = None,
        yahoo_blocked: bool = False,
    ) -> None:
        self.now, self.rows, self.fail, self.yahoo_blocked = now, rows, fail, yahoo_blocked
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.quote_pages: list[str] = []

    def get(self, url: str, params=None, headers=None, timeout=12, allow_redirects=True) -> _Response:
        if self.yahoo_blocked:
            return _Response(429, text="Too Many Requests")
        symbol = url.rstrip("/").rsplit("/", 1)[-1]
        self.quote_pages.append(symbol)
        if symbol not in ("QQQ", "2330.TW", "8035.T", "005930.KS", "ASML.AS", "IFX.DE", "0700.HK", "AZN.L"):
            return _Response(404, url=url)
        body = {"quoteSummary": {"result": [{"price": {"regularMarketTime": {"raw": int(self.now.timestamp()) - 600}}}]}}
        tag = '<script type="application/json" data-sveltekit-fetched data-url="quoteSummary">'
        payload = jsonlib.dumps({"status": 200, "body": jsonlib.dumps(body)})
        return _Response(200, text=f"<html>{tag}{payload}</script></html>", url=url)

    def post(self, url: str, json: dict[str, Any] | None = None, timeout: int = 12) -> _Response:
        match = re.search(r"tradingview\.com/(\w+)/scan", url)
        assert match and json is not None
        region = match.group(1)
        self.posts.append((region, json))
        failure = self.fail(region, json) if self.fail else None
        if failure is not None:
            return _Response(failure)

        opened, previous = (int(o.timestamp()) for o in _session_opens(region, self.now))
        rows = [{"time": opened, "time[1]": previous, **r} for r in self.rows.get(region, [])]
        if "symbols" in json:
            rows = [r for r in rows if f"{r['exchange']}:{r['name']}" in json["symbols"]["tickers"]]
        else:
            for rule in json["filter"]:
                rows = [r for r in rows if _OPERATIONS[rule["operation"]](r.get(rule["left"]), rule["right"])]
            rows.sort(key=lambda r: r[json["sort"]["sortBy"]], reverse=json["sort"]["sortOrder"] == "desc")
            rows = rows[slice(*json["range"])]
        data = [{"s": f"{r['exchange']}:{r['name']}", "d": [r.get(c) for c in json["columns"]]} for r in rows]
        return _Response(200, {"totalCount": len(data), "data": data})


@pytest.fixture(autouse=True)
def _default_market_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MARKET_TRADINGVIEW_REGIONS",
        "MARKET_DISCOVERY_MODE",
        "FINNHUB_API_KEY",
        "MARKET_POST_CLOSE_GRACE_MINUTES",
    ):
        monkeypatch.delenv(name, raising=False)


def _scan(markets: _FakeMarkets, *regions: str, **kwargs: Any):
    _signals, catalysts, status = collect_market_ticker_anomalies(
        markets,  # type: ignore[arg-type]
        tradingview_regions=list(regions),
        now_utc=markets.now,
        **kwargs,
    )
    return catalysts, status


def _tickers(catalysts) -> set[str]:
    return {c.ticker for c in catalysts}


# --- Open Market Hours & Holidays ------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, expected_regions",
    [
        (ASIA_OPEN, {"taiwan", "japan", "korea", "hongkong"}),
        (EUROPE_OPEN, {"netherlands", "germany", "uk"}),
        (EU_US_OVERLAP, {"america", "netherlands", "germany", "uk"}),
        (US_ONLY_OPEN, {"america"}),
        (datetime(2026, 12, 22, 21, 30, tzinfo=UTC), {"america"}),  # 16:30 ET: inside 45m post-close grace
        (datetime(2026, 12, 22, 22, 30, tzinfo=UTC), set()),  # 17:30 ET: overnight gap, all closed
        (datetime(2026, 12, 26, 15, 0, tzinfo=UTC), set()),  # Saturday: all closed
    ],
)
def test_only_currently_open_markets_are_scanned(now: datetime, expected_regions: set[str]) -> None:
    """Regions outside their open hours (+ post-close grace) receive zero Yahoo probes and zero TV POSTs."""
    rows = {
        "america": _us_benchmarks(),
        "taiwan": [_etf("0050", "TWSE", 0.1, currency="TWD")],
        "japan": [_etf("1321", "TSE", 0.1, currency="JPY")],
        "korea": [_etf("069500", "KRX", 0.1, currency="KRW")],
        "hongkong": [_etf("3033", "HKEX", 0.1, currency="HKD")],
        "netherlands": [_etf("TDT", "EURONEXT", 0.1, currency="EUR")],
        "germany": [_etf("EXS1", "XETR", 0.1, currency="EUR")],
        "uk": [_etf("ISF", "LSE", 0.1, currency="GBX")],
    }
    markets = _FakeMarkets(now, rows)
    _catalysts, status = _scan(markets, *rows)
    assert status.status == "ok"
    assert {region for region, _body in markets.posts} == expected_regions
    if not expected_regions:
        assert markets.quote_pages == []
        assert "market_closed_stale_benchmark" in status.detail


def test_weekday_holiday_is_skipped_immediately_using_benchmark_local_date() -> None:
    """On Christmas Friday (Dec 25 15:00 UTC) with Yahoo blocked, TradingView's benchmark `time` is still
    Dec 24 (<24h old), so the local-date check catches the holiday immediately instead of re-alerting."""
    christmas_open = datetime(2026, 12, 25, 15, 0, tzinfo=UTC)
    dec24_open = int(datetime(2026, 12, 24, 14, 30, tzinfo=UTC).timestamp())
    rows = {
        "america": [
            _stock("NVDA", "NASDAQ", 8.0, time=dec24_open),
            *_us_benchmarks(0.1),
        ]
    }
    markets = _FakeMarkets(christmas_open, rows, yahoo_blocked=True)
    catalysts, status = _scan(markets, "america")
    assert catalysts == []
    assert status.status == "ok" and "market_closed_stale_benchmark" in status.detail


# --- Outages ---------------------------------------------------------------------------------------


def test_us_stocks_are_skipped_when_their_benchmark_fails() -> None:
    """In a +4.5% rally every stock looks like a shock unless the benchmark explains it."""
    rally = [_stock(f"US{i}X", "NASDAQ", 4.0 + 0.1 * i) for i in range(10)]
    rows = {
        "america": rally + _us_benchmarks(4.5),
        "germany": [_stock("IFX", "XETR", 8.0, currency="EUR"), _etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    assert _scan(_FakeMarkets(EU_US_OVERLAP, rows), "america")[0] == []

    def benchmark_down(region: str, body: dict[str, Any]) -> int | None:
        return 500 if region == "america" and "symbols" in body else None

    catalysts, status = _scan(_FakeMarkets(EU_US_OVERLAP, rows, benchmark_down), "america")
    assert catalysts == [] and status.status == "error"

    catalysts, status = _scan(_FakeMarkets(EU_US_OVERLAP, rows, benchmark_down), "america", "germany")
    assert _tickers(catalysts) == {"IFX.DE"}
    assert status.status == "ok" and "america: tradingview HTTP 500" in status.detail


def test_foreign_stocks_are_skipped_when_their_regional_benchmark_is_missing() -> None:
    rally = [_stock(f"68{i:02d}", "TSE", 4.0 + 0.1 * i, currency="JPY", close=5000.0, market_cap_basic=9e12) for i in range(10)]
    markets = _FakeMarkets(ASIA_OPEN, {"japan": rally})
    catalysts, status = _scan(markets, "japan")
    assert catalysts == [] and status.status == "error"
    assert "japan: no benchmark data" in status.detail


@pytest.mark.parametrize("failure, max_posts", [(429, 2), (403, 2), (None, 2)])
def test_refused_scans_are_an_error_and_stop_further_requests(failure: int | None, max_posts: int) -> None:
    """Benchmarks still answer, but every discovery scan is refused (429, 403) or never answers."""

    def discovery_down(region: str, body: dict[str, Any]) -> int | None:
        if "filter" not in body:
            return None
        if failure is None:
            raise TimeoutError("simulated timeout")
        return failure

    rows = {
        "america": _us_benchmarks(),
        "netherlands": [_etf("TDT", "EURONEXT", 0.1, currency="EUR")],
        "germany": [_etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    markets = _FakeMarkets(EU_US_OVERLAP, rows, discovery_down)
    catalysts, status = _scan(markets, "america", "netherlands", "germany")
    assert catalysts == [] and status.status == "error"
    assert "not scanned: netherlands,germany" in status.detail
    assert len([body for _region, body in markets.posts if "filter" in body]) <= max_posts
    assert not any(region != "america" for region, _body in markets.posts)


# --- Which rows are requested ------------------------------------------------------------------------


def test_foreign_cross_listings_do_not_crowd_out_native_stocks() -> None:
    """Regional floors and US names quoted in Germany outrank Infineon and would fill the row slice."""
    noise = [_stock(f"F{i}", "LS", 9.0 + i, currency="EUR", is_primary=False) for i in range(45)]
    noise += [_stock(f"U{i}", "XETR", 9.0 + i, currency="EUR", is_primary=False) for i in range(45)]
    rows = {"germany": [*noise, _stock("IFX", "XETR", 8.0, currency="EUR"), _etf("EXS1", "XETR", 0.1)]}
    assert _tickers(_scan(_FakeMarkets(EUROPE_OPEN, rows), "germany")[0]) == {"IFX.DE"}


def test_us_scan_drops_dual_listed_foreign_stocks_covered_by_active_base_regions() -> None:
    """When international base regions are configured (even while currently closed), dual-listed
    foreign ADRs on US exchanges are dropped so they are fetched solely from their own base exchange,
    while US-only foreign listings (`ARM`, `NXPI`, `BNTX`, `PDD`) and uncovered countries (`NVO`) stay."""
    us_rows = [
        # Dual-listed with active default base regions -> MUST BE DROPPED from US
        _stock("TSM", "NYSE", 8.0, type="dr", is_primary=False, country="Taiwan", description="Taiwan Semiconductor Manufacturing"),
        _stock("UMC", "NYSE", 7.8, type="dr", is_primary=False, country="Taiwan", description="United Microelectronics"),
        _stock("ASML", "NASDAQ", 7.6, type="dr", is_primary=False, country="Netherlands", description="ASML Holding N.V."),
        _stock("SAP", "NYSE", 7.4, type="dr", is_primary=False, country="Germany", description="SAP SE"),
        _stock("SONY", "NYSE", 7.2, type="dr", is_primary=False, country="Japan", description="Sony Group Corporation"),
        _stock("LPL", "NYSE", 7.0, type="dr", is_primary=False, country="South Korea", description="LG Display Co., Ltd."),
        _stock("BABA", "NYSE", 7.5, type="dr", is_primary=True, country="China", description="Alibaba Group Holding", sector="Retail Trade", industry="Internet Retail"),
        # Dual-listed with UK (NOT in default 7 regions -> kept by default, dropped when `uk` is enabled)
        _stock("AZN", "NASDAQ", 6.8, type="dr", is_primary=False, country="United Kingdom", description="AstraZeneca PLC", sector="Health Technology", industry="Biotechnology"),
        # US-only single-listed foreign companies & uncovered countries -> MUST STAY in US
        _stock("ARM", "NASDAQ", 8.2, type="dr", is_primary=True, country="United Kingdom", description="Arm Holdings plc"),
        _stock("NXPI", "NASDAQ", 6.6, type="stock", is_primary=True, country="Netherlands", description="NXP Semiconductors N.V."),
        _stock("BNTX", "NASDAQ", 6.4, type="dr", is_primary=True, country="Germany", description="BioNTech SE", sector="Health Technology", industry="Biotechnology"),
        _stock("PDD", "NASDAQ", 6.2, type="dr", is_primary=True, country="Ireland", description="PDD Holdings Inc.", sector="Technology Services", industry="Internet Software/Services"),
        _stock("NVO", "NYSE", 6.0, type="dr", is_primary=False, country="Denmark", description="Novo Nordisk A/S", sector="Health Technology", industry="Biotechnology"),
        _stock("NVDA", "NASDAQ", 5.8, type="stock", is_primary=True, country="United States", description="NVIDIA Corporation"),
        *_us_benchmarks(0.1),
    ]
    default_regions = ("america", "taiwan", "japan", "korea", "netherlands", "germany", "hongkong")
    cats_default, st_default = _scan(_FakeMarkets(US_ONLY_OPEN, {"america": us_rows}), *default_regions)
    assert st_default.status == "ok"
    assert _tickers(cats_default) == {"AZN", "ARM", "NXPI", "BNTX", "PDD", "NVO", "NVDA"}

    # Enabling `uk` drops `AZN` (is_primary=False, UK) from US while keeping `ARM` (is_primary=True, US-only)
    cats_with_uk, st_uk = _scan(_FakeMarkets(US_ONLY_OPEN, {"america": us_rows}), *default_regions, "uk")
    assert st_uk.status == "ok"
    assert _tickers(cats_with_uk) == {"ARM", "NXPI", "BNTX", "PDD", "NVO", "NVDA"}

    # In US-only mode (`america` only), base exchanges are not configured so ADRs like TSM/ASML/BABA stay
    cats_us_only, _st = _scan(_FakeMarkets(US_ONLY_OPEN, {"america": us_rows}), "america", max_items=20)
    assert {"TSM", "ASML", "SAP", "SONY", "BABA", "ARM", "NVDA"}.issubset(_tickers(cats_us_only))

    # Explicitly pinned US ADRs are never dropped even when their home exchange is enabled
    cats_pinned, _st = _scan(
        _FakeMarkets(US_ONLY_OPEN, {"america": us_rows}),
        *default_regions,
        tickers=["TSM"],
        discover_market_wide=False,
    )
    assert _tickers(cats_pinned) == {"TSM"}


def test_non_tech_sectors_and_volatile_movers_do_not_truncate_mega_cap_tech_shocks() -> None:
    """Banks/oil/miners are filtered server-side, widened range prevents noisy movers from truncating
    mega-cap tech shocks (`NVDA`, `2330.TW`), and Retail Trade hyperscalers (`AMZN`, `9988.HK`) survive."""
    excluded = ("Finance", "Energy Minerals", "Non-Energy Minerals", "Consumer Non-Durables")
    us_non_tech = [
        _stock(f"NT{i:03d}", "NASDAQ", 25.0 + 0.1 * i, sector=excluded[i % len(excluded)], industry="Regional Banks")
        for i in range(120)
    ]
    us_noisy_high_vol = [
        _stock(
            f"VOL{i:02d}",
            "NYSE",
            10.0 + 0.1 * i,
            description=f"AutoNoise{i:02d} Motors",
            sector="Consumer Durables",
            industry="Motor Vehicles",
            relative_volume_10d_calc=1.0,
            **{"Volatility.M": 15.0},
        )
        for i in range(70)
    ]
    us_markets = _FakeMarkets(
        US_ONLY_OPEN,
        {
            "america": [
                *us_non_tech,
                *us_noisy_high_vol,
                _stock("NVDA", "NASDAQ", 5.2, description="NVIDIA Corporation", market_cap_basic=3400e9),
                _stock(
                    "AMZN",
                    "NASDAQ",
                    6.0,
                    description="Amazon.com, Inc.",
                    sector="Retail Trade",
                    industry="Internet Retail",
                    market_cap_basic=2200e9,
                ),
                *_us_benchmarks(0.1),
            ]
        },
    )
    us_cats, us_st = _scan(us_markets, "america")
    assert us_st.status == "ok" and _tickers(us_cats) == {"NVDA", "AMZN"}

    tw_non_tech = [
        _stock(
            f"{3000 + i}",
            "TWSE",
            20.0 + 0.1 * i,
            currency="TWD",
            market_cap_basic=60e9 * 32.5,
            sector=excluded[i % len(excluded)],
            industry="Major Banks",
        )
        for i in range(60)
    ]
    tw_noisy_high_vol = [
        _stock(
            f"{4000 + i}",
            "TWSE",
            9.5 + 0.05 * i,
            currency="TWD",
            market_cap_basic=60e9 * 32.5,
            description=f"TwNoise{i:02d} Motors",
            sector="Consumer Durables",
            industry="Motor Vehicles",
            relative_volume_10d_calc=1.0,
            **{"Volatility.M": 15.0},
        )
        for i in range(45)
    ]
    hk_non_tech = [
        _stock(
            f"{5000 + i}",
            "HKEX",
            20.0 + 0.1 * i,
            currency="HKD",
            market_cap_basic=900e9,
            is_primary=False,
            sector=excluded[i % len(excluded)],
            industry="Major Banks",
        )
        for i in range(60)
    ]
    hk_noisy_high_vol = [
        _stock(
            f"{6000 + i}",
            "HKEX",
            9.5 + 0.05 * i,
            currency="HKD",
            market_cap_basic=900e9,
            is_primary=False,
            description=f"HkNoise{i:02d} Motors",
            sector="Consumer Durables",
            industry="Motor Vehicles",
            relative_volume_10d_calc=1.0,
            **{"Volatility.M": 15.0},
        )
        for i in range(45)
    ]
    asia_markets = _FakeMarkets(
        ASIA_OPEN,
        {
            "taiwan": [
                *tw_non_tech,
                *tw_noisy_high_vol,
                _stock("2330", "TWSE", 5.5, description="Taiwan Semiconductor Manufacturing", currency="TWD", market_cap_basic=27e12),
                _etf("0050", "TWSE", 0.1, currency="TWD"),
            ],
            "hongkong": [
                *hk_non_tech,
                *hk_noisy_high_vol,
                _stock(
                    "9988",
                    "HKEX",
                    6.0,
                    description="Alibaba Group Holding Ltd.",
                    currency="HKD",
                    is_primary=False,
                    sector="Retail Trade",
                    industry="Internet Retail",
                    market_cap_basic=1.8e12,
                ),
                _etf("3033", "HKEX", 0.1, currency="HKD"),
            ],
        },
    )
    asia_cats, asia_st = _scan(asia_markets, "taiwan", "hongkong")
    assert asia_st.status == "ok" and _tickers(asia_cats) == {"2330.TW", "9988.HK"}

    discovery_posts = [body for _reg, body in us_markets.posts + asia_markets.posts if "filter" in body]
    assert discovery_posts
    for body in discovery_posts:
        sector_rules = [r for r in body["filter"] if r.get("left") == "sector" and r.get("operation") == "not_in_range"]
        assert len(sector_rules) == 1
        assert "Finance" in sector_rules[0]["right"]
        assert "Retail Trade" not in sector_rules[0]["right"]


def test_hong_kong_keeps_dual_listed_companies_and_drops_yuan_counters() -> None:
    hk = {"market_cap_basic": 900e9, "is_primary": False}
    rows = {
        "hongkong": [
            _stock("1211", "HKEX", 7.0, currency="HKD", **hk),
            _stock("81211", "HKEX", 7.0, currency="CNY", **hk),
            _etf("3033", "HKEX", 0.1, currency="HKD"),
        ]
    }
    assert _tickers(_scan(_FakeMarkets(ASIA_OPEN, rows), "hongkong")[0]) == {"1211.HK"}


def test_us_scan_finds_depositary_receipts_behind_a_wall_of_otc_stocks() -> None:
    """Live, 108 of the 120 rows requested for the US were OTC lines that were then thrown away."""
    otc = [_stock(f"OTC{i}F", "OTC", 30.0 + i) for i in range(65)]
    rows = {"america": [*otc, _stock("ARM", "NASDAQ", 8.0, type="dr", is_primary=False), *_us_benchmarks()]}
    assert _tickers(_scan(_FakeMarkets(US_ONLY_OPEN, rows), "america")[0]) == {"ARM"}


def test_uk_floor_is_in_pounds_and_dotted_tickers_resolve() -> None:
    """Prices are in pence but market caps in pounds: Halma is worth ~$16B, not a hundredth of that."""
    rows = {
        "uk": [
            _stock("HLMA", "LSE", 7.5, currency="GBX", close=3300.0, market_cap_basic=12.5e9),
            _stock("RR.", "LSE", 6.5, currency="GBX", close=1100.0, market_cap_basic=95e9),
            _stock("TINY", "LSE", 9.0, currency="GBX", close=300.0, market_cap_basic=0.5e9),
            _etf("ISF", "LSE", 0.1, currency="GBX"),
        ]
    }
    catalysts, _status = _scan(_FakeMarkets(EUROPE_OPEN, rows), "uk")
    assert _tickers(catalysts) == {"HLMA.L", "RR.L"}
    assert "$15.8B" in next(c.summary for c in catalysts if c.ticker == "HLMA.L")
    pinned, _status = _scan(_FakeMarkets(EUROPE_OPEN, rows), "uk", tickers=["RR.L"], discover_market_wide=False)
    assert _tickers(pinned) == {"RR.L"}


def test_kosdaq_stocks_get_their_yahoo_suffix() -> None:
    won = {"currency": "KRW", "close": 90_000.0, "market_cap_basic": 17e12}
    rows = {
        "korea": [
            _stock("247540", "KRX", 9.0, indexes=[{"proname": "KRX:KOSDAQ150"}], **won),
            _stock("042700", "KRX", 8.0, indexes=[{"proname": "KRX:KOSPI"}], **won),
            _stock("999990", "KRX", 7.0, indexes=None, currency="KRW", close=90_000.0, market_cap_basic=0.3e12),
            _etf("069500", "KRX", 0.1, currency="KRW"),
        ]
    }
    assert _tickers(_scan(_FakeMarkets(ASIA_OPEN, rows), "korea")[0]) == {"247540.KQ", "042700.KS"}
    pins = ["247540.KQ", "999990.KQ"]  # the second is too small for any index, so nothing marks it as KOSDAQ
    pinned, _status = _scan(_FakeMarkets(ASIA_OPEN, rows), "korea", tickers=pins, discover_market_wide=False)
    assert _tickers(pinned) == set(pins)


def test_pinned_foreign_ticker_does_not_scan_its_whole_market() -> None:
    eur = {"currency": "EUR", "market_cap_basic": 60e9 * 0.92}
    rows = {
        "america": _us_benchmarks(),
        "germany": [_stock("IFX", "XETR", 6.0, **eur), _stock("OTHER", "XETR", 9.5, **eur), _etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    markets = _FakeMarkets(EU_US_OVERLAP, rows)
    assert _tickers(_scan(markets, "america", tickers=["IFX.DE"])[0]) == {"IFX.DE"}
    assert not any(region == "germany" and "filter" in body for region, body in markets.posts)

    # With discovery off, a configured market without pins is not contacted at all
    markets = _FakeMarkets(EU_US_OVERLAP, rows)
    _catalysts, status = _scan(
        markets, "america", "germany", "netherlands", tickers=["IFX.DE"], discover_market_wide=False
    )
    assert {region for region, _body in markets.posts} == {"germany"}
    assert "netherlands" not in status.detail


# --- Which session a move belongs to & Overlap Deduplication -----------------------------------------


def test_overlapping_europe_and_us_deduplicate_by_company_name_keeping_higher_volume() -> None:
    """During EU+US overlap (15:30 UTC), duplicate company listings collapse by company name and
    keep whichever listing has higher USD trading volume — with zero hardcoded ticker tables."""
    rows = {
        "america": [
            # ASML US ADR has higher USD dollar volume ($1.5B vs $400M) -> keep ASML, drop ASML.AS
            _stock("ASML", "NASDAQ", 7.0, type="dr", description="ASML Holding N.V. - NY Registry Shares", close=750.0, volume=2_000_000),
            # SAP US ADR has lower USD dollar volume ($150M vs $800M) -> drop SAP, keep SAP.DE
            _stock("SAP", "NYSE", 7.5, type="dr", description="SAP SE", close=250.0, volume=600_000),
            # Dual-class Alphabet: GOOGL ($3.0B) beats GOOG ($1.5B)
            _stock("GOOG", "NASDAQ", 6.5, description="Alphabet Inc.", close=200.0, volume=7_500_000),
            _stock("GOOGL", "NASDAQ", 6.4, description="Alphabet Inc. Class A", close=200.0, volume=15_000_000),
            *_us_benchmarks(0.1),
        ],
        "netherlands": [
            _stock("ASML", "EURONEXT", 7.2, description="ASML Holding N.V.", currency="EUR", close=700.0, volume=525_000),
            _etf("TDT", "EURONEXT", 0.1, currency="EUR"),
        ],
        "germany": [
            _stock("SAP", "XETR", 7.2, description="SAP SE", currency="EUR", close=230.0, volume=3_200_000),
            _etf("EXS1", "XETR", 0.1, currency="EUR"),
        ],
    }
    catalysts, status = _scan(_FakeMarkets(EU_US_OVERLAP, rows), "america", "netherlands", "germany")
    assert status.status == "ok"
    assert _tickers(catalysts) == {"ASML", "SAP.DE", "GOOGL"}


def test_halted_stock_is_not_reported_with_its_last_move() -> None:
    halted_since = int(datetime(2026, 12, 16, 1, 30, tzinfo=UTC).timestamp())
    hkd = {"currency": "HKD", "market_cap_basic": 900e9}
    rows = {
        "hongkong": [
            _stock("2618", "HKEX", 12.0, time=halted_since, **hkd),
            _stock("981", "HKEX", 7.0, **hkd),
            _etf("3033", "HKEX", 0.1, currency="HKD"),
        ]
    }
    catalysts, status = _scan(_FakeMarkets(ASIA_OPEN, rows), "hongkong")
    assert _tickers(catalysts) == {"0981.HK"}
    assert "no benchmark" not in status.detail  # dropped for its age, not for lack of a comparison


def test_stock_that_last_traded_yesterday_is_measured_against_yesterdays_benchmark() -> None:
    monday_open = int(datetime(2026, 12, 21, 14, 30, tzinfo=UTC).timestamp())
    rows = {"america": [_stock("PAUSEX", "NASDAQ", 9.0, time=monday_open), *_us_benchmarks(-2.5, 3.9)]}
    catalysts, _status = _scan(_FakeMarkets(US_ONLY_OPEN, rows), "america")
    assert len(catalysts) == 1 and "+5.1% vs SMH" in catalysts[0].label  # 9.0 - 3.9, not 9.0 + 2.5


def test_monday_in_asia_uses_the_damped_regional_benchmark() -> None:
    """During Asia open hours when US is closed, TSMC uses the damped Taiwan ETF (`0.60 * TW50`)."""
    tsmc = _stock("2330", "TWSE", 9.0, description="Taiwan Semiconductor Manufacturing", currency="TWD", market_cap_basic=27e12)
    rows = {"taiwan": [tsmc, _etf("0050", "TWSE", 3.0, currency="TWD")]}
    markets = _FakeMarkets(datetime(2026, 12, 21, 4, 0, tzinfo=UTC), rows)
    catalysts, _status = _scan(markets, "america", "taiwan")
    assert [c.ticker for c in catalysts] == ["2330.TW"]
    assert "+7.2% vs TW50" in catalysts[0].label  # 9.0 - 0.6 x 3.0
    assert not any(region == "america" for region, _body in markets.posts)


# --- Selection and strength ------------------------------------------------------------------------------


@pytest.mark.parametrize("max_items", [4, 6, 8, 10, 12, 15, 18])
@pytest.mark.parametrize("us_move, foreign_move", [(9.0, 6.0), (6.0, 9.0)])
def test_us_and_international_slots_are_honoured(max_items: int, us_move: float, foreign_move: float) -> None:
    def foreign(exchange: str, prefix: str, cur: str, fx: float) -> list[dict[str, Any]]:
        fields = {"currency": cur, "close": 120.0}
        return [
            _stock(f"{prefix}{i}", exchange, foreign_move - 0.05 * i, market_cap_basic=60e9 * fx, **fields)
            for i in range(4)
        ]

    rows = {
        "america": [_stock(f"US{i:02d}X", "NASDAQ", us_move - 0.05 * i) for i in range(20)] + _us_benchmarks(),
        "netherlands": [*foreign("EURONEXT", "NL", "EUR", 0.92), _etf("TDT", "EURONEXT", 0.1, currency="EUR")],
        "germany": [*foreign("XETR", "DE", "EUR", 0.92), _etf("EXS1", "XETR", 0.1, currency="EUR")],
        "uk": [*foreign("LSE", "UK", "GBX", 0.79), _etf("ISF", "LSE", 0.1, currency="GBX")],
    }
    catalysts, _status = _scan(_FakeMarkets(EU_US_OVERLAP, rows), *rows, max_items=max_items)
    international = sum("." in c.ticker for c in catalysts)
    assert (len(catalysts) - international, international) == (max_items - max_items // 3, max_items // 3)


def test_candidates_rejected_during_enrichment_are_replaced_by_the_next_best() -> None:
    """Car makers only count as tech when their headlines say so, which is not known when slots are given out."""
    rows = {
        "america": [_stock(f"US{i}X", "NASDAQ", 5.0) for i in range(2)]
        + [
            _stock(
                f"CAR{i}",
                "NYSE",
                9.0,
                description=f"Carmaker{i} Motors",
                sector="Consumer Durables",
                industry="Motor Vehicles",
            )
            for i in range(4)
        ]
        + _us_benchmarks(),
        "germany": [
            _stock(f"DE{i:02d}X", "XETR", 6.0, currency="EUR", market_cap_basic=60e9 * 0.92)
            for i in range(5)
        ]
        + [_etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    catalysts, _status = _scan(_FakeMarkets(EU_US_OVERLAP, rows), "america", "germany", max_items=6)
    assert len(catalysts) == 6 and not any(c.ticker.startswith("CAR") for c in catalysts)
    assert [c.catalyst_strength for c in catalysts] == sorted((c.catalyst_strength for c in catalysts), reverse=True)


@pytest.mark.parametrize("market, rejected", [("america", "US0X"), ("germany", "DE0X.DE")])
def test_rejected_candidate_is_replaced_from_its_own_side(market: str, rejected: str) -> None:
    """A retail chain with "data center" in its name passes TradingView's scan until rejected post-headlines."""
    rows = {
        "america": [_stock(f"US{i}X", "NASDAQ", 5.0) for i in range(8)] + _us_benchmarks(),
        "germany": [
            _stock(f"DE{i}X", "XETR", 6.0, currency="EUR", market_cap_basic=60e9 * 0.92)
            for i in range(8)
        ]
        + [_etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    retail_decoy = {"description": "Data Center Retail", "sector": "Retail Trade", "industry": "Specialty Stores"}
    rows[market][0].update(retail_decoy, change=9.0)
    markets = _FakeMarkets(EU_US_OVERLAP, rows)
    catalysts, _status = _scan(markets, "america", "germany", max_items=6)
    assert rejected in markets.quote_pages and rejected not in _tickers(catalysts)
    german = sum(c.ticker.endswith(".DE") for c in catalysts)
    assert (len(catalysts) - german, german) == (4, 2)


def test_no_slot_stays_empty_while_the_other_side_has_clear_tech_stocks() -> None:
    """Trying every unclear US stock first would use up the attempts before reaching Germany's chip makers."""
    rows = {
        "america": [_stock(f"US{i}X", "NASDAQ", 5.0) for i in range(3)]
        + [
            _stock(
                f"CAR{i:02d}",
                "NYSE",
                9.0,
                description=f"AutoBrand{i:02d} Motors",
                sector="Consumer Durables",
                industry="Motor Vehicles",
            )
            for i in range(20)
        ]
        + _us_benchmarks(),
        "germany": [
            _stock(f"DE{i:02d}X", "XETR", 6.0, currency="EUR", market_cap_basic=60e9 * 0.92)
            for i in range(9)
        ]
        + [_etf("EXS1", "XETR", 0.1, currency="EUR")],
    }
    catalysts, _status = _scan(_FakeMarkets(EU_US_OVERLAP, rows), "america", "germany", max_items=12)
    german = sum(c.ticker.endswith(".DE") for c in catalysts)
    assert (len(catalysts) - german, german) == (3, 9)


def test_market_cap_bonus_is_added_to_the_base_strength() -> None:
    sizes = {"SMALLX": 1.0e9, "MIDX": 100e9, "MEGAX": 2e12}
    rows = {"america": [_stock(s, "NASDAQ", 5.0, market_cap_basic=cap) for s, cap in sizes.items()] + _us_benchmarks(0.0)}
    catalysts, _status = _scan(_FakeMarkets(US_ONLY_OPEN, rows), "america")
    strength = {c.ticker: c.catalyst_strength for c in catalysts}
    base = 22.0 + 5.0 * 4.2 + (5.0 / (2.8 / 1.4)) * 8.0 + 0.8 * 10.0
    assert strength == {"SMALLX": base, "MIDX": base + 6.0, "MEGAX": base + 8.0}
