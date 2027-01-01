"""Regression tests for Phase 2: Global TradingView Valuation Shocks, Polymarket Catalyst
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
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "", url: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.url = url

    def json(self) -> Any:
        return self._payload


def test_ticker_validator_and_tradingview_market_anomaly_collector_filters_normal_and_stale() -> None:
    """Validates ticker sanitizer, L3 causal layer mapping, TradingView shrunk-beta shock filtering,
    and rejection of normal/low-z/stale/non-tech stocks."""
    assert DEFAULT_MARKET_TICKERS == ()
    assert validate_ticker_symbol("$nvda") == "NVDA"
    assert validate_ticker_symbol("2330.TW") == "2330.TW"
    assert validate_ticker_symbol("BRK-B") == "BRK-B"
    assert validate_ticker_symbol("../etc/passwd") is None
    assert validate_ticker_symbol("NVDA?foo=1") is None
    assert validate_ticker_symbol("http://evil.com") is None
    assert get_platform_causal_layer("market_anomaly") == "L3"
    assert get_platform_causal_layer("polymarket") == "L3"

    now = datetime(2026, 12, 14, 17, 0, 0, tzinfo=timezone.utc)
    open_ts = int(datetime(2026, 12, 14, 14, 30, 0, tzinfo=timezone.utc).timestamp())
    stale_ts = int((now - timedelta(hours=60)).timestamp())
    prev_ts = int(datetime(2026, 12, 11, 14, 30, 0, tzinfo=timezone.utc).timestamp())

    class FakeTradingViewWatchlistSession:
        def get(self, url: str, params=None, headers=None, timeout: int = 12, allow_redirects: bool = True) -> _DummyResponse:
            return _DummyResponse(404)

        def post(self, url: str, json: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            body = json or {}
            tickers_req = set((body.get("symbols") or {}).get("tickers") or [])
            if "NASDAQ:QQQ" in tickers_req:
                return _DummyResponse(
                    200,
                    {
                        "data": [
                            {"s": "NASDAQ:QQQ", "d": ["QQQ", "Invesco QQQ", "NASDAQ", "fund", 520.0, 0.2, 20e6, 1.0, 1.0, 2.0, 1.0, None, "Misc", "ETF", "delayed", "USD", open_ts, prev_ts, 0.0]},
                            {"s": "NASDAQ:SMH", "d": ["SMH", "VanEck Semi ETF", "NASDAQ", "fund", 260.0, 0.1, 6e6, 1.0, 1.5, 2.6, 1.0, None, "Misc", "ETF", "delayed", "USD", open_ts, prev_ts, 0.0]},
                        ]
                    },
                )
            return _DummyResponse(
                200,
                {
                    "data": [
                        # True shock: ASML drops -6.8% on 2.8x vol
                        {"s": "NASDAQ:ASML", "d": ["ASML", "ASML Holding N.V.", "NASDAQ", "dr", 720.0, -6.8, 3_000_000, 2.8, 5.5, 2.4, 1.2, 290e9, "Electronic Technology", "Semiconductors", "delayed", "USD", open_ts]},
                        # Normal move: NVDA +0.8% -> ignored
                        {"s": "NASDAQ:NVDA", "d": ["NVDA", "NVIDIA Corporation", "NASDAQ", "stock", 140.0, 0.8, 50_000_000, 1.0, 2.0, 3.0, 1.5, 3400e9, "Electronic Technology", "Semiconductors", "delayed", "USD", open_ts]},
                        # Routine high-vol swing: OKLO +4.0% on Volatility.M=8.0 (z=0.7 < 1.8) & 1.0x vol -> ignored
                        {"s": "NYSE:OKLO", "d": ["OKLO", "Oklo Inc.", "NYSE", "stock", 24.0, 4.0, 4_000_000, 1.0, 6.0, 8.0, 1.4, 3e9, "Utilities", "Alternative Power Generation", "delayed", "USD", open_ts]},
                        # Stale session (>36h old): TSM -> ignored
                        {"s": "NYSE:TSM", "d": ["TSM", "Taiwan Semiconductor Manufacturing", "NYSE", "dr", 200.0, 7.5, 15_000_000, 2.5, 5.0, 2.5, 1.2, 900e9, "Electronic Technology", "Semiconductors", "delayed", "USD", stale_ts]},
                    ]
                },
            )

    sigs, cats, st = collect_market_ticker_anomalies(
        FakeTradingViewWatchlistSession(),  # type: ignore[arg-type]
        tickers=["ASML", "NVDA", "OKLO", "TSM", "../evil"],
        discover_market_wide=False,
        tradingview_regions=["america"],
        now_utc=now,
    )
    assert st.status == "ok"
    assert "mode=tradingview" in st.detail
    assert len(sigs) == 1 and len(cats) == 1
    assert cats[0].ticker == "ASML"
    assert cats[0].pct_change is not None and cats[0].pct_change < -6.0
    assert cats[0].rel_volume is not None and cats[0].rel_volume >= 2.7
    assert "vs SMH" in cats[0].label
    assert sigs[0].platform == "market_anomaly"


def test_baidu_and_sap_match_their_own_products_but_not_moon_missions_or_tree_sap() -> None:
    owners = {
        "Apollo 17 regolith samples reveal trapped helium-3": None,
        "Xylem sap flow sensor runs on 2 uW": None,
        "Apollo Go robotaxi fleet passes 10M rides": "Baidu",
        "Joule agents reach S/4HANA customers": "SAP",
    }
    seen = datetime(2026, 12, 14, 5, 0, 0, tzinfo=timezone.utc).isoformat()
    for sym, raw_name, owner in (
        ("BIDU", "Baidu, Inc.", "Baidu"),
        ("9888.HK", "Baidu, Inc.", "Baidu"),
        ("SAP", "SAP SE", "SAP"),
        ("SAP.DE", "SAP SE", "SAP"),
    ):
        catalyst = MarketCatalyst(
            catalyst_id=f"cat_{sym}",
            catalyst_type="ticker_anomaly",
            platform="market_anomaly",
            label=f"${sym} surges +7.0%",
            url=f"https://finance.yahoo.com/quote/{sym}",
            observed_at_utc=seen,
            ticker=sym,
            company_name=raw_name,
            entity_aliases=_derive_dynamic_company_aliases(sym, raw_name)[1],
        )
        matched = {
            title
            for title in owners
            if _match_catalyst_entities_in_item(
                catalyst,
                BotDBItem(
                    "frontier_deeptech", 1, "frontier_deeptech:1", "https://example.com/item", title,
                    "Nature", "rss", seen, "Deep tech", "", "", 9.0, "", "", "", seen,
                ),
            )[0]
        }
        assert matched == {title for title, company in owners.items() if company == owner}, sym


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
                                    "oneDayPriceChange": 0.69,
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

    prompts: list[str] = []

    class RejectDeepSeekSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompt = json["messages"][1]["content"]
            prompts.append(prompt)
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
    # The LLM judges the story and is not told who published it
    assert prompts and not any("Semiconductor Engineering" in p or "Source: " in p for p in prompts)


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
