"""Regression tests for live-run production fixes:
1. Bluesky feed & post filtering (blocks Christmas fanart/anime/cartoon spam, keeps science/tech).
2. Dense UPGMA clustering threshold + pairwise cohesion guard (stops 49-signal cluster snowballing).
3. Catalyst Context hygiene (filters llama.cpp b13663 CI tags, tightens Polymarket lookback &
   dense zero-entity floor, appends concise Polymarket question to metric).
4. Specialist Convergence dual-preprint & LaTeX title deduplication (`arxiv` + `eprint.iacr.org`).
5. Yahoo Finance `query1` -> `query2` failover + automatic `finance.yahoo.com` SvelteKit SSR HTML
   scraper fallback when both JSON API hosts return HTTP 429 on cloud VPS IPs.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.external_collectors import (
    _is_bluesky_tech_feed,
    _is_bluesky_tech_signal,
    collect_bluesky_public_feeds,
    collect_hf_trending_models,
)
from src.market_catalysts import (
    _format_catalyst_metric,
    collect_market_ticker_anomalies,
    retrieve_catalyst_db_context,
)
from src.models import BotDBItem, ExternalSignal, MarketCatalyst
from src.specialist_convergence import (
    _normalize_convergence_title,
    detect_specialist_convergence,
)
from src.state_store import StateStore
from src.trend_detector import _agglomerative_average_linkage, detect_external_trends


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _u(host: str, path: str) -> str:
    return f"https://{host}{path}"


def _sveltekit_html(scripts: list[tuple[str, dict[str, Any]]]) -> str:
    tags = [
        f'<script type="application/json" data-sveltekit-fetched data-url="{url}">'
        + json.dumps({"status": 200, "body": json.dumps(body)})
        + "</script>"
        for url, body in scripts
    ]
    return f"<html><body>{''.join(tags)}</body></html>"


def test_bluesky_filters_christmas_fanart_cartoons_while_keeping_science_and_tech() -> None:
    """Reproduces live-run items #05/#07/#08 (Pokemon/LWA/Grickle Christmas art) vs #06 (vaccine trial)."""
    assert _is_bluesky_tech_feed("AI & ML Research", "Latest LLM and systems papers") is True
    assert _is_bluesky_tech_feed("Pokemon Fanart & Holiday Illustrations", "Daily anime WIP art") is False
    assert _is_bluesky_tech_feed("Anti-AI Art Community", "No AI art") is False

    assert _is_bluesky_tech_signal(
        "Happy holidays from Melony~ #Pokemon #fanart",
        "Happy holidays from Melony~ #Pokemon #fanart",
        _u("bsky.app", "/profile/artist1.bsky.social/post/3n5a"),
    ) is False
    assert _is_bluesky_tech_signal(
        "Merry Xmas!! Here's your gift #LWA_jp #littlewitchacademia #WIP #art #イラスト #fanart",
        "Merry Xmas!!",
        _u("bsky.app", "/profile/artist2.bsky.social/post/3n5b"),
    ) is False
    assert _is_bluesky_tech_signal(
        "A leg up. #grickledoodle #holiday #stockings #christmas #gifts #cartoon #art #humor",
        "A leg up.",
        _u("bsky.app", "/profile/artist3.bsky.social/post/3n5c"),
    ) is False
    assert _is_bluesky_tech_signal(
        "Stage 4 cancer shrank by 94% on Newcastle vaccine trial",
        "Newcastle trial reports stage 4 cancer shrank 94% after a personalized vaccine.",
        _u("news.example.com", "/articles/vaccine-trial"),
    ) is True

    now = datetime.now(timezone.utc)
    pub_2h = (now - timedelta(hours=2)).isoformat()

    class MixedBlueskySession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            if "getPopularFeedGenerators" in url:
                return _DummyResponse(
                    200,
                    {
                        "feeds": [
                            {
                                "uri": "at://did:plc:art111/app.bsky.feed.generator/anime-art",
                                "displayName": "Anime Fanart & Illustration",
                                "likeCount": 5000,
                            },
                            {
                                "uri": "at://did:plc:sci222/app.bsky.feed.generator/science",
                                "displayName": "Science & Tech",
                                "likeCount": 1200,
                            },
                        ]
                    },
                )
            return _DummyResponse(
                200,
                {
                    "feed": [
                        {
                            "post": {
                                "uri": "at://did:plc:a1/app.bsky.feed.post/p1",
                                "author": {"handle": "artist.bsky.social"},
                                "record": {
                                    "text": "Happy holidays from Melony~ #Pokemon #fanart",
                                    "createdAt": pub_2h,
                                },
                                "likeCount": 400,
                                "replyCount": 20,
                                "repostCount": 60,
                            }
                        },
                        {
                            "post": {
                                "uri": "at://did:plc:s1/app.bsky.feed.post/p2",
                                "author": {"handle": "mednews.bsky.social"},
                                "record": {
                                    "text": "Personalized cancer vaccine trial shows 94% tumor shrinkage",
                                    "createdAt": pub_2h,
                                },
                                "likeCount": 300,
                                "replyCount": 30,
                                "repostCount": 80,
                                "embed": {
                                    "external": {
                                        "uri": _u("news.example.com", "/articles/vaccine-trial"),
                                        "title": "Stage 4 cancer shrank by 94% on Newcastle vaccine trial",
                                    }
                                },
                            }
                        },
                    ]
                },
            )

    sigs, st = collect_bluesky_public_feeds(
        MixedBlueskySession(),  # type: ignore[arg-type]
        discovery_queries=["science"],
    )
    assert st.status == "ok"
    assert len(sigs) == 1
    assert "vaccine" in sigs[0].title.lower()


def test_hf_summary_removes_template_boilerplate_and_upgma_cohesion_stops_snowballing(tmp_path) -> None:
    """1) HF trending model summaries omit repeated `Open-weight model / trending= / likes=` template noise.
    2) Dense UPGMA at 0.80 + pairwise cohesion guard (0.72) keeps distinct AI topics separate."""
    now = datetime.now(timezone.utc)
    now_iso = (now - timedelta(hours=2)).isoformat()

    class FakeHFSession:
        def get(self, url: str, params: Any = None, timeout: int = 15) -> _DummyResponse:
            if "/api/models" in url:
                return _DummyResponse(
                    200,
                    [
                        {
                            "id": "nvidia/NVIDIA-Nemotron-Dory2.0-4B",
                            "trendingScore": 42.0,
                            "likes": 190,
                            "downloads": 25000,
                            "pipeline_tag": "text-generation",
                            "library_name": "transformers",
                            "tags": ["transformers", "nemotron"],
                            "createdAt": now_iso,
                        }
                    ],
                )
            return _DummyResponse(200, [])

    sigs, st = collect_hf_trending_models(FakeHFSession(), include_spaces=False)  # type: ignore[arg-type]
    assert st.status == "ok" and len(sigs) == 1
    assert "Open-weight model" not in sigs[0].summary
    assert "downloads_30d=" not in sigs[0].summary

    aniso_sim = np.array(
        [
            [1.00, 0.86, 0.75, 0.74],
            [0.86, 1.00, 0.76, 0.75],
            [0.75, 0.76, 1.00, 0.88],
            [0.74, 0.75, 0.88, 1.00],
        ],
        dtype=np.float32,
    )
    assert len(_agglomerative_average_linkage(aniso_sim, threshold=0.72)) == 1
    split = _agglomerative_average_linkage(aniso_sim, threshold=0.80, min_link_threshold=0.72)
    assert sorted(sorted(c) for c in split) == [[0, 1], [2, 3]]

    bridge_sim = np.array(
        [
            [1.00, 0.92, 0.70],
            [0.92, 1.00, 0.96],
            [0.70, 0.96, 1.00],
        ],
        dtype=np.float32,
    )
    assert len(_agglomerative_average_linkage(bridge_sim, threshold=0.80)) == 1
    guarded = _agglomerative_average_linkage(bridge_sim, threshold=0.80, min_link_threshold=0.72)
    assert sorted(sorted(c) for c in guarded) == [[0], [1, 2]]

    class AnisoEmbedder:
        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            v_common = np.array([0.86, 0.0, 0.0, 0.0], dtype=np.float32)
            v_a1 = v_common + np.array([0.0, 0.50, 0.10, 0.0], dtype=np.float32)
            v_a2 = v_common + np.array([0.0, 0.48, -0.10, 0.0], dtype=np.float32)
            v_b1 = v_common + np.array([0.0, 0.0, 0.0, 0.50], dtype=np.float32)
            v_b2 = v_common + np.array([0.0, 0.0, 0.10, 0.49], dtype=np.float32)
            mat = np.vstack([v_a1, v_a2, v_b1, v_b2])
            mat /= np.linalg.norm(mat, axis=1, keepdims=True)
            return mat, "stub-dense"

    ext_sigs = [
        ExternalSignal("s1", "github", "GH", _u("example.com", "/repo/freefall-demo"), "freefall macOS voice agent", "voice agent", now_iso, now_iso, score=400.0, age_hours=2.0),
        ExternalSignal("s2", "hacker_news", "HN", _u("example.com", "/hn/freefall-demo"), "Show HN: freefall voice agent", "voice agent", now_iso, now_iso, score=200.0, age_hours=2.0),
        ExternalSignal("s3", "hf_trending_models", "HF", _u("example.com", "/hf/nemotron-4b"), "HF Model nvidia/nemotron-4b", "nemotron", now_iso, now_iso, score=180.0, age_hours=2.0),
        ExternalSignal("s4", "hacker_news", "HN", _u("example.com", "/hn/nemotron-4b"), "Nvidia Nemotron 4B looped model", "nemotron", now_iso, now_iso, score=150.0, age_hours=2.0),
    ]
    clusters = detect_external_trends(
        signals=ext_sigs,
        state_store=StateStore(str(tmp_path / "aniso.db")),
        embedding_engine=AnisoEmbedder(),  # type: ignore[arg-type]
        top_n=10,
    )
    assert len(clusters) == 2


def test_catalyst_context_filters_llamacpp_ci_tag_stale_polymarket_and_adds_question_label() -> None:
    """Reproduces live-run Catalyst Context bugs: llama.cpp b13663 tag, 136h Techmeme item,
    unrelated 0.72-cosine MoE paper, and bare `[18%, -8pp/24h]` metric without contract question."""
    now = datetime(2026, 12, 24, 19, 0, 0, tzinfo=timezone.utc)
    fresh_24h = (now - timedelta(hours=24)).isoformat()
    stale_136h = (now - timedelta(hours=136)).isoformat()

    poly_cat = MarketCatalyst(
        catalyst_id="cat_poly_openai",
        catalyst_type="polymarket_shock",
        platform="polymarket",
        label="Polymarket (18%, -8pp/24h, $45k vol): Will OpenAI release GPT-6 before March 2027?",
        url=_u("polymarket.com", "/event/openai-gpt6"),
        observed_at_utc=now.isoformat(),
        entity_aliases=["openai", "gpt-6"],
        domain_keywords=["openai", "gpt-6", "reasoning"],
        prob_now=0.18,
        prob_delta_24h=-0.08,
        volume_24h_usd=45000.0,
        catalyst_strength=74.0,
        summary="Resolves Yes if OpenAI releases GPT-6 before March 2027.",
    )
    assert _format_catalyst_metric(poly_cat) == "18%, -8pp/24h"
    with_q = _format_catalyst_metric(poly_cat, include_question=True)
    assert with_q.startswith("18%, -8pp/24h · Will OpenAI release GPT-6")

    db_items = [
        BotDBItem(
            "ai_software_stack", 3528, "ai_software_stack:3528",
            _u("github.com", "/ggml-org/llama.cpp/releases/tag/b13663"),
            "b13663 OpenAI Vulkan quantization build", "GitHub Releases", "github_release",
            fresh_24h, "Inference", "Vulkan", "OpenAI llama.cpp b13663", 9.0,
            "Optimizes Vulkan matmul.", "Thesis.", "", fresh_24h,
        ),
        BotDBItem(
            "frontier_deeptech", 6146, "frontier_deeptech:6146",
            _u("www.techmeme.com", "/261218/p47"),
            "OpenAI study of its researchers: Codex decisions rose 16x", "Techmeme", "rss",
            stale_136h, "Agents", "Coding agents", "OpenAI Codex", 9.0,
            "Empirical study from OpenAI.", "Thesis.", "", stale_136h,
        ),
        BotDBItem(
            "ai_software_stack", 3705, "ai_software_stack:3705",
            _u("arxiv.org", "/abs/2612.39059v1"),
            "Production Debiasing of Open Multilingual MoE Models", "arXiv / cs.CL", "research",
            fresh_24h, "Models", "Debiasing", "Multilingual MoE", 8.8,
            "Applies SVD merging to debias MoE.", "Thesis.", "", fresh_24h,
        ),
        BotDBItem(
            "ai_software_stack", 3800, "ai_software_stack:3800",
            _u("blog.example.com", "/openai-gpt-6-architecture-preview"),
            "OpenAI Previews GPT-6 Reasoning Architecture Timeline", "OpenAI Blog", "rss",
            fresh_24h, "Models", "Reasoning scaling", "OpenAI GPT-6", 9.3,
            "Details GPT-6 training milestones and Q1 2027 schedule.", "Thesis.", "", fresh_24h,
        ),
    ]

    class FixedDenseEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            vecs = []
            for idx, txt in enumerate(texts):
                if idx == 0:
                    vecs.append([1.0, 0.0])
                elif "debiasing" in txt.lower():
                    vecs.append([0.72, 0.69397])
                else:
                    vecs.append([0.85, 0.52678])
            arr = np.asarray(vecs, dtype=np.float32)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            return arr, "stub-dense"

    matches = retrieve_catalyst_db_context(
        catalysts=[poly_cat],
        db_items=db_items,
        embedding_engine=FixedDenseEmbedder(),  # type: ignore[arg-type]
        now_utc=now,
    )
    assert [m["db_item_id"] for m in matches] == [3800]
    assert "Will OpenAI release GPT-6" in matches[0]["catalyst_metric"]


def test_specialist_convergence_collapses_latex_and_dual_preprint_archive_mirrors() -> None:
    """Reproduces live-run Track 2C false convergence: identical paper uploaded to both arXiv
    (with LaTeX `\\mathsf{AC}^0`) and IACR ePrint (`eprint.iacr.org`) must NOT fire as 2 venues."""
    t1 = _normalize_convergence_title(
        r"Public-Key Cryptography in $\mathsf{AC}^0$ against $\mathsf{AC}^0$ from Circuit Lower Bounds"
    )
    t2 = _normalize_convergence_title(
        "Public-Key Cryptography in AC^0 against AC^0 from Circuit Lower Bounds"
    )
    assert t1 == t2

    now = datetime(2026, 12, 24, 19, 0, 0, tzinfo=timezone.utc)
    fresh_6h = (now - timedelta(hours=6)).isoformat()

    dual_preprint_items = [
        BotDBItem(
            "ai_software_stack", 101, "ai_software_stack:101",
            _u("arxiv.org", "/abs/2612.38071v1"),
            r"Public-Key Cryptography in $\mathsf{AC}^0$ against $\mathsf{AC}^0$ from Circuit Lower Bounds",
            "arXiv / cs.CR", "research", fresh_6h, "Cryptography",
            "AC0 circuit lower bounds", "Public-key encryption in AC0", 8.8,
            "First PKE secure against nonuniform AC0 adversaries.", "Thesis.", "", fresh_6h,
        ),
        BotDBItem(
            "frontier_deeptech", 102, "frontier_deeptech:102",
            _u("eprint.iacr.org", "/2026/2104"),
            "Public-Key Cryptography in AC^0 against AC^0 from Circuit Lower Bounds (Full Version)",
            "IACR ePrint", "research", fresh_6h, "Cryptography",
            "AC0 circuit lower bounds", "Public-key encryption in AC0", 8.7,
            "First PKE secure against nonuniform AC0 adversaries.", "Thesis.", "", fresh_6h,
        ),
    ]

    clusters = detect_specialist_convergence(
        db_items=dual_preprint_items,
        external_trends=[],
        embedding_engine=None,
        now_utc=now,
    )
    assert clusters == []


def test_yahoo_query1_to_query2_failover_and_quiet_session_ok_status() -> None:
    """When query1 returns 403/429, Yahoo helpers automatically fail over to query2;
    and a quiet trading day with 0 screener movers returns `ok` even if trending/US errors."""
    now = datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc)
    ts = [int((now - timedelta(days=20 - i)).timestamp()) for i in range(21)]
    closes = [100.0 + (0.4 if i % 2 == 0 else -0.3) for i in range(21)]
    vols = [10_000_000] * 21
    seen_urls: list[str] = []

    class FailoverYahooSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 10) -> _DummyResponse:
            seen_urls.append(url)
            if "query1.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Rate limited on query1")
            if "/v8/finance/chart/" in url:
                return _DummyResponse(
                    200,
                    {
                        "chart": {
                            "result": [
                                {
                                    "meta": {"instrumentType": "ETF"},
                                    "timestamp": ts,
                                    "indicators": {"quote": [{"close": closes, "volume": vols}]},
                                }
                            ]
                        }
                    },
                )
            if "/screener/predefined/saved" in url:
                return _DummyResponse(200, {"finance": {"result": [{"quotes": []}]}})
            if "/trending/US" in url:
                return _DummyResponse(503, text="Upstream busy")
            return _DummyResponse(404)

    sigs, cats, st = collect_market_ticker_anomalies(
        FailoverYahooSession(),  # type: ignore[arg-type]
        now_utc=now,
    )
    assert any("query2.finance.yahoo.com" in u for u in seen_urls)
    assert sigs == [] and cats == []
    assert st.status == "ok"


def test_yahoo_sveltekit_ssr_html_scraper_fallback_when_both_query1_and_query2_return_429() -> None:
    """Reproduces the DigitalOcean VPS scenario: both query1 and query2 return 429 (19 bytes),
    while `finance.yahoo.com` SSR HTML pages return 200 with embedded `data-sveltekit-fetched` JSON."""
    now = datetime(2026, 12, 24, 19, 0, 0, tzinfo=timezone.utc)
    ts = [int((now - timedelta(days=20 - i)).timestamp()) for i in range(20)] + [
        int((now - timedelta(hours=2)).timestamp())
    ]
    base_closes = [100.0 + (0.4 if i % 2 == 0 else -0.3) for i in range(20)]
    base_vols = [10_000_000] * 20
    seen_urls: list[str] = []
    q1_host = "query1.finance.yahoo.com"
    yf_host = "finance.yahoo.com"

    def _chart_body(sym: str, closes: list[float], vols: list[float], inst: str = "EQUITY") -> dict[str, Any]:
        return {
            "chart": {
                "result": [
                    {
                        "meta": {"symbol": sym, "instrumentType": inst},
                        "timestamp": ts,
                        "indicators": {"quote": [{"close": closes, "volume": vols}]},
                    }
                ]
            }
        }

    class BlockedQueryApiHtmlWorksSession:
        def get(
            self,
            url: str,
            params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout: int = 10,
            allow_redirects: bool = True,
        ) -> _DummyResponse:
            seen_urls.append(url)
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (_u(q1_host, "/v8/finance/chart/QQQ"), _chart_body("QQQ", base_closes + [base_closes[-1] * 1.002], base_vols + [35_000_000], "ETF")),
                    ]),
                )
            if "/quote/SMH/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (_u(q1_host, "/v8/finance/chart/SMH"), _chart_body("SMH", base_closes + [base_closes[-1] * 0.995], base_vols + [25_000_000], "ETF")),
                    ]),
                )
            if "/markets/stocks/gainers/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (
                            _u(q1_host, "/v1/finance/screener/predefined/saved?scrIds=day_gainers"),
                            {
                                "finance": {
                                    "result": [
                                        {
                                            "quotes": [
                                                {
                                                    "symbol": "PHOTX",
                                                    "quoteType": "EQUITY",
                                                    "longName": "Photonix Optical Systems Inc.",
                                                    "sectorDisp": "Technology",
                                                    "industryDisp": "Semiconductors",
                                                    "marketCap": {"raw": 7_200_000_000},
                                                    "regularMarketChangePercent": {"raw": 9.4},
                                                    "regularMarketTime": {"raw": ts[-1]},
                                                }
                                            ]
                                        }
                                    ]
                                }
                            },
                        )
                    ]),
                )
            if "/markets/stocks/" in url:
                return _DummyResponse(200, text=_sveltekit_html([]))
            if "/quote/PHOTX/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (_u(q1_host, "/v8/finance/chart/PHOTX"), _chart_body("PHOTX", base_closes + [base_closes[-1] * 1.094], base_vols + [32_000_000])),
                    ]),
                )
            if "/quote/PHOTX/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (
                            _u(q1_host, "/v10/finance/quoteSummary/PHOTX"),
                            {
                                "quoteSummary": {
                                    "result": [
                                        {
                                            "assetProfile": {"sector": "Technology", "industry": "Semiconductors"},
                                            "price": {"longName": "Photonix Optical Systems Inc.", "quoteType": "EQUITY"},
                                        }
                                    ]
                                }
                            },
                        ),
                        (
                            _u(yf_host, "/xhr/ncp?queryRef=tickerStream"),
                            {
                                "data": {
                                    "tickerStream": {
                                        "stream": [
                                            {
                                                "content": {
                                                    "title": "Photonix ships 200G EML silicon photonics lasers for 1.6T AI clusters",
                                                    "pubDate": (now - timedelta(hours=3)).isoformat(),
                                                }
                                            }
                                        ]
                                    }
                                }
                            },
                        ),
                    ]),
                )
            return _DummyResponse(404)

    sigs, cats, st = collect_market_ticker_anomalies(
        BlockedQueryApiHtmlWorksSession(),  # type: ignore[arg-type]
        now_utc=now,
    )
    assert st.status == "ok"
    assert "mode=html" in st.detail
    assert len(sigs) == 1 and len(cats) == 1
    assert cats[0].ticker == "PHOTX"
    assert "vs SMH" in cats[0].label
    assert "Photonix ships 200G EML silicon photonics lasers" in sigs[0].summary[:220]
    query_calls = [u for u in seen_urls if "query1.finance.yahoo.com" in u or "query2.finance.yahoo.com" in u]
    assert len(query_calls) == 2


def test_yahoo_html_chart_ignores_intraday_sparklines_and_selects_daily_bars() -> None:
    """Yahoo `/quote/{sym}/history/` SSR pages embed 1m/5m intraday header sparklines (78-390 bars)
    alongside the ~21-bar daily chart. The scraper MUST reject intraday/non-1d charts and select
    the daily OHLCV series so daily shock detection is never silently broken."""
    now = datetime(2026, 12, 24, 19, 0, 0, tzinfo=timezone.utc)
    daily_ts = [int((now - timedelta(days=20 - i)).timestamp()) for i in range(20)] + [
        int((now - timedelta(hours=2)).timestamp())
    ]
    base_closes = [100.0 + (0.4 if i % 2 == 0 else -0.3) for i in range(20)]
    base_vols = [10_000_000] * 20

    # 120 5-minute intraday bars on a single day (tiny 0.04% tick-to-tick moves)
    day_start = datetime(2026, 12, 24, 14, 30, 0, tzinfo=timezone.utc)
    intraday_ts = [int((day_start + timedelta(minutes=5 * i)).timestamp()) for i in range(120)]
    intraday_closes = [109.0 + 0.02 * (i % 5) for i in range(120)]
    intraday_vols = [150_000] * 120

    q1_host = "query1.finance.yahoo.com"

    def _chart(
        sym: str,
        ts_list: list[int],
        closes: list[float],
        vols: list[float],
        granularity: str | None = "1d",
        inst: str = "EQUITY",
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {"symbol": sym, "instrumentType": inst}
        if granularity is not None:
            meta["dataGranularity"] = granularity
        return {
            "chart": {
                "result": [
                    {
                        "meta": meta,
                        "timestamp": ts_list,
                        "indicators": {"quote": [{"close": closes, "volume": vols}]},
                    }
                ]
            }
        }

    class IntradayCollisionHtmlSession:
        def get(
            self,
            url: str,
            params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout: int = 10,
            allow_redirects: bool = True,
        ) -> _DummyResponse:
            if "query1.finance.yahoo.com" in url or "query2.finance.yahoo.com" in url:
                return _DummyResponse(429, text="Too Many Requests!!")
            if "/quote/QQQ/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (_u(q1_host, "/v8/finance/chart/QQQ?interval=5m&range=1d"), _chart("QQQ", intraday_ts, intraday_closes, intraday_vols, "5m", "ETF")),
                        (_u(q1_host, "/v8/finance/chart/QQQ?interval=1d&range=1mo"), _chart("QQQ", daily_ts, base_closes + [base_closes[-1] * 1.001], base_vols + [30_000_000], "1d", "ETF")),
                    ]),
                )
            if "/quote/SMH/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (_u(q1_host, "/v8/finance/chart/SMH?interval=1d&range=1mo"), _chart("SMH", daily_ts, base_closes + [base_closes[-1] * 0.998], base_vols + [22_000_000], "1d", "ETF")),
                    ]),
                )
            if "/quote/PHOTX/history/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        # Trap 1: Labeled 5m intraday chart with 120 bars (more than 21 daily bars!)
                        (_u(q1_host, "/v8/finance/chart/PHOTX?interval=5m&range=1d"), _chart("PHOTX", intraday_ts, intraday_closes, intraday_vols, "5m")),
                        # Trap 2: Unlabeled 1-day intraday sparkline (missing both dataGranularity & interval=)
                        (_u(q1_host, "/v8/finance/chart/PHOTX"), _chart("PHOTX", intraday_ts[:90], intraday_closes[:90], intraday_vols[:90], None)),
                        # Real daily 1-month chart (21 bars across 21 distinct dates, +9.4% shock)
                        (_u(q1_host, "/v8/finance/chart/PHOTX?interval=1d&range=1mo"), _chart("PHOTX", daily_ts, base_closes + [base_closes[-1] * 1.094], base_vols + [32_000_000], "1d")),
                    ]),
                )
            if "/quote/PHOTX/" in url:
                return _DummyResponse(
                    200,
                    text=_sveltekit_html([
                        (
                            _u(q1_host, "/v10/finance/quoteSummary/PHOTX"),
                            {
                                "quoteSummary": {
                                    "result": [
                                        {
                                            "assetProfile": {"sector": "Technology", "industry": "Semiconductors"},
                                            "price": {"longName": "Photonix Optical Systems Inc.", "quoteType": "EQUITY"},
                                        }
                                    ]
                                }
                            },
                        )
                    ]),
                )
            return _DummyResponse(404)

    sigs, cats, st = collect_market_ticker_anomalies(
        IntradayCollisionHtmlSession(),  # type: ignore[arg-type]
        tickers=["PHOTX"],
        discover_market_wide=False,
        now_utc=now,
    )
    assert st.status == "ok"
    assert "mode=html" in st.detail
    assert len(sigs) == 1 and len(cats) == 1
    assert cats[0].ticker == "PHOTX"
    assert cats[0].pct_change is not None and cats[0].pct_change >= 9.0
    assert "vs SMH" in cats[0].label
