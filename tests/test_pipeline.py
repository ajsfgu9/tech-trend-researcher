from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from src.autonomous_daemon import run_autonomous_daemon
from src.db_bridge import MultiDBStateWatcher, load_all_bot_databases, open_readonly_sqlite
from src.external_collectors import collect_hacker_news
from src.llm_client import DualLLMClient
from src.models import ExternalSignal, SourceDBConfig
from src.researcher import run_pipeline
from src.similarity import EmbeddingEngine, weighted_lexical_overlap
from src.state_store import StateStore
from src.telegram_notifier import duplicate_output_to_telegram
from src.trend_detector import detect_external_trends


class DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


class DummyTelegramSession:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.documents: list[str] = []

    def post(
        self,
        url: str,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout: int = 20,
    ) -> DummyResponse:
        if "sendMessage" in url and json:
            self.messages.append(json)
        elif "sendDocument" in url and files:
            self.documents.append(files["document"][0])
        return DummyResponse(200, {"ok": True})


def _create_hw_or_deeptech_db(db_path: str, rows: list[tuple[Any, ...]]) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT UNIQUE,
            title TEXT,
            source TEXT,
            source_type TEXT,
            published_at TEXT,
            category TEXT,
            hardware_domain TEXT,
            bottleneck_addressed TEXT,
            specific_tech TEXT,
            relevance_score REAL,
            why_it_matters TEXT,
            ai_revolution_thesis TEXT,
            raw_summary TEXT,
            raw_llm_json TEXT,
            created_at TEXT
        )
        """
    )
    if rows:
        conn.executemany(
            """
            INSERT INTO items (
                url, title, source, source_type, published_at, category,
                hardware_domain, bottleneck_addressed, specific_tech,
                relevance_score, why_it_matters, ai_revolution_thesis, raw_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    conn.commit()
    conn.close()


def _create_software_stack_db(db_path: str, rows: list[tuple[Any, ...]]) -> None:
    """Matches ai-software-stack-quantum-bot's schema (`stack_layer`, `ai_stack_thesis`)."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT UNIQUE,
            title TEXT,
            source TEXT,
            source_type TEXT,
            published_at TEXT,
            category TEXT,
            stack_layer TEXT,
            bottleneck_addressed TEXT,
            specific_tech TEXT,
            relevance_score REAL,
            why_it_matters TEXT,
            ai_stack_thesis TEXT,
            raw_summary TEXT,
            created_at TEXT
        )
        """
    )
    if rows:
        conn.executemany(
            """
            INSERT INTO items (
                url, title, source, source_type, published_at, category,
                stack_layer, bottleneck_addressed, specific_tech,
                relevance_score, why_it_matters, ai_stack_thesis, raw_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    conn.commit()
    conn.close()


def _build_three_bot_dbs(tmp_path) -> list[SourceDBConfig]:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=6)).isoformat()

    # Deliberately name hardware DB `agi_hardware_trends2.db` while configuring `agi_hardware_trends.db`
    # to test single-DB auto-detection.
    hw_actual = str(tmp_path / "hw" / "agi_hardware_trends2.db")
    hw_configured = str(tmp_path / "hw" / "agi_hardware_trends.db")
    _create_hw_or_deeptech_db(
        hw_actual,
        [
            (
                "https://semiengineering.com/cowos-warpage-2026",
                "Thermomechanical Warpage in 3.5x Reticle TSMC CoWoS-L Interposers",
                "Semiconductor Engineering",
                "specialist_rss",
                now_iso,
                "packaging",
                "Advanced Packaging",
                "CoWoS-L interposer warpage and packaging yield ceiling",
                "TSMC CoWoS-L 3.5x reticle interposer",
                9.1,
                "Interposer warpage limits AI accelerator packaging yields.",
                "Packaging yield caps 2026 GPU cluster delivery.",
                "Finite-element analysis of CoWoS-L interposer warpage.",
                now_iso,
            ),
        ],
    )

    dt_db = str(tmp_path / "dt" / "frontier_deeptech_trends.db")
    _create_hw_or_deeptech_db(
        dt_db,
        [
            (
                "https://world-nuclear-news.org/smr-molten-salt-2026",
                "Molten Salt Small Modular Reactor Achieves 99.4% Thermal Loop Stability",
                "World Nuclear News",
                "specialist_rss",
                now_iso,
                "energy",
                "Advanced Energy & Planetary Systems",
                "Baseload industrial heat and grid reliability for off-grid facilities",
                "Thorium Molten Salt SMR",
                8.4,
                "Demonstrates passive decay-heat removal under load-following swings.",
                "Compact nuclear heat unlocks high-density industrial compute.",
                "Detailed loop stability benchmark for molten salt SMR.",
                now_iso,
            ),
        ],
    )

    sw_db = str(tmp_path / "sw" / "ai_stack_trends.db")
    _create_software_stack_db(
        sw_db,
        [
            (
                "https://github.com/sgl-project/sglang/releases/v0.6",
                "SGLang Disaggregated Prefill-Decode KV-Cache Engine Cuts FP4 Latency by 38%",
                "GitHub Releases",
                "rss",
                now_iso,
                "inference",
                "Inference Serving & KV-Cache Systems",
                "Prefill-decode interference and KV-cache HBM bandwidth saturation",
                "SGLang RadixAttention FP4 disaggregated serving",
                9.3,
                "Separating prefill and decode nodes raises tokens/sec per GPU.",
                "Serving orchestration unlocks more throughput than raw silicon alone.",
                "Benchmarking SGLang FP4 disaggregated KV-cache serving on MoE models.",
                now_iso,
            ),
        ],
    )

    return [
        SourceDBConfig("ai_hardware", hw_configured),
        SourceDBConfig("frontier_deeptech", dt_db),
        SourceDBConfig("ai_software_stack", sw_db),
    ]


def test_three_bot_schema_normalization_and_autodetect(tmp_path) -> None:
    configs = _build_three_bot_dbs(tmp_path)
    items, health = load_all_bot_databases(configs, lookback_hours=336, min_relevance=7.0)

    assert len(items) == 3
    assert {i.bot_name for i in items} == {"ai_hardware", "frontier_deeptech", "ai_software_stack"}
    assert len({i.composite_id for i in items}) == 3  # No ID collision across DBs

    sw_item = next(i for i in items if i.bot_name == "ai_software_stack")
    assert sw_item.domain == "Inference Serving & KV-Cache Systems"
    assert "Serving orchestration" in sw_item.thesis
    assert all(info["status"] == "ok" for info in health.values())


def test_no_circular_self_matching_when_external_empty(tmp_path) -> None:
    """Critical regression test: empty external signals MUST yield 0 trends and NO Track 2A matches."""
    configs = _build_three_bot_dbs(tmp_path)
    payload, md = run_pipeline(
        db_configs=configs,
        state_db_path=str(tmp_path / "state.db"),
        output_json_path=str(tmp_path / "out.json"),
        dashboard_md_path=str(tmp_path / "dash.md"),
        llm_client=DualLLMClient(provider="none"),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        external_signals_override=[],
        trigger_reason="test_empty_external",
    )

    assert payload["output_1_external_trends"] == []
    out2 = payload["output_2_database_viral_matches"]
    assert out2["has_viral_db_matches"] == "NO"
    assert out2["matched_count"] == 0
    assert "**NO**" in md
    # Track 2B still surfaces fresh standalone pre-viral DB picks without polluting Track 2A
    assert out2["previral_count"] >= 1
    assert out2["previral_standalone_picks"][0]["scoring_mode"] == "deterministic"


def test_end_to_end_multi_db_match_telegram_html_and_watcher(tmp_path) -> None:
    configs = _build_three_bot_dbs(tmp_path)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=3)).isoformat()

    external_signals = [
        ExternalSignal(
            signal_id="hn_sglang_1",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://news.ycombinator.com/item?id=55501",
            title="SGLang disaggregated prefill decode KV-cache FP4 inference benchmarks",
            summary="Engineers debating SGLang RadixAttention KV-cache serving throughput and FP4 latency.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=280.0,
            comments=125.0,
            age_hours=3.0,
        ),
        ExternalSignal(
            signal_id="gh_sglang_2",
            platform="github",
            source_name="GitHub Velocity",
            url="https://github.com/sgl-project/sglang-fp4-bench",
            title="sglang-fp4-bench: Disaggregated KV-cache serving benchmark for MoE models",
            summary="Reproducing SGLang FP4 prefill-decode latency gains on multi-node clusters.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=410.0,
            comments=18.0,
            shares=52.0,
            tags=["sglang", "kv-cache", "fp4"],
            age_hours=3.0,
        ),
        ExternalSignal(
            signal_id="lob_unrelated",
            platform="lobsters",
            source_name="Lobste.rs",
            url="https://lobste.rs/s/abc123",
            title="Writing a minimalist PostgreSQL B-tree inspector in Rust",
            summary="Deep dive into PostgreSQL page layout and heap tuples.",
            published_at_utc=pub_iso,
            fetched_at_utc=now_iso,
            score=95.0,
            comments=22.0,
            tags=["rust", "databases"],
            age_hours=3.0,
        ),
    ]

    state_db = str(tmp_path / "state.db")
    tg = DummyTelegramSession()
    payload, md = run_pipeline(
        db_configs=configs,
        state_db_path=state_db,
        output_json_path=str(tmp_path / "report.json"),
        dashboard_md_path=str(tmp_path / "dashboard.md"),
        llm_client=DualLLMClient(provider="none"),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        external_signals_override=external_signals,
        trigger_reason="test_run",
        telegram_session=tg,
    )

    assert len(payload["output_1_external_trends"]) >= 2
    out2 = payload["output_2_database_viral_matches"]
    assert out2["has_viral_db_matches"] == "YES"
    matched_bots = {m["bot_name"] for m in out2["matched_database_items"]}
    assert "ai_software_stack" in matched_bots
    assert "frontier_deeptech" not in matched_bots  # SMR should not falsely match SGLang/Postgres

    # Track 2B should exclude already-matched SGLang URL and pick remaining fresh DB items
    previral_urls = {p["url"] for p in out2["previral_standalone_picks"]}
    assert "https://github.com/sgl-project/sglang/releases/v0.6" not in previral_urls
    assert "https://semiengineering.com/cowos-warpage-2026" in previral_urls

    # Verify Telegram HTML delivery includes both Part 2A and Part 2B
    ok = duplicate_output_to_telegram(
        payload=payload,
        dashboard_md=md,
        trigger_reason="test_run",
        bot_token="123:TEST",
        chat_id="999",
        send_documents=True,
        session=tg,
    )
    assert ok is True
    assert tg.messages[0]["parse_mode"] == "HTML"
    assert "PART 1: LIVE EXTERNAL TRENDS" in tg.messages[0]["text"]
    assert "PART 2A: TREND-JACKING DB MATCHES" in tg.messages[0]["text"]
    assert "PART 2B: PRE-VIRAL STANDALONE X PICKS" in tg.messages[0]["text"]
    assert len(tg.documents) == 2

    # Verify MultiDBStateWatcher detects changes across any of the 3 DBs
    watcher = MultiDBStateWatcher(configs, StateStore(state_db))
    changed1, _ = watcher.check_and_mark_changed(force_inspect=True)
    assert changed1 is True
    changed2, _ = watcher.check_and_mark_changed()
    assert changed2 is False


def test_platform_normalized_velocity_prevents_hn_crowding_hf_papers(tmp_path) -> None:
    """Top HF Daily Paper (10/hr) must rank above low-percentile HN items (80/hr)."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    signals: list[ExternalSignal] = []
    # 12 distinct generic HN stories with high raw rates (80/hr to 190/hr)
    for i in range(12):
        signals.append(
            ExternalSignal(
                signal_id=f"hn_gen_{i}",
                platform="hacker_news",
                source_name="Hacker News",
                url=f"https://example.com/hn-generic-{i}",
                title=f"Unrelated startup topic number {i} zebra{i} banjo{i}",
                summary=f"Generic software discussion item {i} uniquely token{i}.",
                published_at_utc=pub_iso,
                fetched_at_utc=now_iso,
                score=160.0 + i * 20.0,
                comments=0.0,
                age_hours=2.0,
            )
        )

    # 4 Hugging Face Daily Papers with lower raw rates (2/hr to 10/hr)
    for j, rate_score in enumerate((4.0, 8.0, 12.0, 20.0)):
        signals.append(
            ExternalSignal(
                signal_id=f"hf_paper_{j}",
                platform="hf_daily_papers",
                source_name="Hugging Face Daily Papers",
                url=f"https://huggingface.co/papers/2611.0000{j}",
                title=f"Sparse Attention Photonic Kernel Paper {j} optics{j}",
                summary=f"Benchmarking photonic tensor kernel {j}.",
                published_at_utc=pub_iso,
                fetched_at_utc=now_iso,
                score=rate_score,
                comments=0.0,
                age_hours=2.0,
            )
        )

    clusters = detect_external_trends(
        signals=signals,
        state_store=StateStore(str(tmp_path / "norm_state.db")),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        top_n=12,
    )
    top_platforms = [p for c in clusters for p in c.platforms]
    assert "hf_daily_papers" in top_platforms


def test_overlap_coefficient_and_llm_adjacent_plus_previral_scoring(tmp_path) -> None:
    """Overlap coefficient handles asymmetric lengths, and lean LLM prompts omit bulky X copy while keeping full inputs."""
    idf = {"tsmc": 3.0, "cowos": 3.2, "warpage": 2.8, "generic": 1.0, "other": 1.0, "extra": 1.0}
    score, shared = weighted_lexical_overlap(
        {"tsmc", "cowos"},
        {"tsmc", "cowos", "warpage", "generic", "other", "extra"},
        idf,
    )
    assert score == 1.0
    assert set(shared) == {"tsmc", "cowos"}

    configs = _build_three_bot_dbs(tmp_path)
    now = datetime.now(timezone.utc)
    pub_iso = (now - timedelta(hours=2)).isoformat()
    external_signals = [
        ExternalSignal(
            signal_id="hn_cowos",
            platform="hacker_news",
            source_name="Hacker News",
            url="https://news.ycombinator.com/item?id=77701",
            title="TSMC CoWoS packaging capacity bottlenecks for 2027 AI accelerators",
            summary="Supply chain debate over TSMC CoWoS packaging limits.",
            published_at_utc=pub_iso,
            fetched_at_utc=now.isoformat(),
            score=140.0,
            comments=60.0,
            age_hours=2.0,
        )
    ]

    captured_prompts: list[str] = []

    class FakeLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> DummyResponse:
            sys_txt = json["messages"][0]["content"]
            user_txt = json["messages"][1]["content"]
            captured_prompts.append(sys_txt + "\n" + user_txt)
            if "Analyze this live external trend cluster" in user_txt:
                content = '{"summary": "CoWoS supply squeeze limits 2027 AI GPU packaging."}'
            elif "LIVE EXTERNAL TREND" in user_txt:
                content = (
                    '{"is_true_match": true, "match_type": "adjacent", '
                    '"rationale": "3.5x reticle warpage directly caps CoWoS-L yield."}'
                )
            else:
                content = (
                    '{"picks": [{"composite_id": "ai_software_stack:1", "x_virality_score": 88, '
                    '"target_cashtags": ["$NVDA"], '
                    '"virality_drivers": ["38% FP4 latency cut", "Disaggregated serving"]}]}'
                )
            return DummyResponse(200, {"choices": [{"message": {"content": content}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=FakeLLMSession(),
        max_retries=1,
    )
    payload, md = run_pipeline(
        db_configs=configs,
        state_db_path=str(tmp_path / "llm_state.db"),
        output_json_path=str(tmp_path / "llm_report.json"),
        dashboard_md_path=str(tmp_path / "llm_dash.md"),
        llm_client=llm,
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        external_signals_override=external_signals,
        trigger_reason="test_llm",
    )

    # Confirm bulky tweet-drafting fields are not requested in any LLM prompt
    joined_prompts = "\n".join(captured_prompts)
    for removed_key in (
        "x_hook",
        "sniper_reply_angle",
        "reply_prompt",
        "visual_idea",
        "first_30m_playbook",
        "x_archetype",
        "recommended_format",
        "core_debate",
    ):
        assert removed_key not in joined_prompts

    # Confirm full technical input context and internal verification rationale are preserved
    assert "Top Terms:" in joined_prompts
    assert "Thesis:" in joined_prompts
    assert "Domain:" in joined_prompts
    assert '"rationale"' in joined_prompts

    out2 = payload["output_2_database_viral_matches"]
    assert out2["has_viral_db_matches"] == "YES"
    m0 = out2["matched_database_items"][0]
    assert m0["match_type"] == "adjacent"
    assert m0["llm_verified"] is True
    for removed_field in ("llm_rationale", "llm_x_hook", "llm_sniper_reply", "llm_reply_prompt", "llm_visual_idea"):
        assert removed_field not in m0

    picks = out2["previral_standalone_picks"]
    assert len(picks) == 1
    assert picks[0]["composite_id"] == "ai_software_stack:1"
    assert picks[0]["scoring_mode"] == "llm"
    assert picks[0]["x_virality_score"] == 88.0
    assert "Separating prefill and decode" in picks[0]["why_it_matters"]
    for removed_field in (
        "x_hook",
        "sniper_reply_angle",
        "reply_prompt",
        "visual_idea",
        "x_archetype",
        "recommended_format",
        "first_30m_playbook",
    ):
        assert removed_field not in picks[0]
    assert "Output 2B: Pre-Viral Standalone X Picks" in md


def test_hn_domain_queries_capture_niche_stories_and_deduplicate() -> None:
    seen_params: list[dict[str, Any]] = []
    now_unix = int(datetime.now(timezone.utc).timestamp()) - 3600

    class FakeHNSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> DummyResponse:
            p = dict(params or {})
            seen_params.append(p)
            q = p.get("query")
            if not q:
                return DummyResponse(
                    200,
                    {
                        "hits": [
                            {
                                "objectID": "1",
                                "title": "General frontpage story",
                                "url": "https://example.com/general-1",
                                "points": 200,
                                "num_comments": 50,
                                "created_at_i": now_unix,
                            }
                        ]
                    },
                )
            if q == "tsmc":
                return DummyResponse(
                    200,
                    {
                        "hits": [
                            {
                                "objectID": "2",
                                "title": "TSMC CoWoS-L thermal warpage report",
                                "url": "https://example.com/tsmc-cowos",
                                "points": 8,
                                "num_comments": 4,
                                "created_at_i": now_unix,
                            },
                            # Duplicate of general story to test URL dedup
                            {
                                "objectID": "1",
                                "title": "General frontpage story",
                                "url": "https://example.com/general-1?utm_source=hn",
                                "points": 200,
                                "num_comments": 50,
                                "created_at_i": now_unix,
                            },
                        ]
                    },
                )
            return DummyResponse(200, {"hits": []})

    sigs, st = collect_hacker_news(
        FakeHNSession(),
        domain_queries=["tsmc", "quantum"],
        domain_min_points=5,
    )
    assert st.status == "ok"
    assert len(sigs) == 2
    assert any("TSMC CoWoS-L" in s.title for s in sigs)
    # Confirm single-term Algolia query params (no boolean OR)
    queries_sent = [p.get("query") for p in seen_params if "query" in p]
    assert queries_sent == ["tsmc", "quantum"]


def test_dual_llm_provider_failover_and_header_auth() -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    class FakeSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> DummyResponse:
            calls.append((url, headers))
            if "openrouter.ai" in url:
                return DummyResponse(503, {"error": "overloaded"})
            return DummyResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "internal chain of thought", "thought": True},
                                    {"text": '{"is_true_match": true, "match_type": "direct"}'},
                                ]
                            }
                        }
                    ]
                },
            )

    client = DualLLMClient(
        provider="openrouter",
        fallback_provider="gemini",
        openrouter_api_key="or_test",
        openrouter_model="deepseek/deepseek-v4-flash",
        gemini_api_key="gem_test_secret",
        gemini_model="gemini-3.5-flash-lite",
        session=FakeSession(),
        max_retries=1,
    )
    res = client.generate_json("sys", "usr")
    assert res == {"is_true_match": True, "match_type": "direct"}
    assert len(calls) == 2
    gem_url, gem_headers = calls[1]
    assert "gemini-3.5-flash-lite:generateContent" in gem_url
    assert "key=" not in gem_url  # Never leak API key in query string
    assert gem_headers["x-goog-api-key"] == "gem_test_secret"


def test_hn_collector_uses_search_by_date_and_reports_http_error() -> None:
    seen_urls: list[str] = []

    class FakeErrSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> DummyResponse:
            seen_urls.append(url)
            return DummyResponse(403, text="Forbidden")

    sigs, st = collect_hacker_news(FakeErrSession())
    assert sigs == []
    assert st.status == "error"
    assert "403" in st.detail
    assert "search_by_date" in seen_urls[0]


def test_daemon_survives_pipeline_exception(tmp_path) -> None:
    configs = _build_three_bot_dbs(tmp_path)
    watcher = MultiDBStateWatcher(configs, StateStore(str(tmp_path / "state.db")))
    reasons: list[str] = []

    def flaky_callback(reason: str) -> None:
        reasons.append(reason)
        if len(reasons) == 1:
            raise RuntimeError("Simulated transient outage")

    hb = str(tmp_path / "heartbeat.txt")
    run_autonomous_daemon(
        pipeline_callback=flaky_callback,
        watcher=watcher,
        schedule_interval_minutes=1,
        db_watch_poll_seconds=1,
        heartbeat_path=hb,
        max_cycles=1,
    )
    assert reasons == ["startup"]
    assert os.path.isfile(hb)


def test_readonly_snapshot_reader_does_not_mutate_db(tmp_path) -> None:
    db_file = str(tmp_path / "ro_test.db")
    _create_hw_or_deeptech_db(db_file, [])
    with open_readonly_sqlite(db_file) as conn:
        try:
            conn.execute("DELETE FROM items")
            assert False, "Expected OperationalError on read-only connection"
        except sqlite3.OperationalError:
            pass
