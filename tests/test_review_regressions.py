"""Regression tests for the loopholes found while reviewing PR #27 and PR #28.

Everything runs offline: LLM answers and embedding cosines are synthetic.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import numpy as np
import pytest
import requests

from src.db_bridge import load_bot_db_items
from src.external_collectors import canonicalize_url, collect_hacker_news
from src.llm_client import DualLLMClient
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, SourceDBConfig
from src.previral_x import (
    PARTNERSHIP_NEWS_RE,
    PR_FLUFF_RE,
    QUANT_BENCHMARK_RE,
    _extract_entities_and_cashtags,
    _score_source_asymmetry,
    _story_lead,
    select_previral_standalone_picks,
)
from src.researcher import run_pipeline
from src.scoring_backtest import _make_snapshot_signal_id, run_scoring_backtest
from src.similarity import EmbeddingEngine, compute_tfidf_sparse, weighted_lexical_overlap
from src.specialist_convergence import detect_specialist_convergence
from src.state_store import StateStore
from src.telegram_notifier import format_telegram_report_html
from src.trend_detector import detect_external_trends

NOW = datetime.now(timezone.utc)


def _iso(hours_ago: float, base: datetime = NOW) -> str:
    return (base - timedelta(hours=hours_ago)).isoformat()


def _item(idx: int, title: str, **kw: Any) -> BotDBItem:
    stamp = _iso(kw.pop("age", 5.0), kw.pop("base", NOW))
    fields: dict[str, Any] = {
        "bot_name": "ai_hardware",
        "url": f"https://pub{idx}.example/{idx}",
        "source": f"RSS / Outlet {idx}",
        "source_type": "rss",
        "domain": "Memory",
        "bottleneck_addressed": "",
        "specific_tech": "",
        "relevance_score": 9.0,
        "why_it_matters": "",
        "thesis": "",
        "raw_summary": title,
        **kw,
    }
    return BotDBItem(
        item_id=idx,
        composite_id=f"{fields['bot_name']}:{idx}",
        title=title,
        published_at=stamp,
        created_at=stamp,
        **fields,
    )


def _signal(idx: Any, platform: str, title: str, url: str, **kw: Any) -> ExternalSignal:
    return ExternalSignal(
        signal_id=f"{platform}_{idx}",
        platform=platform,
        source_name=platform,
        url=url,
        title=title,
        summary=kw.pop("summary", ""),
        published_at_utc=_iso(5.0),
        fetched_at_utc=NOW.isoformat(),
        age_hours=5.0,
        **{"score": 200.0, "comments": 50.0, **kw},
    )


class _Response:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status_code = status
        self.ok = status == 200
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> Any:
        return self._payload


def _llm(answer: Callable[[str], str]) -> DualLLMClient:
    class Session:
        def post(self, url: str, headers: Any = None, json: Any = None, timeout: int = 60) -> _Response:
            return _Response({"choices": [{"message": {"content": answer(json["messages"][1]["content"])}}]})

    return DualLLMClient(provider="openrouter", openrouter_api_key="k", session=Session(), max_retries=1)


class _Embedder:
    """Returns the vector whose key occurs in the text."""

    enabled = True

    def __init__(self, vectors: dict[str, list[float]], default: list[float]) -> None:
        self.vectors, self.default = vectors, default

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
        rows = [next((v for k, v in self.vectors.items() if k in t), self.default) for t in texts]
        return np.asarray(rows, dtype=np.float32), "synthetic"


def _at(cosine: float, axis: int = 1, dims: int = 5) -> list[float]:
    """Unit vector at `cosine` to the first axis."""
    vec = [0.0] * dims
    vec[0], vec[axis] = cosine, math.sqrt(1.0 - cosine * cosine)
    return vec


ORIGIN = _at(1.0)
ELSEWHERE = [0.0, 0.0, 0.0, 0.0, 1.0]


def _bot_db(path: Any, rows: list[dict[str, Any]]) -> SourceDBConfig:
    cols = (
        "url", "title", "source", "source_type", "published_at", "category", "hardware_domain",
        "bottleneck_addressed", "specific_tech", "relevance_score", "why_it_matters",
        "ai_revolution_thesis", "raw_summary", "created_at",
    )
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(cols)})")
        conn.executemany(
            f"INSERT INTO items ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [tuple(r.get(c, "") for c in cols) for r in rows],
        )
    return SourceDBConfig("ai_hardware", str(path))


# --- Track 2A -----------------------------------------------------------------------------------


def _pair_case(verdict: Callable[[str], str]) -> dict[str, Any]:
    """One GitHub item that is on GitHub trending itself and has its own Hacker News thread."""
    url = "https://github.com/acme/fastspec"
    item = _item(1, "fastspec: speculative decoding engine", url=url, source="GitHub / acme", source_type="github")
    trends = [
        ExternalTrendCluster(
            cluster_id=cid, label=title, signals=[_signal(cid, platform, title, link)], platforms=[platform],
            trend_score=65.0, evidence_confidence=0.8, centroid_embedding=vec, centroid_backend="synthetic",
        )
        for cid, platform, title, link, vec in (
            ("own_page", "github", "acme/fastspec speculative decoding engine", url, _at(0.97)),
            ("hn_thread", "hacker_news", "Speculative decoding at 3x explained", "https://acme.dev/blog", _at(0.86, 2)),
        )
    ]
    llm = _llm(lambda prompt: verdict(prompt.split("ARCHIVED")[0]))
    return match_db_items_to_external_trends(trends, [item], embedding_engine=_Embedder({}, ORIGIN), llm_client=llm)


def test_exact_link_does_not_hide_a_real_cross_platform_match() -> None:
    out = _pair_case(lambda _trend: '{"is_true_match": true}')
    matches = out["matched_database_items"]
    assert [(m["matched_cluster_id"], m["corroboration_type"]) for m in matches] == [("hn_thread", "cross_source")]


def test_rejected_or_failed_look_alike_falls_back_to_the_exact_link() -> None:
    for answer_for_thread in ('{"is_true_match": false}', '{"oops": 1}'):
        out = _pair_case(lambda trend: '{"is_true_match": true}' if "acme/fastspec" in trend else answer_for_thread)
        assert [m["matched_cluster_id"] for m in out["matched_database_items"]] == ["own_page"]
        assert out["llm_verification_failures"] == []  # accepted, so it is not listed as held as well


def test_part_of_a_compound_matches_whole_words_only() -> None:
    _, idf, sets = compute_tfidf_sparse(
        ["CoWoS-L reticle limit", "TSMC CoWoS capacity", "Self-driving fleet", "Self-attention layer", "GPT-2 rerun", "GPT-6 leak"]
    )
    assert weighted_lexical_overlap(sets[0], sets[1], idf)[1] == ["cowos"]
    assert weighted_lexical_overlap(sets[2], sets[3], idf)[1] == []
    assert weighted_lexical_overlap(sets[4], sets[5], idf)[1] == []


def test_future_dated_rows_are_not_loaded(tmp_path) -> None:
    conference = (NOW + timedelta(days=70)).strftime("%B %Y")
    cfg = _bot_db(
        tmp_path / "b.db",
        [
            {"url": "https://c.example/1", "title": "Workshop call for papers", "published_at": conference, "relevance_score": 9.0},
            {"url": "https://c.example/2", "title": "Fresh story", "published_at": _iso(2), "relevance_score": 9.0},
        ],
    )
    items, status = load_bot_db_items(cfg)
    assert (status, [i.title for i in items]) == ("ok", ["Fresh story"])


# --- Output 1 -----------------------------------------------------------------------------------


def _trends(tmp_path: Any, signals: list[ExternalSignal], cosines: np.ndarray) -> list[ExternalTrendCluster]:
    root = np.linalg.cholesky(cosines + 1e-9 * np.eye(len(cosines)))

    class Engine:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return root[: len(texts)].astype(np.float32), "synthetic"

    return detect_external_trends(signals, StateStore(str(tmp_path / "s.db")), embedding_engine=Engine(), top_n=None)


def test_repos_of_one_hugging_face_release_are_one_trend_and_one_source(tmp_path) -> None:
    repos = [
        "Qwen/Qwen4-32B", "Qwen/Qwen4-32B-Instruct", "Qwen/Qwen4-8B", "unsloth/Qwen4-32B-GGUF",
        "mlx-community/Qwen4-32B-4bit", "mistralai/Mistral-Small-5",
    ]
    cos = np.full((6, 6), 0.86)
    cos[5, :] = cos[:, 5] = 0.30
    np.fill_diagonal(cos, 1.0)
    signals = [_signal(r, "hf_trending_models", f"HF Model {r}", f"https://huggingface.co/{r}", summary=r) for r in repos]
    clusters = _trends(tmp_path, signals, cos)
    assert sorted(len(c.signals) for c in clusters) == [1, 5]
    assert {c.effective_evidence_count for c in clusters} == {1.0}


def test_velocity_baseline_ignores_the_current_run(tmp_path) -> None:
    signals = [_signal(i, "hacker_news", f"story {i}", f"https://n.example/{i}", score=40.0 + 17 * i) for i in range(16)]
    detect_external_trends(signals, StateStore(str(tmp_path / "s.db")), top_n=None)
    assert [s.velocity_z_score for s in signals] == [None] * 16


def test_equal_engagement_gets_an_equal_score(tmp_path) -> None:
    signals = [_signal(i, "hacker_news", f"unrelated topic{i} number{i}", f"https://n.example/{i}") for i in range(6)]
    clusters = detect_external_trends(signals, StateStore(str(tmp_path / "s.db")), top_n=None)
    assert len(clusters) == 6
    assert len({c.trend_score for c in clusters}) == 1


def test_hacker_news_collector_reads_the_whole_window() -> None:
    """Results come newest first. The biggest story of the window is 40 hours old and sits on page 3."""
    now = time.time()
    stories = [
        {"objectID": str(i), "title": f"story {i}", "url": f"https://n.example/{i}", "points": 25, "num_comments": 1,
         "created_at_i": now - i * 600}
        for i in range(240)
    ]
    stories[239].update(title="the big one", points=4000, num_comments=900)

    class Session:
        def get(self, _url: str, params: dict[str, Any], timeout: int) -> _Response:
            start = params.get("page", 0) * params["hitsPerPage"]
            return _Response({"hits": stories[start : start + params["hitsPerPage"]]})

    signals, status = collect_hacker_news(Session(), max_items=60)
    assert (status.status, len(signals)) == ("ok", 60)
    assert signals[0].title == "the big one"


# --- Track 2C cooldown --------------------------------------------------------------------------


T0 = datetime(2026, 12, 28, tzinfo=timezone.utc)
CROWDED_A = "TSMC CoWoS packaging capacity shortage worsens through 2027"
CROWDED_B = "CoWoS packaging bottleneck: TSMC capacity sold out for GPU makers"


def _story(idx: int, host: str, title: str, published_h: float, rel: float) -> BotDBItem:
    return _item(
        idx, title, url=f"https://{host}/story-{idx}", source=host, relevance_score=rel, base=T0, age=-published_h,
        bottleneck_addressed="CoWoS packaging capacity shortage", specific_tech="TSMC CoWoS advanced packaging",
    )


def _alerts(store: StateStore, items: list[BotDBItem], hour: float) -> int:
    return len(detect_specialist_convergence(items, state_store=store, now_utc=T0 + timedelta(hours=hour)))


def test_2c_alerts_when_a_new_publisher_replaces_one_that_aged_out(tmp_path) -> None:
    store = StateStore(str(tmp_path / "s.db"))
    items = [_story(1, "trendforce.com", CROWDED_A, -30, 9.0), _story(2, "digitimes.com", CROWDED_B, -4, 8.0)]
    assert _alerts(store, items, 0) == 1
    items.append(_story(3, "semianalysis.com", "Inside the TSMC CoWoS packaging capacity crunch and who loses", 20, 9.5))
    assert _alerts(store, items, 24) == 1


def test_2c_stays_quiet_when_follow_ups_outlive_the_originals(tmp_path) -> None:
    store = StateStore(str(tmp_path / "s.db"))
    items = [_story(1, "trendforce.com", CROWDED_A, -40, 8.0), _story(2, "digitimes.com", CROWDED_B, -40, 8.0)]
    assert _alerts(store, items, 0) == 1
    items.append(_story(4, "trendforce.com", "TSMC CoWoS packaging capacity shortage: new quarterly numbers", 4, 9.0))
    assert _alerts(store, items, 5) == 0
    items.append(_story(5, "digitimes.com", "CoWoS packaging bottleneck now hits TSMC GPU customers harder", 9, 9.0))
    assert _alerts(store, items, 10) == 0


# --- Tickers, metrics and sources ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Deep learning model detects wet AMD from OCT retina scans after training on 120,000 images", []),
        ("AMD EPYC servers speed up retinal image analysis for macular degeneration", ["$AMD"]),
        ("Vera C. Rubin Observatory alert pipeline runs AI inference on 10 million events a night", []),
        ("Vera Rubin NVL144 enters full production", ["$NVDA"]),
        ("Rubin CPX targets million-token context", ["$NVDA"]),
        ("Hybrid bonding reaches a 5 micron pitch", []),
        ("Micron ships HBM4E samples", ["$MU"]),
        ("Rust moves to a faster release cadence", []),
        ("Synopsys and Cadence lose EDA licenses", ["$SNPS", "$CDNS"]),
        ("Open model for threat intel teams", []),
        ("Intel 18A yields pass 70%", ["$INTC"]),
        ("32B model fine-tuned on a single Tesla T4", []),
        ("Tesla opens Optimus orders", ["$TSLA"]),
        ("Second-order Blackwell dominance of experiments", []),
    ],
)
def test_company_names_that_are_also_ordinary_words(text: str, expected: list[str]) -> None:
    assert _extract_entities_and_cashtags(text.lower())[1] == expected


def test_a_year_before_us_is_not_a_metric() -> None:
    assert QUANT_BENCHMARK_RE.findall("New 2026 US export rules") == []
    assert QUANT_BENCHMARK_RE.findall("p99 drops to 40 us") == ["40 us"]


def test_only_the_journals_count_as_science_and_nature() -> None:
    points = {
        source: _score_source_asymmetry(_item(1, "t", source=source))[0]
        for source in ("RSS / Ars Technica Science", "RSS / Science Robotics", "Nature")
    }
    assert points == {"RSS / Ars Technica Science": 5.0, "RSS / Science Robotics": 9.0, "Nature": 9.0}


# --- Track 2B: PR filter ------------------------------------------------------------------------


ANNOUNCEMENT = "announced a strategic partnership with TSMC to expand interposer packaging capacity by 30% at 3 nm."


@pytest.mark.parametrize(
    "stored",
    [
        "Tags: chips, packaging | Author: J. Smith | Summary: Acme today {}",
        "Author: Jane Smith. Tags: chips, U.S. policy, Node.js. Acme today {}",
        "Acme Inc. today {}",
        "SAN JOSE, Calif., Dec. 30, 2026 /PRNewswire/ -- Acme today {}",
        "<p>Dec. 30, 2026</p><p>Acme today {}</p>",
    ],
)
def test_pr_filter_reads_the_story_and_not_the_byline(stored: str) -> None:
    assert PARTNERSHIP_NEWS_RE.search(_story_lead(stored.format(ANNOUNCEMENT)))


def test_pr_filter_spares_footers_and_passing_mentions() -> None:
    for text in (
        "Measured interposer yield rose 30% at 3 nm. Register for our strategic partnership webinar.",
        "Google released Gemma 5, an open 31B model, and we collaborate with Google on the integration.",
        "The stack ran 41% cooler, the lab said in a press release.",
    ):
        assert not PARTNERSHIP_NEWS_RE.search(_story_lead(text))


def test_pr_filter_knows_common_headline_forms() -> None:
    for title in ("Acme and Initech partner to speed up chip design", "Acme expands collaboration with Initech", "Acme joins forces with Initech"):
        assert PR_FLUFF_RE.search(title)
    for title in ("Data-parallel training partitions a 3 nm accelerator", "An AI sparring partner for table tennis"):
        assert not PR_FLUFF_RE.search(title)


# --- Track 2B: scoring and alerts ---------------------------------------------------------------


def _quant(*items: BotDBItem, cosine: float = 0.0, **kw: Any) -> dict[int, dict[str, Any]]:
    """Picks by id for items titled `One ..`, `Two ..`, `Three ..`; `cosine` is to the first one."""
    engine = _Embedder({"One": ORIGIN, "Two": _at(cosine), "Three": _at(cosine, 2)}, ELSEWHERE)
    picks = select_previral_standalone_picks(
        list(items), embedding_engine=engine, min_quant_score=0.0, cohort_z_min=0.0, max_picks=9, **kw
    )
    return {p["db_item_id"]: p for p in picks}


def _convergence(picks: dict[int, dict[str, Any]]) -> dict[int, tuple[int, float]]:
    return {i: (p["convergence_count"], p["x_signal_breakdown"]["convergence"]) for i, p in sorted(picks.items())}


def test_category_labels_score_nothing() -> None:
    labels = ("compute", "memory bandwidth", "interconnect", "power", "thermal", "quantization")
    scores = {_quant(_item(1, "One part enters pilot use", bottleneck_addressed=lab))[1]["quant_previral_score"] for lab in labels}
    assert len(scores) == 1


def test_a_confirmation_between_two_outlets_is_paid_once() -> None:
    first = _item(1, "One HBM4 stack runs 41% cooler", relevance_score=9.5)
    second = _item(2, "Two labs report a cooler HBM4 stack", bot_name="frontier_deeptech")
    # Below the 0.86 dedup cut-off both stay in the pool, because they may still be two distinct stories.
    assert _convergence(_quant(first, second, cosine=0.81)) == {1: (2, 11.0), 2: (2, 0.0)}


def test_one_publisher_is_one_source() -> None:
    papers = [
        _item(i, f"{n} chiplet link paper", url=f"https://arxiv.org/abs/2612.0000{i}", source=f"arXiv / {cat}")
        for i, (n, cat) in enumerate((("One", "cs.AR"), ("Two", "cs.LG"), ("Three", "cs.DC")), start=1)
    ]
    assert _convergence(_quant(*papers, cosine=0.8)) == {1: (1, 0.0), 2: (1, 0.0), 3: (1, 0.0)}
    feeds = [
        _item(1, "One foundry update", url="https://www.trendforce.com/a", source="RSS / TrendForce News"),
        _item(2, "Two foundry updates", url="https://www.trendforce.com/b", source="Web / TrendForce Semiconductors", bot_name="frontier_deeptech"),
    ]
    assert _convergence(_quant(*feeds, cosine=0.8)) == {1: (1, 0.0), 2: (1, 0.0)}


def test_llm_sees_which_candidates_may_repeat_a_story(tmp_path) -> None:
    store = StateStore(str(tmp_path / "s.db"))
    prompts: list[str] = []
    llm = _llm(lambda prompt: prompts.append(prompt) or '{"picks": []}')
    sent = _item(1, "One HBM4 stack runs 41% cooler")
    assert list(_quant(sent, state_store=store)) == [1]
    follow_ups = [_item(2, "Two outlets on the HBM4 stack"), _item(3, "Three labs on the HBM4 stack")]
    _quant(*follow_ups, cosine=0.9 * 0.9, state_store=store, llm_client=llm)
    assert prompts[0].count("Similar alert already sent: One HBM4 stack runs 41% cooler") == 2

    prompts.clear()
    _quant(_item(4, "One new result"), _item(5, "Two reports on it"), cosine=0.81, llm_client=llm)
    assert "Possibly the same story as: ai_hardware:5" in prompts[0]
    assert "Possibly the same story as: ai_hardware:4" in prompts[0]


# --- LLM outage and Telegram delivery -----------------------------------------------------------


def _run(tmp_path: Any, rows: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    path = tmp_path / "hw.db"
    cfg = SourceDBConfig("ai_hardware", str(path)) if path.exists() else _bot_db(path, rows)
    payload, _ = run_pipeline(
        db_configs=[cfg],
        state_db_path=str(tmp_path / "s.db"),
        output_json_path=str(tmp_path / "r.json"),
        dashboard_md_path=str(tmp_path / "d.md"),
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        market_catalysts_override=[],
        trigger_reason="test",
        **{"llm_client": DualLLMClient(provider="none"), "external_signals_override": [], **kw},
    )
    return payload


GLASS = {
    "url": "https://semiengineering.com/glass-core", "source": "RSS / Semiconductor Engineering", "source_type": "rss",
    "title": "Glass Core Interposer Cuts TSMC CoWoS-L Warpage 35% in Wafer Tests", "published_at": _iso(3),
    "created_at": _iso(3), "bottleneck_addressed": "Thermomechanical warpage cliff in reticle-scale panels",
    "specific_tech": "Glass core interposer", "relevance_score": 9.4,
    "raw_summary": "Test vehicles verify 35% lower warpage on glass core interposers.",
}


def test_digest_says_when_no_llm_checked_a_pick(tmp_path) -> None:
    """An item held by Track 2A stays eligible for Track 2B. The digest must not call it unpublished there."""
    thread = _signal(
        1, "hacker_news", "TSMC CoWoS-L interposer warpage outlook", "https://n.example/1",
        summary="Debate over CoWoS-L interposer warpage and glass core interposer substrates.",
    )
    payload = _run(tmp_path, [GLASS], llm_client=_llm(lambda _p: '{"error": "overloaded"}'), external_signals_override=[thread])
    out = payload["output_2_database_viral_matches"]
    assert [f["url"] for f in out["llm_verification_failures"]] == [GLASS["url"]]
    assert [p["url"] for p in out["previral_standalone_picks"]] == [GLASS["url"]]
    digest = format_telegram_report_html(payload)
    assert "Held out of this track only" in digest
    assert "LLM down, not checked" in digest

    payload["llm_chain"] = "none (deterministic)"  # nobody expects a check when no LLM is configured
    assert "not checked" not in format_telegram_report_html(payload)


class _Telegram:
    def __init__(self, state: str) -> None:
        self.state, self.received = state, ""

    def post(self, _url: str, json: dict[str, Any], timeout: int) -> _Response:
        if self.state == "down":
            raise requests.ConnectionError("unreachable")
        if self.state == "rejects html" and json.get("parse_mode") == "HTML":
            return _Response({"description": "can't parse entities"}, 400)
        self.received += json["text"]
        return _Response({"ok": True})


@pytest.fixture
def telegram_on(monkeypatch) -> None:
    for key, value in {
        "TELEGRAM_BOT_TOKEN": "1:T", "TELEGRAM_CHAT_ID": "9", "SEND_TELEGRAM_DOCUMENTS": "false", "ENABLE_TELEGRAM_NOTIFY": "true",
    }.items():
        monkeypatch.setenv(key, value)


@pytest.mark.usefixtures("telegram_on")
def test_alerts_survive_a_failed_delivery(tmp_path) -> None:
    def received(state: str) -> bool:
        telegram = _Telegram(state)
        _run(tmp_path, [GLASS], telegram_session=telegram)
        return "Glass Core Interposer" in telegram.received

    assert [received("down"), received("up"), received("up")] == [False, True, False]
    StateStore(str(tmp_path / "s.db")).forget_alerts_since("")
    # Rejected formatting is sent as plain text. Otherwise the same digest would fail in every cycle.
    assert [received("rejects html"), received("up")] == [True, False]


@pytest.mark.usefixtures("telegram_on")
def test_digest_lists_track2a_matches_the_reader_has_not_seen_first(tmp_path) -> None:
    """Telegram shows 6 matches per digest. Nine stay relevant, so the last three must not stay hidden."""
    topics = (
        "HBM4 hybrid bonding stack", "glass interposer warpage", "silicon photonics transceiver", "neutral atom qubit decoder",
        "immersion cooling manifold", "speculative decoding throughput", "gallium nitride rectifier", "perovskite tandem cell",
        "humanoid actuator torque",
    )
    rows = [
        {"url": f"https://lab{i}.example/{i}", "source": "RSS / Lab", "title": f"{topic} measured", "published_at": _iso(100),
         "created_at": _iso(100), "specific_tech": topic, "relevance_score": 9.0}
        for i, topic in enumerate(topics)
    ]
    threads = [_signal(i, "hacker_news", f"{topic} explained", f"https://n.example/{i}") for i, topic in enumerate(topics)]

    def digest(state: str = "up") -> list[tuple[str, int]]:
        telegram = _Telegram(state)
        _run(tmp_path, rows, external_signals_override=threads, telegram_session=telegram)
        return [(icon, int(idx)) for icon, idx in re.findall(r"(🆕|🎯) <b>\[ai_hardware #(\d+) ", telegram.received)]

    assert digest("down") == []  # never arrived, so nothing counts as seen
    first, second, third = digest(), digest(), digest()
    assert [icon for icon, _ in first] == ["🆕"] * 6
    assert [icon for icon, _ in second] == ["🆕"] * 3 + ["🎯"] * 3
    assert {idx for _, idx in first + second} == set(range(1, 10))
    assert [icon for icon, _ in third] == ["🎯"] * 6


def test_a_hanging_llm_cannot_block_the_run_for_hours(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr("time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    class Hanging:
        def post(self, *_args: Any, timeout: int, **_kw: Any) -> None:
            clock[0] += timeout
            raise requests.ReadTimeout("read timed out")

    llm = DualLLMClient(provider="openrouter", openrouter_api_key="k", session=Hanging(), max_retries=3)
    assert [llm.generate_json("s", "u") for _ in range(40)] == [None] * 40
    assert clock[0] < 10 * 60
    assert "no answer for 6 min" in llm.last_error
    clock[0] += 600
    assert llm.has_available_provider()


def test_default_approval_bar_can_reject(tmp_path) -> None:
    """The worst case the other gates let through (LLM 72, quant 48) blends to 68.4, so a bar of 65 rejected nothing."""
    middling = {**GLASS, "title": "Glass core interposer cuts warpage", "raw_summary": "", "relevance_score": 8.0}

    def picks(llm_score: int, folder: str) -> list[dict[str, Any]]:
        (tmp_path / folder).mkdir()
        answer = json.dumps({"picks": [{"composite_id": "ai_hardware:1", "x_virality_score": llm_score}]})
        payload = _run(tmp_path / folder, [middling], llm_client=_llm(lambda _p: answer))
        return payload["output_2_database_viral_matches"]["previral_standalone_picks"]

    assert picks(72, "weak") == []
    assert 48.0 <= picks(85, "strong")[0]["quant_previral_score"] <= 70.0


# --- Backtest -----------------------------------------------------------------------------------


def _snapshot(store: StateStore, platform: str, url: str, days_ago: float, total: float) -> None:
    store.record_snapshot(
        signal_id=_make_snapshot_signal_id(platform, canonicalize_url(url)), platform=platform,
        observed_at_utc=_iso(24 * days_ago), score=total, comments=0.0, shares=0.0,
        engagement_total=total, engagement_rate_per_hour=1.0,
    )


def _backtest_row(url: str, source: str, days_ago: float = 5.0, title: str = "story") -> dict[str, Any]:
    stamp = _iso(24 * days_ago)
    return {"url": url, "source": source, "title": title, "published_at": stamp, "created_at": stamp, "relevance_score": 8.0, "raw_summary": title}


def test_backtest_counts_only_engagement_won_after_the_bot_found_the_story(tmp_path) -> None:
    store = StateStore(str(tmp_path / "s.db"))
    cases = {  # url: (source, platform, engagement over time, expected win)
        "https://a.example/already-big-on-hn": ("Hacker News / top+best", "hacker_news", (880, 900), None),
        "https://a.example/found-early-on-hn": ("Hacker News / newest", "hacker_news", (25, 900), 875.0),
        "https://github.com/o/famous-repo": ("RSS / Blog", "github", (5000, 5400), None),
        "https://github.com/o/new-repo": ("RSS / Blog", "github", (100, 900), 800.0),
        "https://b.example/post": ("RSS / Blog", "hacker_news", (300,), 300.0),
    }
    for url, (_source, platform, totals, _won) in cases.items():
        for step, total in enumerate(totals):
            _snapshot(store, platform, url, 4 - step, total)
    cfg = _bot_db(tmp_path / "b.db", [_backtest_row(url, source) for url, (source, *_rest) in cases.items()])
    result = run_scoring_backtest([cfg], str(tmp_path / "s.db"), min_quant_floor=101.0)["snapshot_proxy_backtest"]
    won = {b["url"]: b["max_external_engagement"] for b in result["missed_breakouts_below_floor"]}
    assert won == {url: expected for url, (*_rest, expected) in cases.items() if expected}


def test_backtest_uses_stored_embeddings_and_the_live_thresholds(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("requests.Session.post", lambda *_a, **_k: pytest.fail("the backtest must not call the API"))
    titles = [f"story {i} about hbm" for i in range(4)]
    cfg = _bot_db(tmp_path / "b.db", [_backtest_row(f"https://o{i}.example/{i}", f"RSS / O{i}", title=t) for i, t in enumerate(titles)])
    items, _ = load_bot_db_items(cfg)

    def convergence_points(mu: float, sigma: float) -> float:
        path = str(tmp_path / f"s{mu}.db")
        store = StateStore(path)
        engine = EmbeddingEngine(state_store=store, enable_embeddings=True)
        root = np.linalg.cholesky(np.full((4, 4), 0.80) + 0.20 * np.eye(4))
        keys = engine._cache_keys([i.match_text() for i in items])
        store.save_cached_embeddings(engine.openrouter_model, {k: v.tolist() for k, v in zip(keys, root)})
        store.update_similarity_calibration(engine.openrouter_model, 4, mu, sigma, 1000)
        _snapshot(store, "hacker_news", items[0].url, 4, 300)
        result = run_scoring_backtest([cfg], path)["snapshot_proxy_backtest"]
        assert result["items_with_stored_embedding"] == 4
        lift = result["component_lift"]["convergence"]
        return lift["hit_mean"] + lift["miss_mean"]

    # The four outlets agree at cosine 0.80: one story on a quiet model, plain background on a crowded one.
    assert convergence_points(0.43, 0.10) > 0.0
    assert convergence_points(0.80, 0.03) == 0.0


def test_backtest_covers_more_than_the_newest_2000_rows(tmp_path) -> None:
    rows = [_backtest_row(f"https://z.example/{i}", "RSS / Z", days_ago=28 - i / 100, title=f"s{i}") for i in range(2500)]
    result = run_scoring_backtest([_bot_db(tmp_path / "b.db", rows)], str(tmp_path / "s.db"))
    assert result["snapshot_proxy_backtest"]["evaluated_items"] == 2500
