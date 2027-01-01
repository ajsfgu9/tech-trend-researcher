"""Regression tests for the loopholes found while reviewing PR #27 and PR #28,
plus dual-cadence 10-minute delta alerts, periodic 2-4 hour full ranked digests,
and Output 1 signed acceleration, causal-layer ordering, and 14d historical scaling.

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

from src import external_collectors
from src.db_bridge import DB_FUTURE_TIMESTAMP_SKEW_HOURS, load_bot_db_items
from src.external_collectors import canonicalize_url, collect_hacker_news
from src.llm_client import DualLLMClient
from src.market_taxonomy import (
    _is_amd_company_mention,
    _is_cadence_company_mention,
    _is_nvidia_rubin_mention,
    _mentions_name,
)
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, MarketCatalyst, SourceDBConfig
from src.polymarket_and_catalyst import retrieve_catalyst_db_context
from src.previral_x import (
    PARTNERSHIP_NEWS_RE,
    PR_FLUFF_RE,
    QUANT_BENCHMARK_RE,
    _story_lead,
    select_previral_standalone_picks,
)
from src.researcher import _is_known_trend, _output1_trend_keys, run_pipeline
from src.scoring_backtest import _make_snapshot_signal_id, run_scoring_backtest
from src.similarity import EmbeddingEngine, compute_tfidf_sparse, weighted_lexical_overlap
from src.specialist_convergence import detect_specialist_convergence
from src.state_store import StateStore
from src.telegram_notifier import format_telegram_report_html
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import _causal_layer_order_factor, detect_external_trends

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
        published_at_utc=kw.pop("published_at_utc", _iso(5.0)),
        fetched_at_utc=kw.pop("fetched_at_utc", NOW.isoformat()),
        age_hours=kw.pop("age_hours", 5.0),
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
        assert out["llm_verification_failures"] == []


def test_compound_stem_matching_blocks_generic_collisions_but_links_technical_siblings() -> None:
    _, idf, sets = compute_tfidf_sparse(
        [
            "CoWoS-L reticle limit",
            "TSMC CoWoS capacity",
            "CoWoS-S interposer supply",
            "Self-driving fleet",
            "Self-attention layer",
            "GPT-2 rerun",
            "GPT-6 leak",
        ]
    )
    assert weighted_lexical_overlap(sets[0], sets[1], idf)[1] == ["cowos"]
    assert weighted_lexical_overlap(sets[0], sets[2], idf)[1] == ["cowos"]
    assert weighted_lexical_overlap(sets[3], sets[4], idf)[1] == []
    assert weighted_lexical_overlap(sets[5], sets[6], idf)[1] == []


@pytest.mark.parametrize(
    ("text_a", "text_b", "shared"),
    [
        ("State-of-the-art protein folding", "State-space layers in Mamba", []),
        ("Error-prone PCR kit", "Error-corrected logical qubits", []),
        ("Llama-2 watermark study", "Llama-4 decoding cost", []),
        ("Type-C docking station", "Type-N wafer cracks", []),
        ("HBM4-based racks", "HBM4-class stacks", ["hbm4"]),
        ("Solid-state cells reach 500 Wh/kg", "All-solid-state pilot line opens", ["solid"]),
        ("Blackwell-Ultra racks", "Blackwell-based clusters", ["blackwell"]),
        ("CoWoS-L warpage", "CoWoS-L warpage", ["cowos-l", "warpage"]),
    ],
)
def test_two_compounds_share_specific_technical_stems_only(text_a: str, text_b: str, shared: list[str]) -> None:
    _, idf, sets = compute_tfidf_sparse([text_a, text_b])
    assert sorted(weighted_lexical_overlap(sets[0], sets[1], idf)[1]) == shared


def test_local_time_stamps_reach_catalysts_and_convergence_with_their_real_age() -> None:
    """A story from Seoul, stamped 9 hours ahead of UTC and stored 5 hours ago. Track 2B keeps its 2-hour guard."""

    def check(stored_h: float, **kw: Any) -> tuple[bool, float | None, str]:
        ahead = _iso(-9)
        fresh, _, age, reason = resolve_item_freshness_utc(ahead, _iso(stored_h), "https://k.example/1", now_utc=NOW, **kw)
        return fresh, age, reason

    allowance = {"max_future_skew_hours": DB_FUTURE_TIMESTAMP_SKEW_HOURS}
    assert check(5) == (False, -9.0, "future_published_at")
    assert check(5, **allowance) == (True, 5.0, "ok")
    assert check(80, **allowance) == (False, 80.0, "older_than_window")

    stories = [_story(1, "trendforce.com", CROWDED_A, 0, 9.0), _story(2, "digitimes.com", CROWDED_B, 0, 8.0)]
    for story in stories:
        story.published_at, story.created_at = _iso(-9), _iso(5)
    assert len(detect_specialist_convergence(stories, now_utc=NOW)) == 1
    assert select_previral_standalone_picks(stories, min_quant_score=0.0, cohort_z_min=0.0, now_utc=NOW) == []
    shock = MarketCatalyst(
        "c1", "ticker_anomaly", "market_anomaly", "TSMC +9% on CoWoS packaging capacity", "https://q.example/TSM", NOW.isoformat(),
        ticker="TSM", company_name="TSMC", entity_aliases=["tsmc", "cowos"], domain_keywords=["packaging"],
        pct_change=9.0, return_z_score=4.0, catalyst_strength=80.0,
    )
    matches = retrieve_catalyst_db_context([shock], stories, now_utc=NOW)
    assert [m["published_age_hours"] for m in matches] == [5.0] * len(matches) != []


def test_future_dated_rows_reject_conferences_but_allow_asian_timezone_offsets(tmp_path) -> None:
    conference = (NOW + timedelta(days=70)).strftime("%B %Y")
    asia_naive = (NOW + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")
    cfg = _bot_db(
        tmp_path / "b.db",
        [
            {"url": "https://c.example/1", "title": "Workshop call for papers", "published_at": conference, "relevance_score": 9.0},
            {"url": "https://c.example/2", "title": "Fresh story", "published_at": _iso(2), "relevance_score": 9.0},
            {"url": "https://c.example/3", "title": "DIGITIMES Taiwan Fab Update", "published_at": asia_naive, "relevance_score": 9.0},
        ],
    )
    items, status = load_bot_db_items(cfg)
    assert status == "ok"
    assert {i.title for i in items} == {"Fresh story", "DIGITIMES Taiwan Fab Update"}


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


def test_output1_acceleration_is_signed_and_immune_to_4_minute_jitter(tmp_path) -> None:
    """True acceleration (`recent_rate - prev_rate`) requires >=30m between snapshots (so 4-minute
    runs never amplify short-interval noise), scores 0 on steady speed, positive on surge, and
    negative on stalling."""
    store = StateStore(str(tmp_path / "accel.db"))
    t0 = datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc)
    t_4m = t0 + timedelta(minutes=4)
    t_30m = t0 + timedelta(minutes=30)

    for sid in ("hacker_news_steady", "hacker_news_surge", "hacker_news_stall"):
        store.record_snapshot(sid, "hacker_news", t0.isoformat(), 100.0, 0.0, 0.0, 100.0, 20.0)

    s_4m = _signal("steady", "hacker_news", "Alpha steady story", "https://a.example/steady",
                   score=104.0, comments=0.0, age_hours=5.067, fetched_at_utc=t_4m.isoformat())
    c_4m = detect_external_trends([s_4m], store, top_n=None)[0]
    assert c_4m.max_delta_rate_per_hour is None

    s_steady = _signal("steady", "hacker_news", "Alpha steady optics", "https://a.example/steady",
                       score=110.0, comments=0.0, age_hours=5.5, fetched_at_utc=t_30m.isoformat())
    s_surge = _signal("surge", "hacker_news", "Beta surge photonics", "https://b.example/surge",
                      score=140.0, comments=0.0, age_hours=5.5, fetched_at_utc=t_30m.isoformat())
    s_stall = _signal("stall", "hacker_news", "Gamma stall ceramics", "https://c.example/stall",
                      score=100.0, comments=0.0, age_hours=5.5, fetched_at_utc=t_30m.isoformat())
    clusters = detect_external_trends([s_steady, s_surge, s_stall], store, top_n=None)
    by_label = {c.label: c for c in clusters}
    assert by_label["Alpha steady optics"].max_delta_rate_per_hour == pytest.approx(0.0, abs=0.05)
    assert by_label["Beta surge photonics"].max_delta_rate_per_hour > 50.0
    assert by_label["Gamma stall ceramics"].max_delta_rate_per_hour < -15.0
    assert (
        by_label["Beta surge photonics"].trend_score
        > by_label["Alpha steady optics"].trend_score
        > by_label["Gamma stall ceramics"].trend_score
    )


@pytest.mark.parametrize("platform", ["hf_trending_models", "hf_trending_spaces", "techmeme", "market_anomaly", "polymarket"])
def test_a_score_that_states_a_level_fades_only_when_it_drops(tmp_path, platform: str) -> None:
    store = StateStore(str(tmp_path / "s.db"))
    later = (NOW + timedelta(hours=1)).isoformat()
    levels = {"holds": 100.0, "doubles": 200.0, "drops": 40.0}
    for name in levels:
        store.record_snapshot(f"{platform}_{name}", platform, NOW.isoformat(), 100.0, 0.0, 0.0, 100.0, 20.0)
    signals = [
        _signal(name, platform, name, f"https://x.example/{name}", score=level, comments=0.0, age_hours=5.0, fetched_at_utc=later)
        for name, level in levels.items()
    ]
    change = {c.label: c.max_delta_rate_per_hour for c in detect_external_trends(signals, store, top_n=None)}
    assert change == {"holds": 0.0, "doubles": 20.0, "drops": -12.0}


def test_a_date_without_a_time_does_not_prove_reverse_order() -> None:
    """Mastodon cards without a time are dated midnight, hours before the paper they are about."""
    midnight = datetime(2026, 12, 30, tzinfo=timezone.utc)

    def credit(card_hour: float) -> float:
        paper, card = (
            _signal(1, platform, "t", "https://p.example/1", published_at_utc=(midnight + timedelta(hours=hour)).isoformat())
            for platform, hour in (("hf_daily_papers", 9), ("mastodon", card_hour))
        )
        return _causal_layer_order_factor([paper, card])

    assert credit(0) == credit(11) == 1.0
    assert credit(5) == credit(-24) == 0.4


def test_output1_causal_layer_bonus_rewards_forward_l1_l2_l3_over_reverse_order(tmp_path) -> None:
    """Forward causal propagation (L1 -> L2 -> L3) must score higher than reverse-order L3 -> L2 -> L1."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    t_early = (now - timedelta(hours=10)).isoformat()
    t_mid = (now - timedelta(hours=5)).isoformat()
    t_late = (now - timedelta(hours=1)).isoformat()

    fwd = detect_external_trends(
        signals=[
            _signal("f1", "github_releases", "DeepSeek V5 FP4 kernel release", "https://github.com/org/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_early, fetched_at_utc=now.isoformat()),
            _signal("f2", "hacker_news", "DeepSeek V5 FP4 kernel release benchmarks", "https://blog.example/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_mid, fetched_at_utc=now.isoformat()),
            _signal("f3", "techmeme", "DeepSeek V5 FP4 kernel release coverage", "https://news.example/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_late, fetched_at_utc=now.isoformat()),
        ],
        state_store=StateStore(str(tmp_path / "fwd.db")),
        top_n=None,
    )[0]

    rev = detect_external_trends(
        signals=[
            _signal("r1", "github_releases", "DeepSeek V5 FP4 kernel release", "https://github.com/org/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_late, fetched_at_utc=now.isoformat()),
            _signal("r2", "hacker_news", "DeepSeek V5 FP4 kernel release benchmarks", "https://blog.example/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_mid, fetched_at_utc=now.isoformat()),
            _signal("r3", "techmeme", "DeepSeek V5 FP4 kernel release coverage", "https://news.example/ds5",
                    score=40.0, comments=0.0, age_hours=4.0, published_at_utc=t_early, fetched_at_utc=now.isoformat()),
        ],
        state_store=StateStore(str(tmp_path / "rev.db")),
        top_n=None,
    )[0]

    assert fwd.causal_layers == rev.causal_layers == ["L1", "L2", "L3"]
    assert fwd.trend_score > rev.trend_score


def test_output1_trend_score_responds_to_10x_platform_surge_against_14d_baseline(tmp_path) -> None:
    """Once a 14-day platform baseline exists, multiplying every story on that platform by 10x
    must raise `trend_score`, and dividing by 10x (quiet day) must lower `trend_score`."""
    now = datetime.now(timezone.utc)

    def run_with_scale(scale: float, tag: str) -> float:
        store = StateStore(str(tmp_path / f"scale_{tag}.db"))
        for i in range(20):
            ts = (now - timedelta(days=3) + timedelta(hours=i)).isoformat()
            rate = 15.0 + (i % 11)
            store.record_snapshot(f"hist_{i}", "hacker_news", ts, rate * 2.0, 0.0, 0.0, rate * 2.0, rate)
        sigs = [
            _signal(f"{tag}_{i}", "hacker_news", f"distinct topic{i} alpha{i}", f"https://s.example/{tag}/{i}",
                    score=scale * (10.0 + 10.0 * i), comments=0.0, age_hours=2.0, fetched_at_utc=now.isoformat())
            for i in range(5)
        ]
        clusters = detect_external_trends(sigs, store, top_n=None)
        return max(c.trend_score for c in clusters)

    score_quiet = run_with_scale(0.1, "quiet")
    score_normal = run_with_scale(1.0, "normal")
    score_surge = run_with_scale(10.0, "surge")
    assert score_surge > score_normal > score_quiet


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


def test_release_checks_stay_within_githubs_limit_without_a_token(monkeypatch) -> None:
    """12 repositories on every 10-minute scan are 72 requests an hour. GitHub allows 60 without a token."""
    memory: dict[Any, Any] = {}
    monkeypatch.setattr(external_collectors, "_last_release_check", memory)
    calls: list[str] = []

    class Session:
        def get(self, url: str, **_kw: Any) -> _Response:
            calls.append(url)
            return _Response([{"tag_name": "v1.2.0", "published_at": _iso(5.0), "html_url": f"{url}/tag/v1.2.0"}])

    def scan(token: str = "") -> list[ExternalSignal]:
        repos = [f"acme/repo{i}" for i in range(12)]
        return external_collectors._collect_releases_within_rate_limit(Session(), repos, token)[0]

    first = scan()
    for sig in first:
        sig.engagement_total = 999.0
    again = scan()
    assert len(calls) == 12
    assert {s.url for s in again} == {s.url for s in first}
    assert {s.engagement_total for s in again} == {0.0}

    for key, (checked_at, *answer) in memory.items():
        memory[key] = (checked_at - timedelta(minutes=15), *answer)
    scan()
    assert len(calls) == 24
    scan(token="t")
    assert len(calls) == 36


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


# --- Catalyst entity guards (market_taxonomy), metrics, and sources -----------------------------


@pytest.mark.parametrize(
    ("entity", "text", "expected"),
    [
        ("amd", "Deep learning model detects wet AMD from OCT retina scans after training on 120,000 images", False),
        ("amd", "AMD EPYC servers speed up retinal image analysis for macular degeneration", True),
        ("rubin", "Vera C. Rubin Observatory alert pipeline runs AI inference on 10 million events a night", False),
        ("rubin", "Vera Rubin NVL144 enters full production", True),
        ("rubin", "Rubin CPX targets million-token context", True),
        ("micron", "Hybrid bonding reaches a 5 micron pitch", False),
        ("micron", "Micron ships HBM4E samples", True),
        ("cadence", "Rust moves to a faster release cadence", False),
        ("cadence", "NVIDIA accelerates its chip release cadence to annual", False),
        ("cadence", "Wide-field astronomy cadence improves supernova detection", False),
        ("cadence", "Meta sets a six-month cadence for Llama releases", False),
        ("cadence", "Synopsys and Cadence lose EDA licenses", True),
        ("cadence", "Cadence certifies 1.6nm foundry flow with TSMC", True),
        ("cadence", "Cadence raises AI chip-design revenue forecast after Q4 beat", True),
        ("cadence", "MediaTek Adopts AI-Driven Cadence Virtuoso Studio for 2nm Designs", True),
        ("cadence", "TSMC certifies the Cadence Innovus flow", True),
        ("cadence", "Nvidia Stocks Rise 1.8% as Cadence Brings Models In-House", True),
        ("cadence", "Cadence CEO Anirudh Devgan Sells 3,779 Shares", True),
        ("cadence", "Nvidia taps Cadence power analysis tool", True),
        ("cadence", "Intel adopts Cadence verification tools", True),
        ("cadence", "Huang's exit tests Nvidia's annual chip cadence and Taiwan suppliers' customer mix", False),
        ("cadence", "Tesla AI5 chip nears completion, Elon Musk teases 9-month development cadence", False),
        ("cadence", "TSMC keeps a two-year node cadence through A14", False),
        ("cadence", "Cadence Bank beats earnings estimates", False),
        ("intel", "Open model for threat intel teams", False),
        ("intel", "Intel 18A yields pass 70%", True),
        ("tesla", "32B model fine-tuned on a single Tesla T4", False),
        ("tesla", "NVIDIA Tesla V100 benchmark comparison", False),
        ("tesla", "Tesla V4 Supercharger cabinet reaches 500 kW", True),
        ("tesla", "Tesla opens Optimus orders", True),
        ("blackwell", "Second-order Blackwell dominance of experiments", False),
        ("blackwell", "NVIDIA Blackwell NVLink rack enters production", True),
    ],
)
def test_catalyst_company_entity_guards_block_ordinary_words_and_keep_real_companies(
    entity: str, text: str, expected: bool
) -> None:
    low = text.lower()
    if entity == "amd":
        assert _is_amd_company_mention(low) is expected
    elif entity == "rubin":
        assert _is_nvidia_rubin_mention(low) is expected
    elif entity == "cadence":
        assert _is_cadence_company_mention(low) is expected
        assert _mentions_name("cadence", low) is expected
    else:
        assert _mentions_name(entity, low) is expected


def test_a_year_before_us_is_not_a_metric() -> None:
    assert QUANT_BENCHMARK_RE.findall("New 2026 US export rules") == []
    assert QUANT_BENCHMARK_RE.findall("p99 drops to 40 us") == ["40 us"]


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
    assert PARTNERSHIP_NEWS_RE.search(_story_lead(_item(1, "t", raw_summary=stored.format(ANNOUNCEMENT))))


def test_pr_filter_spares_footers_and_passing_mentions() -> None:
    for text in (
        "Measured interposer yield rose 30% at 3 nm. Register for our strategic partnership webinar.",
        "Google released Gemma 5, an open 31B model, and we collaborate with Google on the integration.",
        "The stack ran 41% cooler, the lab said in a press release.",
    ):
        assert not PARTNERSHIP_NEWS_RE.search(_story_lead(_item(1, "t", raw_summary=text)))


def test_pr_filter_catches_announcements_without_penalizing_technical_co_dev_headlines() -> None:
    for title in (
        "Acme expands collaboration with Initech",
        "Acme announces strategic partnership with Initech",
        "Acme partnered with Initech",
        "Acme is teaming up with Initech",
    ):
        assert PR_FLUFF_RE.search(title)
    for title in (
        "TSMC and NVIDIA partner to tape out 1.6nm optical switch",
        "TSMC and Broadcom join forces on 3.2 Tbps co-packaged optics",
        "Data-parallel training partitions a 3 nm accelerator",
        "An AI sparring partner for table tennis",
    ):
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


def test_category_labels_score_nothing_while_concise_real_bottlenecks_score() -> None:
    labels = ("compute", "memory bandwidth", "interconnect", "power", "thermal", "quantization")
    scores = {_quant(_item(1, "One part enters pilot use", bottleneck_addressed=lab))[1]["quant_previral_score"] for lab in labels}
    assert len(scores) == 1
    base_score = next(iter(scores))
    concise_real = _quant(
        _item(1, "One part enters pilot use", bottleneck_addressed="CoWoS-L warpage")
    )[1]["quant_previral_score"]
    assert concise_real > base_score


def test_pr_penalty_stays_capped_at_22_and_spares_join_forces() -> None:
    """PR penalty stays at -22 (not -27) so substantive engineering co-developments aren't hidden
    from the Stage 2 LLM, while routine PR fluff stays well below the 48 floor."""
    routine_pr = _item(
        1,
        "Dell partners with NVIDIA to expand enterprise AI cloud rollout",
        relevance_score=8.5,
        raw_summary="Companies announced a commercial enterprise partnership rollout.",
    )
    assert select_previral_standalone_picks(
        [routine_pr], embedding_engine=EmbeddingEngine(enable_embeddings=False)
    ) == []

    co_dev = _item(
        2,
        "Frore and Broadcom join forces to cut datacenter chip cooling power 30%",
        bottleneck_addressed="High-density rack thermal resistance limits",
        specific_tech="Solid-state microfluidic cooling",
        relevance_score=9.0,
        raw_summary="Lab tests confirm 30% lower cooling power and 1.8x heat flux on switch silicon.",
    )
    picks = select_previral_standalone_picks(
        [co_dev], embedding_engine=EmbeddingEngine(enable_embeddings=False)
    )
    assert len(picks) == 1
    assert picks[0]["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0

    # Even a "partners with" headline caps at -22 (never -27)
    partner_scored = select_previral_standalone_picks(
        [_item(3, "Frore partners with Broadcom to cut chip cooling power 30%",
               bottleneck_addressed="High-density rack thermal resistance limits",
               specific_tech="Solid-state microfluidic cooling",
               relevance_score=9.0,
               raw_summary="Lab tests confirm 30% lower cooling power.")],
        embedding_engine=EmbeddingEngine(enable_embeddings=False),
        min_quant_score=0.0,
    )[0]
    assert partner_scored["x_signal_breakdown"]["pr_fluff_penalty"] == -22.0


def test_a_confirmation_between_two_outlets_is_paid_once() -> None:
    first = _item(1, "One HBM4 stack runs 41% cooler", relevance_score=9.5)
    second = _item(2, "Two labs report a cooler HBM4 stack", bot_name="frontier_deeptech")
    assert _convergence(_quant(first, second, cosine=0.81)) == {1: (2, 11.0), 2: (2, 0.0)}


def test_one_publisher_is_one_source() -> None:
    papers = [  # with arXiv numbers of this month: Track 2B drops older ones
        _item(i, f"{n} chiplet link paper", url=f"https://arxiv.org/abs/{NOW:%y%m}.0000{i}", source=f"arXiv / {cat}")
        for i, (n, cat) in enumerate((("One", "cs.AR"), ("Two", "cs.LG"), ("Three", "cs.DC")), start=1)
    ]
    assert _convergence(_quant(*papers, cosine=0.8)) == {1: (1, 0.0), 2: (1, 0.0), 3: (1, 0.0)}
    feeds = [
        _item(1, "One foundry update", url="https://www.trendforce.com/a", source="RSS / TrendForce News"),
        _item(2, "Two foundry updates", url="https://www.trendforce.com/b", source="Web / TrendForce Semiconductors", bot_name="frontier_deeptech"),
    ]
    assert _convergence(_quant(*feeds, cosine=0.8)) == {1: (1, 0.0), 2: (1, 0.0)}


def test_llm_prompt_does_not_inject_078_soft_cooldown_nudges(tmp_path) -> None:
    """Distinct narrow-niche stories at 0.81 cosine (below 0.84 topic cooldown) must not be
    nudged into rejection via `Similar alert already sent` prompt hints."""
    store = StateStore(str(tmp_path / "s.db"))
    prompts: list[str] = []
    llm = _llm(lambda prompt: prompts.append(prompt) or '{"picks": []}')
    sent = _item(1, "One HBM4 stack runs 41% cooler")
    assert list(_quant(sent, state_store=store)) == [1]
    follow_ups = [_item(2, "Two outlets on the HBM4 stack"), _item(3, "Three labs on the HBM4 stack")]
    _quant(*follow_ups, cosine=0.81, state_store=store, llm_client=llm)
    assert "Similar alert already sent:" not in prompts[0]
    assert "Possibly the same story as:" not in prompts[0]


# --- LLM outage, Telegram dual-cadence delivery, and approval bar -------------------------------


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

    payload["llm_chain"] = "none (deterministic)"
    assert "not checked" not in format_telegram_report_html(payload)


class _Telegram:
    def __init__(self, state: str = "up") -> None:
        self.state, self.received, self.messages = state, "", []

    def post(self, _url: str, json: dict[str, Any], timeout: int) -> _Response:
        if self.state == "down":
            raise requests.ConnectionError("unreachable")
        if self.state == "rejects html" and json.get("parse_mode") == "HTML":
            return _Response({"description": "can't parse entities"}, 400)
        self.messages.append(json["text"])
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
    assert [received("rejects html"), received("up")] == [True, False]


@pytest.mark.usefixtures("telegram_on")
def test_dual_cadence_10m_delta_updates_and_periodic_full_ranked_digest(tmp_path) -> None:
    """Fast 10-minute scans send Telegram updates ONLY when something new is added (with pure rank order
    preserved), stay silent when nothing changes, retry on Telegram outage, and send the complete
    ranked Output 1 + Track 2A leaderboard every `full_digest_interval_hours` (e.g. 3h)."""
    t0 = NOW  # the items and threads below are dated from it
    base_rows = [
        {
            "url": "https://lab1.example/hbm4",
            "source": "RSS / Lab1",
            "title": "HBM4 hybrid bonding stack measured",
            "published_at": _iso(100),
            "created_at": _iso(100),
            "specific_tech": "HBM4 hybrid bonding stack",
            "relevance_score": 9.2,
        },
        {
            "url": "https://lab2.example/photonics",
            "source": "RSS / Lab2",
            "title": "Silicon photonics transceiver measured",
            "published_at": _iso(100),
            "created_at": _iso(100),
            "specific_tech": "Silicon photonics transceiver",
            "relevance_score": 8.6,
        },
    ]
    db_path = tmp_path / "hw.db"
    _bot_db(db_path, base_rows)
    base_threads = [
        _signal(1, "hacker_news", "HBM4 hybrid bonding stack explained", "https://n.example/hbm4", score=400.0),
        _signal(2, "hacker_news", "Silicon photonics transceiver explained", "https://n.example/photonics", score=150.0),
    ]

    def scan(at: datetime, threads: list[ExternalSignal], state: str = "up") -> tuple[dict[str, Any], _Telegram]:
        tg = _Telegram(state)
        payload = _run(
            tmp_path,
            base_rows,
            external_signals_override=threads,
            telegram_session=tg,
            full_digest_interval_hours=3.0,
            telegram_delta_updates=True,
            now_utc=at,
        )
        return payload, tg

    p1, tg1 = scan(t0, base_threads)
    assert p1["telegram_notification_mode"] == "full_digest"
    assert len(tg1.messages) == 1
    assert "FULL RANKED DIGEST" in tg1.received
    assert "HBM4 hybrid bonding stack" in tg1.received
    assert "Silicon photonics transceiver" in tg1.received

    p2, tg2 = scan(t0 + timedelta(minutes=10), base_threads)
    assert p2["telegram_notification_mode"] == "silent_no_change"
    assert tg2.messages == []

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO items (
                url, title, source, source_type, published_at, category, hardware_domain,
                bottleneck_addressed, specific_tech, relevance_score, why_it_matters,
                ai_revolution_thesis, raw_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "https://lab3.example/glass-interposer",
                "Glass interposer warpage measured",
                "RSS / Lab3",
                "rss",
                _iso(100),
                "",
                "Packaging",
                "",
                "Glass interposer warpage",
                8.4,
                "",
                "",
                "Glass interposer warpage measured",
                _iso(100),
            ),
        )
    threads_with_new = base_threads + [
        _signal(3, "hacker_news", "Glass interposer warpage explained", "https://n.example/glass", score=90.0),
    ]

    p3_down, tg3_down = scan(t0 + timedelta(minutes=20), threads_with_new, state="down")
    assert p3_down["telegram_notification_mode"] == "delta_update"
    assert tg3_down.messages == []

    p3, tg3 = scan(t0 + timedelta(minutes=30), threads_with_new, state="up")
    assert p3["telegram_notification_mode"] == "delta_update"
    assert len(tg3.messages) == 1
    assert "NEW SIGNALS UPDATE" in tg3.received
    assert "Glass interposer warpage" in tg3.received
    assert "HBM4 hybrid bonding stack" not in tg3.received
    assert "Silicon photonics transceiver" not in tg3.received
    ranked_urls = [m["url"] for m in p3["output_2_database_viral_matches"]["matched_database_items"]]
    assert ranked_urls[0] == "https://lab1.example/hbm4"

    p4, tg4 = scan(t0 + timedelta(minutes=40), threads_with_new)
    assert p4["telegram_notification_mode"] == "silent_no_change"
    assert tg4.messages == []

    p5, tg5 = scan(t0 + timedelta(hours=3, minutes=10), threads_with_new)
    assert p5["telegram_notification_mode"] == "full_digest"
    assert len(tg5.messages) == 1
    assert "FULL RANKED DIGEST" in tg5.received
    assert "HBM4 hybrid bonding stack" in tg5.received
    assert "Silicon photonics transceiver" in tg5.received
    assert "Glass interposer warpage" in tg5.received


def _scan(tmp_path: Any, rows: list[dict[str, Any]], minute: int, **kw: Any) -> tuple[str, str]:
    """One scan `minute` minutes from now: what kind of message went out, and its text."""
    telegram = _Telegram()
    payload = _run(tmp_path, rows, telegram_session=telegram, now_utc=NOW + timedelta(minutes=minute), **kw)
    return payload["telegram_notification_mode"], telegram.received


def _ten_matches() -> tuple[tuple[str, ...], list[dict[str, Any]], list[ExternalSignal]]:
    topics = (
        "hbm4 bonding", "photonics transceiver", "glass interposer", "qubit surface", "robot gripper",
        "lithium anode", "fusion magnet", "compiler kernel", "crispr editing", "euv pellicle",
    )
    rows = [
        {"url": f"https://lab{i}.example/{i}", "source": f"RSS / Lab{i}", "title": f"{t} result measured", "specific_tech": t,
         "published_at": _iso(100), "created_at": _iso(100), "relevance_score": 8.5}
        for i, t in enumerate(topics)
    ]
    threads = [
        _signal(i, "hacker_news", f"{t} result explained", f"https://n.example/{i}", score=900.0 - 80 * i)
        for i, t in enumerate(topics)
    ]
    return topics, rows, threads


@pytest.mark.usefixtures("telegram_on")
@pytest.mark.parametrize("first_message", ["full_digest", "delta_update"])
@pytest.mark.parametrize(("llm_answer", "fit"), [(None, 6), ('{"error": "overloaded"}', 8)])
def test_what_does_not_fit_in_a_message_follows_in_the_next(tmp_path, first_message: str, llm_answer: str | None, fit: int) -> None:
    """10 articles match at once. A message lists 6 matches, or 8 checks held by an LLM outage."""
    topics, rows, threads = _ten_matches()
    kw = {"llm_client": _llm(lambda _p: llm_answer)} if llm_answer else {}
    if first_message == "delta_update":
        assert _scan(tmp_path, rows, 0, external_signals_override=[], **kw)[0] == "full_digest"
    scans = [_scan(tmp_path, rows, minute, external_signals_override=threads, **kw) for minute in (10, 20, 30)]
    assert [mode for mode, _ in scans] == [first_message, "delta_update", "silent_no_change"]
    listed = [{t for t in topics if f"{t} result measured" in text} for _, text in scans]
    assert [len(x) for x in listed] == [fit, 10 - fit, 0]
    assert listed[0] | listed[1] == set(topics)


@pytest.mark.usefixtures("telegram_on")
def test_matches_take_turns_in_the_digest(tmp_path) -> None:
    """The same ten articles match all day. A digest has room for six, and it used to list the same first six every time."""
    _, rows, threads = _ten_matches()
    listed = []
    for minute in (0, 180, 360):
        telegram = _Telegram()
        payload = _run(tmp_path, rows, telegram_session=telegram, now_utc=NOW + timedelta(minutes=minute),
                       external_signals_override=threads, telegram_delta_updates=False)
        titles = [m["title"] for m in payload["output_2_database_viral_matches"]["matched_database_items"]]
        assert len(titles) == 10
        assert "4 more active match(es)" in telegram.received
        # Every match keeps its rank
        ranks = [i for i, title in enumerate(titles, 1) if re.search(rf"#{i:02d} \[[^\n]*{re.escape(title)}", telegram.received)]
        assert ranks == [i for i, title in enumerate(titles, 1) if title in telegram.received]
        listed.append({titles[i - 1] for i in ranks})
    first, second, third = listed
    assert [len(x) for x in listed] == [6, 6, 6]
    assert first | second == set(titles)
    assert first - second <= third


def test_a_known_story_is_not_announced_again_but_a_new_model_is() -> None:
    """Threads and articles in a trend are about one story. Models and repositories in one can be unrelated."""
    thread, article = (_signal(p, p, "Glass core", f"https://{p}.example/glass") for p in ("lobsters", "techmeme"))
    glm, deepseek = (_signal(m, "hf_trending_models", m, f"https://huggingface.co/{m}") for m in ("z/GLM", "d/V5"))

    def known(shown: list[ExternalSignal], now: list[ExternalSignal]) -> bool:
        reported = _output1_trend_keys(ExternalTrendCluster("c", shown[0].title, signals=shown))
        return _is_known_trend(ExternalTrendCluster("c", now[0].title, signals=now), dict.fromkeys(reported, "now"))

    assert known([thread, article], [article, thread])
    assert known([thread], [article, thread])
    assert known([glm, thread], [thread, glm])
    assert not known([glm], [deepseek, glm])
    assert not known([glm, deepseek], [deepseek, glm])


@pytest.mark.usefixtures("telegram_on")
def test_alerts_wait_for_the_digest_when_updates_are_switched_off(tmp_path) -> None:
    off = {"telegram_delta_updates": False}
    assert _scan(tmp_path, [], 0, **off)[0] == "full_digest"
    (tmp_path / "hw.db").unlink()
    assert _scan(tmp_path, [GLASS], 10, **off) == ("silent_until_full_digest", "")
    mode, text = _scan(tmp_path, [GLASS], 180, **off)
    assert mode == "full_digest"
    assert "Glass Core Interposer" in text


def test_a_trend_is_summarised_once_while_its_links_stay_the_same(tmp_path) -> None:
    answers = iter(['{"oops": 1}', '{"summary": "first"}', '{"summary": "second"}'])
    llm = _llm(lambda _prompt: next(answers))
    first, second = (_signal(i, "hacker_news", "HBM4 stack runs 41% cooler", f"https://n.example/{i}") for i in (1, 2))

    def summary(signals: list[ExternalSignal], hour: float) -> str:
        payload = _run(tmp_path, [], llm_client=llm, external_signals_override=signals, now_utc=NOW + timedelta(hours=hour))
        return payload["output_1_external_trends"][0]["llm_analysis"]["summary"]

    assert [summary([first], h) for h in (0, 1, 2)] == ["", "first", "first"]
    assert summary([first, second], 3) == "second"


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


def test_llm_led_085_blend_does_not_veto_high_conviction_llm_picks_via_quant(tmp_path) -> None:
    """With PREVIRAL_MIN_BLENDED_SCORE=65.0 and 0.85 LLM weight, an editorial LLM=75 pick at quant ~50
    passes cleanly (0.85*75 + 0.15*50 = 71.25 >= 65.0), while LLM=71 (< 72.0 bar) is rejected."""
    middling = {**GLASS, "title": "Glass core interposer cuts warpage", "raw_summary": "", "relevance_score": 8.0}

    def picks(llm_score: int, folder: str) -> list[dict[str, Any]]:
        (tmp_path / folder).mkdir()
        answer = json.dumps({"picks": [{"composite_id": "ai_hardware:1", "x_virality_score": llm_score}]})
        payload = _run(tmp_path / folder, [middling], llm_client=_llm(lambda _p: answer))
        return payload["output_2_database_viral_matches"]["previral_standalone_picks"]

    assert picks(71, "below_llm_bar") == []
    accepted = picks(75, "high_conviction_llm")
    assert len(accepted) == 1
    assert 48.0 <= accepted[0]["quant_previral_score"] <= 70.0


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
    cases = {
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

    assert convergence_points(0.43, 0.10) > 0.0
    assert convergence_points(0.80, 0.03) == 0.0


def test_backtest_covers_more_than_the_newest_2000_rows(tmp_path) -> None:
    rows = [_backtest_row(f"https://z.example/{i}", "RSS / Z", days_ago=28 - i / 100, title=f"s{i}") for i in range(2500)]
    result = run_scoring_backtest([_bot_db(tmp_path / "b.db", rows)], str(tmp_path / "s.db"))
    assert result["snapshot_proxy_backtest"]["evaluated_items"] == 2500
