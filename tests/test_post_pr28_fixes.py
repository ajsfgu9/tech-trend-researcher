"""Regression tests for the fixes that followed PR #28, by part of the bot:

1. Track 2B: the same scoring for every source, what the LLM is asked, optional 24-hour pacing
2. Market scanner: only headlines about the company
3. State database: compact embeddings, and a start that never fails because of them
4. Track 2A: build tags, matches per trend, titles that are only a version number
5. Part 1: Bluesky reactions, and Hugging Face models kept apart from unrelated projects
6. Catalysts: one alert per article and question
7. Track 2C: who published a story, and when two texts are one
8. Daemon: sleep times and heartbeat
9. Defaults: the number of alerts is not limited
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from src import researcher
from src.autonomous_daemon import run_autonomous_daemon
from src.external_collectors import collect_bluesky_authenticated
from src.llm_client import DualLLMClient
from src.market_global_scanner import _filter_company_relevant_headlines
from src.matcher import match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, MarketCatalyst
from src.polymarket_and_catalyst import retrieve_catalyst_db_context
from src.previral_x import (
    _FreshCandidate,
    _build_merit_shortlist,
    _build_semantic_eval_text,
    select_previral_standalone_picks,
)
from src.specialist_convergence import detect_specialist_convergence
from src.state_store import StateStore
from src.trend_detector import _apply_hf_model_isolation

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 31, 9, 0, 0, tzinfo=timezone.utc)


def _iso(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def _item(idx: int, title: str, url: str, **fields: Any) -> BotDBItem:
    values = {
        "bot_name": "ai_software_stack",
        "source": "RSS / Lab",
        "source_type": "rss",
        "published_at": _iso(2.0),
        "domain": "AI Systems",
        "bottleneck_addressed": "",
        "specific_tech": "",
        "relevance_score": 9.0,
        "why_it_matters": "",
        "thesis": "",
        "raw_summary": "",
        **fields,
    }
    values.setdefault("created_at", values["published_at"])
    return BotDBItem(item_id=idx, composite_id=f"{values['bot_name']}:{idx}", url=url, title=title, **values)


def _hn(idx: int, title: str, url: str, text: str = "") -> BotDBItem:
    """A Hacker News link as the bots store it, minutes after it was posted."""
    counters = "Newest Hacker News story. Points: 1. Comments: 0."
    return _item(
        idx, title, url, source="Hacker News / newest", source_type="community",
        raw_summary=f"{counters} Text: {text}" if text else counters,
    )


def _signal(platform: str, url: str, title: str, **fields: Any) -> ExternalSignal:
    return ExternalSignal(
        signal_id=url, platform=platform, source_name=platform, url=url, title=title, summary="",
        published_at_utc=_iso(2.0), fetched_at_utc=NOW.isoformat(), **fields,
    )


class _Response:
    """A successful HTTP answer with this JSON."""

    ok = True
    status_code = 200

    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.text = json.dumps(payload)

    def json(self) -> Any:
        return self.payload


# --- 1. Track 2B --------------------------------------------------------------------------------


def _score(item: BotDBItem) -> dict[str, Any]:
    """The item's 2B entry without an LLM and without a bar to clear."""
    return select_previral_standalone_picks(
        db_items=[item], llm_client=None, min_quant_score=0.0, cohort_z_min=0.0, now_utc=NOW
    )[0]


def test_track2b_scores_an_item_the_same_wherever_it_was_published() -> None:
    places = [
        ("https://arxiv.org/abs/2612.40001", "arXiv / cs.AR", "research"),
        ("https://eprint.iacr.org/2026/3703", "RSS / IACR Cryptology ePrint", "specialist_media"),
        ("https://openai.com/index/story", "RSS / OpenAI News", "ecosystem_release"),
        ("https://www.nature.com/articles/story", "Nature", "research"),
        ("https://semiengineering.com/story", "RSS / Semiconductor Engineering", "specialist_media"),
        ("https://www.techmeme.com/261231/p1", "RSS / Techmeme", "technology_news"),
        ("https://news.ycombinator.com/item?id=1", "Hacker News / newest", "community"),
        ("https://www.theverge.com/story", "RSS / The Verge", "technology_news"),
        ("https://nobody.example/story", "Web / Nobody", "scraped_web"),
    ]
    scores = {}
    for url, source, source_type in places:
        item = _item(
            1, "Glass core interposer cuts CoWoS-L warpage 35%", url, source=source, source_type=source_type,
            specific_tech="Glass core interposer",
            raw_summary="Test vehicles verify 35% lower warpage at 510 mm panel size.",
        )
        scores[source] = _score(item)["quant_previral_score"]
    assert len(set(scores.values())) == 1, scores


def test_track2b_gives_points_for_the_text_that_a_feed_left_out() -> None:
    """The evidence score counts what it finds in the delivered text, so a bare link always lost to the same story
    with a full abstract. Real evidence still counts more, and both together stay within the 19-point limit."""

    def score(text: str) -> dict[str, Any]:
        return _score(_item(1, "Glass core interposers for large packages", "https://lab.example/1", raw_summary=text))

    facts = "Warpage falls 35% at 510 mm panel size. Vias reach a 40 um pitch at 99.2% yield. "
    abstract = facts + "We explain the process. " * 60
    full, teaser, link = score(abstract), score(abstract[:160]), score("")
    missing = [entry["x_signal_breakdown"]["missing_text"] for entry in (full, teaser, link)]
    assert missing == [0.0, pytest.approx(5.3, abs=0.1), 6.0]
    assert full["quant_previral_score"] > link["quant_previral_score"]

    best = score(
        "Cuts latency 41% and cost 3.2x at 1.1 pJ/bit, 99.2% yield and 3.2 Tbps in an ablation on tape-out silicon; "
        "code is open source."
    )["x_signal_breakdown"]
    assert best["copy_link_empirical_density"] + best["missing_text"] == pytest.approx(19.0, abs=0.1)

    # Counters and bare links are no text
    counters = "Newest Hacker News story. Points: 1. Comments: 0. Text: "
    for stub in (counters, "<p>https://lab.example/1</p>", "Comments"):
        assert score(stub) == link, stub


def test_track2b_stub_summaries_use_the_note_and_get_no_phantom_pr_surcharge() -> None:
    """A terse release without a real summary is judged by `why_it_matters`, and it is not taken for a PR text."""
    release = _item(
        1, "GLM-5.4 Weights Released", "https://huggingface.co/zai-org/GLM-5.4", source="Hugging Face",
        specific_tech="GLM-5.4 open-weight model",
        raw_summary="Newest Hacker News story. Points: 45. Comments: 12. Text: ",
        why_it_matters="Z.ai released open-weight GLM-5.4 checkpoints with strong coding and reasoning gains.",
    )
    statement = _item(
        2, "USG Follow-Up Joint Statement on Post-Quantum Cryptography",
        "https://www.nsa.gov/Press-Room/Article/4687735/pqc", source="NSA",
        specific_tech="Post-Quantum Cryptography migration",
        why_it_matters="NSA and USG agencies issued an updated post-quantum cryptography migration deadline.",
    )
    judged_text = _build_semantic_eval_text(release)
    assert "open-weight GLM-5.4 checkpoints" in judged_text
    assert "Hacker News" not in judged_text
    for item in (release, statement):
        assert _score(item)["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0, item.title


def test_track2b_shortlist_is_in_pure_score_order_whoever_published_it() -> None:
    def candidate(idx: int, url: str, source: str, score: float) -> _FreshCandidate:
        item = _item(idx, f"Breakthrough {idx}", url, source=source)
        return _FreshCandidate(item=item, dedup_key=f"k:{idx}", effective_dt=NOW, age_hours=2.0, quant_score=score)

    papers = [
        candidate(i, f"https://arxiv.org/abs/2612.{40000 + i}", "arXiv / cs.LG", 72.0 - i) for i in range(15)
    ]
    others = [
        candidate(101, "https://huggingface.co/zai-org/GLM-5.4", "Hugging Face", 61.5),
        candidate(102, "https://tsmc.com/english/news/a14", "RSS / TSMC", 59.5),
    ]
    assert [c.item.item_id for c in _build_merit_shortlist(others + papers, limit=12)] == [*range(11), 101]
    assert [c.item.item_id for c in _build_merit_shortlist(papers, limit=12)] == list(range(12))


def _previral_prompt(*items: BotDBItem) -> tuple[str, str]:
    """The system and the user message that the LLM gets for these items."""
    sent: list[str] = []

    class Session:
        def post(self, url: str, headers: Any = None, json: Any = None, timeout: int = 60) -> _Response:
            sent.extend(message["content"] for message in json["messages"])
            return _Response({"choices": [{"message": {"content": '{"picks": []}'}}]})

    llm = DualLLMClient(provider="openrouter", openrouter_api_key="k", session=Session(), max_retries=1)
    llm.score_previral_db_items_with_status(list(items))
    return sent[0], sent[1]


def test_track2b_llm_judges_blind_and_reads_the_same_room_of_text_for_every_item() -> None:
    """The prompt asks for proof. A paper came with up to 1,400 characters of it, a Hacker News link with
    `Points: 1. Comments: 0.`, which only says that the bot stored it minutes after it was posted."""
    _, prompt = _previral_prompt(
        _item(
            1, "A paper", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR", source_type="research",
            raw_summary="Warpage falls 35% on glass. " * 80,
        ),
        _hn(2, "A link", "https://lab.example/2"),
        _hn(3, "A post", "https://lab.example/3", text="Our kernel runs 41% faster."),
    )
    label = "  Source summary: "
    paper, link, post = (line.removeprefix(label) for line in prompt.splitlines() if line.startswith(label))
    assert 300 < len(paper) < 410
    assert (link, post) == ("-", "Our kernel runs 41% faster.")
    for hint in ("Source: ", "arXiv", "Hacker News", "Points:"):
        assert hint not in prompt


def test_track2b_llm_prompt_names_its_scope_without_a_blacklist_of_fields() -> None:
    system, _ = _previral_prompt(_item(1, "Test item", "https://example.com/1"))
    assert "directly advances AI/compute" in system
    assert "observational astronomy" not in system
    assert "narrow academic ablations" not in system


class _ScoringLLM:
    """Gives every item the same score and, as the prompt asks, leaves out what is below the bar."""

    def __init__(self, score: int) -> None:
        self.score = score

    def has_available_provider(self) -> bool:
        return True

    def score_previral_db_items_with_status(
        self, items: list[BotDBItem], min_llm_score: float = 72.0, **_: Any
    ) -> tuple[list[dict[str, Any]], bool]:
        if self.score < min_llm_score:
            return [], True
        scored = {"x_virality_score": self.score, "virality_drivers": []}
        return [{"composite_id": item.composite_id, **scored} for item in items], True


@pytest.fixture
def scan_after_four_picks(tmp_path) -> Callable[..., list[float]]:
    """Scans one strong story on a day that already had four picks, and returns the LLM scores that got through."""
    store = StateStore(str(tmp_path / "pacing.db"))
    papers = [f"2612.4000{i}" for i in range(4)]
    store.record_previral_picks(
        [{"url": f"https://arxiv.org/abs/{p}", "composite_id": f"b:{p}", "dedup_key": f"arxiv:{p}"} for p in papers],
        surfaced_at_utc=_iso(3.0),
    )
    assert store.count_recent_previral_picks(hours=24, now_utc=NOW) == 4
    story = _item(
        10, "Co-Packaged Silicon Photonics Cuts Switch Power 48% at 3.2 Tbps",
        "https://semiengineering.com/cpo-48-power", source="Semiconductor Engineering",
        specific_tech="3.2 Tbps co-packaged silicon photonics",
        bottleneck_addressed="Datacenter optical interconnect power wall",
        raw_summary="Tape-out silicon confirms 48% power reduction at 1.1 pJ/bit and 3.2 Tbps.", relevance_score=9.5,
    )

    def scan(llm_score: int, *, min_llm: float, min_blended: float, target: int) -> list[float]:
        picks = select_previral_standalone_picks(
            db_items=[story], llm_client=_ScoringLLM(llm_score),  # type: ignore[arg-type]
            state_store=store, now_utc=NOW, min_quant_score=40.0, min_llm_score=min_llm, min_blended_score=min_blended,
            llm_blend_weight=0.85, daily_pacing_target=target,
        )
        return [pick["x_virality_score"] for pick in picks]

    return scan


def test_track2b_pacing_raises_the_bars_without_a_hard_cap(scan_after_four_picks) -> None:
    """Four picks against a target of 3 raise both bars by 4 points: 84 has to wait, 92 still gets through."""
    assert scan_after_four_picks(84, min_llm=82.0, min_blended=76.0, target=3) == []
    assert scan_after_four_picks(92, min_llm=82.0, min_blended=76.0, target=3) == [92.0]


def test_track2b_pacing_holds_a_pick_back_instead_of_rejecting_it_for_good(scan_after_four_picks) -> None:
    assert scan_after_four_picks(75, min_llm=72.0, min_blended=65.0, target=3) == []
    assert scan_after_four_picks(75, min_llm=72.0, min_blended=65.0, target=0) == [75.0]


# --- 2. Market scanner --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sym", "company", "sidebar", "news"),
    [
        # Yahoo shows US stories next to the quotes of Asian companies
        (
            "6727.HK", "Transwarp Technology (Shanghai) Co., Ltd.",
            [
                "OpenAI's chip bet could change its IPO story",
                "CrowdStrike and Datadog surge as SaaSpocalypse 2.0 fears fade",
            ],
            ["Transwarp Technology (6727.HK) surges 30% on enterprise AI database demand"],
        ),
        ("2723.HK", "Beijing DeepZero Technology Ltd.", ["OpenAI's chip bet could change its IPO story"], []),
        ("PHOTX", "Photonix Optical Systems Inc.", [], ["Photonix ships 200G EML lasers for 1.6T clusters"]),
        # Tickers that are everyday words
        (
            "ONTO", "Onto Innovation Inc.",
            ["Bitcoin holds onto gains as innovation funds rally"], ["ONTO wins HBM inspection order"],
        ),
        ("NET", "Cloudflare, Inc.", ["Bitcoin funds see net inflows return"], ["Cloudflare falls after outage"]),
        # Short brand names behind a city or next to generic words
        (
            "0901.HK", "Shenzhen SDMC Technology Co., Ltd.",
            ["Shenzhen technology index rises"], ["SDMC wins smart-home order"],
        ),
        (
            "6651.HK", "Beijing 51World Digital Twin Technology Co., Ltd.",
            ["51 digital twin startups to watch"], ["51World jumps after robotics deal"],
        ),
    ],
)
def test_headline_filter_keeps_only_news_about_the_company(
    sym: str, company: str, sidebar: list[str], news: list[str]
) -> None:
    assert _filter_company_relevant_headlines([*sidebar, *news], sym=sym, company_name=company) == news


# --- 3. State database --------------------------------------------------------------------------


def _add_json_rows(store: StateStore, keys: list[str], vector: list[float], days_old: float = 0.0) -> None:
    """Embeddings as they were stored before the compact format."""
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).isoformat()
    with store._connect() as conn:
        conn.executemany(
            "INSERT INTO embedding_cache (cache_key, model_name, vector_json, created_at_utc) VALUES (?, 'm', ?, ?)",
            [(key, json.dumps(vector), created) for key in keys],
        )


def _count_compact_rows(store: StateStore) -> int:
    with store._connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM embedding_cache WHERE vector_blob IS NOT NULL").fetchone()[0]


def test_embeddings_are_stored_compactly_and_old_json_rows_stay_readable(tmp_path) -> None:
    """Four bytes a number are about a fifth of the JSON text. Compaction converts old rows and drops expired ones."""
    store = StateStore(str(tmp_path / "state.db"))
    vector = [i / 1536.0 for i in range(1536)]
    store.save_cached_embeddings("qwen/qwen3-embedding-8b", {"new": vector})
    _add_json_rows(store, ["json"], vector, days_old=2)
    _add_json_rows(store, ["expired"], vector, days_old=45)
    with store._connect() as conn:
        stored = conn.execute("SELECT vector_json, length(vector_blob) FROM embedding_cache WHERE cache_key = 'new'")
        assert tuple(stored.fetchone()) == ("", 1536 * 4)

    def readable(key: str) -> bool:
        found = store.get_cached_embeddings([key]).get(key)
        return found is not None and np.allclose(found, vector, atol=1e-6)

    assert readable("new") and readable("json")
    stats = store.compact_embedding_cache(retain_days=30, vacuum=True)
    assert (stats["converted"], stats["pruned"]) == (1, 1)
    assert readable("new") and readable("json")
    assert store.get_cached_embeddings(["expired"]) == {}


def test_compaction_is_needed_only_while_json_rows_are_left(tmp_path) -> None:
    store = StateStore(str(tmp_path / "state.db"))
    assert store.needs_embedding_compaction() is False
    _add_json_rows(store, ["json"], [0.1, 0.2, 0.3, 0.4])
    assert store.needs_embedding_compaction() is True
    assert store.compact_embedding_cache(retain_days=30, vacuum=True)["converted"] == 1
    assert store.needs_embedding_compaction() is False


def test_failed_vacuum_never_keeps_the_bot_from_starting(tmp_path, monkeypatch) -> None:
    """`VACUUM` copies the database into the temp folder. The container's /tmp holds 128 MB, so it failed with
    `database or disk is full` on every start and the bot restarted forever without scanning once."""
    store = StateStore(str(tmp_path / "state.db"))
    _add_json_rows(store, ["a", "b", "c"], [0.5, 0.25])
    real_connect = sqlite3.connect

    class FullDisk(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            if sql == "VACUUM":
                raise sqlite3.OperationalError("database or disk is full")
            return super().execute(sql, *args)

    monkeypatch.setattr("src.state_store.sqlite3.connect", lambda *a, **k: real_connect(*a, factory=FullDisk, **k))
    assert researcher._compact_state_db(store.db_path) is False
    assert _count_compact_rows(store) == 3
    monkeypatch.undo()
    assert researcher._compact_state_db(store.db_path, force=True) is True
    assert "SQLITE_TMPDIR=/app/data" in (ROOT / "Dockerfile").read_text()


def test_interrupted_compaction_keeps_the_batches_already_converted(tmp_path, monkeypatch) -> None:
    store = StateStore(str(tmp_path / "state.db"))
    _add_json_rows(store, [f"k{i:03d}" for i in range(120)], [0.5, 0.25])
    real_loads, calls = json.loads, []

    def loads(raw: str) -> Any:
        calls.append(raw)
        if len(calls) > 70:
            raise KeyboardInterrupt
        return real_loads(raw)

    monkeypatch.setattr("src.state_store.json.loads", loads)
    with pytest.raises(KeyboardInterrupt):
        store.compact_embedding_cache(batch_size=50)
    assert _count_compact_rows(store) == 50


# --- 4. Track 2A --------------------------------------------------------------------------------


def test_track2a_drops_build_tags_and_limits_matches_per_trend_on_request() -> None:
    """`b13667` is an automatic llama.cpp build tag. With `max_matches_per_cluster=2`, one broad trend leaves room
    for the matches of others."""

    def trend(cluster_id: str, score: float, label: str, url: str) -> ExternalTrendCluster:
        return ExternalTrendCluster(
            cluster_id=cluster_id, label=label, platforms=["hacker_news"], trend_score=score, evidence_confidence=0.9,
            signals=[_signal("hacker_news", url, label, score=300.0, age_hours=2.0)],
            top_terms=label.lower().split()[:5],
        )

    leaderboard = "https://huggingface.co/spaces/openevals/local-llm-leaderboard"
    trends = [
        trend("ext_llm", 88.0, "Local LLM inference quantization leaderboard", leaderboard),
        trend("ext_chips", 70.0, "TSMC CoWoS-L interposer warpage yield study", "https://semiengineering.com/cowos"),
    ]
    items = [
        _item(
            1, "llama.cpp release b13667 local LLM quantization",
            "https://github.com/ggml-org/llama.cpp/releases/tag/b13667",
            specific_tech="llama.cpp local LLM quantization", relevance_score=9.5,
        ),
        *(
            _item(
                idx, f"Local LLM inference quantization benchmark {name}", f"https://example.com/llm-{name}",
                specific_tech=f"local LLM quantization leaderboard {name}", relevance_score=9.4,
            )
            for idx, name in ((2, "alpha"), (3, "beta"), (4, "gamma"))
        ),
        _item(
            5, "TSMC CoWoS-L interposer warpage yield breakthrough", "https://semiengineering.com/cowos-warpage-2",
            bot_name="ai_hardware", specific_tech="TSMC CoWoS-L interposer warpage",
        ),
    ]
    result = match_db_items_to_external_trends(
        external_trends=trends, db_items=items, embedding_engine=None, llm_client=None,
        max_matches=5, max_matches_per_cluster=2, min_match_utility=20.0,
    )
    matched = {m["db_item_id"]: m["matched_cluster_id"] for m in result["matched_database_items"]}
    assert 1 not in matched
    assert matched.get(5) == "ext_chips"
    assert list(matched.values()).count("ext_llm") == 2


@pytest.mark.parametrize(
    ("title", "reads_note"), [("v1.108.34", True), ("b13667", True), ("vLLM v0.36.0", False), ("推理引擎发布", False)]
)
def test_track2a_reads_the_note_when_a_title_is_only_a_version_number(title: str, reads_note: bool) -> None:
    """`v1.108.34` says nothing, and its topic labels alone (`LLM inference`) would fit any broad trend."""
    note = "Fixes a race in the router that dropped streaming tool calls."
    url = "https://github.com/lab/router/releases/tag/1"
    item = _item(1, title, url, specific_tech="LLM inference", why_it_matters=note)
    assert (note in item.match_text()) is reads_note


# --- 5. Part 1 ----------------------------------------------------------------------------------


def test_bluesky_search_drops_posts_below_the_minimum_of_reactions() -> None:
    def post(author: str, text: str, likes: int, replies: int, reposts: int) -> dict[str, Any]:
        return {
            "uri": f"at://did:plc:{author}/app.bsky.feed.post/1",
            "author": {"handle": f"{author}.bsky.social"},
            # The collector compares this with the real clock, so a fixed date would be too old after two days
            "record": {"text": text, "createdAt": datetime.now(timezone.utc).isoformat()},
            "likeCount": likes,
            "replyCount": replies,
            "repostCount": reposts,
        }

    posts = [
        post("tensorwire", "Check out local LLM quantization tools!", likes=0, replies=0, reposts=0),
        post("syseng", "New vLLM FP4 kernel cuts latency 40% on H200", likes=25, replies=4, reposts=8),
    ]

    class Session:
        def post(self, url: str, json: Any = None, timeout: int = 15) -> _Response:
            return _Response({"accessJwt": "tok_ok"})

        def get(self, url: str, params: Any = None, headers: Any = None, timeout: int = 12) -> _Response:
            return _Response({"posts": posts})

    signals, status = collect_bluesky_authenticated(
        Session(), "user", "password", min_engagement=10.0  # type: ignore[arg-type]
    )
    assert status.status == "ok"
    assert len(signals) == 1
    assert "syseng.bsky.social" in signals[0].url


def test_hugging_face_models_join_their_own_project_but_no_unrelated_one() -> None:
    """All of these look alike to the embeddings. Only the name of the project tells which two belong together."""

    def repo(name: str, about: str) -> ExternalSignal:
        return _signal("github", f"https://github.com/{name}", f"{name}: {about}")

    def release(name: str, tag: str, title: str) -> ExternalSignal:
        return _signal("github_releases", f"https://github.com/{name}/releases/tag/{tag}", title)

    def model(name: str) -> ExternalSignal:
        return _signal("hf_trending_models", f"https://huggingface.co/{name}", f"HF Model {name}")

    def space(name: str) -> ExternalSignal:
        return _signal("hf_trending_spaces", f"https://huggingface.co/spaces/{name}", f"HF Space {name}")

    def paper(arxiv_id: str, title: str) -> ExternalSignal:
        return _signal("hf_daily_papers", f"https://huggingface.co/papers/{arxiv_id}", title)

    signals = {
        "gflow4ai": repo("andrew-babo/gflow4ai", "free Windows studio for AI images"),
        "Wan 2.2 Space": space("org/wan22-i2v-lora"),
        "FLUX 3": model("black-forest-labs/flux-3-image-klein-comfy"),
        "Hy 4.1": model("tencent/Hy4.1-flash"),
        "HyperCLOVA paper": paper("2612.43893", "HyperCLOVA X OMNI: Vision-Based Tool-Use Agent"),
        "Qwen 4 repo": repo("QwenLM/Qwen4", "open-weight language models"),
        "Qwen 4": model("Qwen/Qwen4-35B-A3B"),
        "GLM-5.4": model("zai-org/GLM-5.4"),
        "vLLM for GLM-5.4": release("vllm-project/vllm", "v0.9.0", "vLLM v0.9.0 adds GLM 5.4 FP8 serving kernels"),
        "Phi-4": model("microsoft/Phi-4-mini-instruct"),
        "Phi-4 paper": paper("2612.49001", "Phi 4 Technical Report: Synthetic Data Reasoning"),
        "golden ratio phi": repo("math-org/golden-phi-rs", "computing golden ratio phi in Rust"),
        "Yi-1.5": model("01-ai/Yi-1.5-34B-Chat"),
        "SGLang for Yi-1.5": release("sgl-project/sglang", "v0.5.0", "SGLang v0.5.0 supports Yi 1.5 quantization"),
    }
    names = list(signals)
    similar = np.full((len(names), len(names)), 0.85, dtype=np.float32)
    np.fill_diagonal(similar, 1.0)
    isolated = _apply_hf_model_isolation(similar, list(signals.values()))

    unrelated = [
        ("gflow4ai", "Wan 2.2 Space"),
        ("gflow4ai", "FLUX 3"),
        ("Hy 4.1", "HyperCLOVA paper"),
        ("Phi-4", "golden ratio phi"),
        ("Phi-4", "Yi-1.5"),
    ]
    related = [
        ("Qwen 4 repo", "Qwen 4"),
        ("GLM-5.4", "vLLM for GLM-5.4"),
        ("Phi-4", "Phi-4 paper"),
        ("Yi-1.5", "SGLang for Yi-1.5"),
    ]
    for first, second in unrelated:
        assert isolated[names.index(first), names.index(second)] == 0.0, (first, second)
    for first, second in related:
        assert isolated[names.index(first), names.index(second)] == pytest.approx(0.85), (first, second)


# --- 6. Catalysts -------------------------------------------------------------------------------


@pytest.fixture
def grok_alerts(tmp_path) -> Callable[..., int]:
    """Lets the odds of one Polymarket market about Grok jump, and returns how many alerts an article on Grok gets."""
    store = StateStore(str(tmp_path / "catalysts.db"))
    article = _item(
        4318, "SpaceX-Anthropic rift over Grok puts US$120.5 billion Nvidia GPU deal in focus",
        "https://www.digitimes.com/news/a20261231VL203/anthropic-spacex-nvidia-capacity-tesla.html",
        bot_name="ai_hardware", source="DIGITIMES", specific_tech="Grok Anthropic SpaceX",
    )

    def alerts(event: str, market: str, *, minutes: int) -> int:
        shock = MarketCatalyst(
            catalyst_id=market, catalyst_type="polymarket_shock", platform="polymarket",
            label=f"Polymarket (5%, -14pp/24h): {market}", url=f"https://polymarket.com/event/{event}?market={market}",
            observed_at_utc=NOW.isoformat(), entity_aliases=["grok", "xai"], domain_keywords=["grok", "release"],
            prob_now=0.05, prob_delta_24h=-0.14, volume_24h_usd=90000.0, catalyst_strength=80.0,
        )
        now = NOW + timedelta(minutes=minutes)
        return len(retrieve_catalyst_db_context([shock], [article], state_store=store, now_utc=now))

    return alerts


def test_one_article_alerts_once_for_all_markets_of_one_event(grok_alerts) -> None:
    assert grok_alerts("xai-grok-4-release", "grok-4-dec-31", minutes=0) == 1
    assert grok_alerts("xai-grok-4-release", "grok-4-jan-31", minutes=30) == 0


def test_one_article_alerts_once_for_two_events_about_the_same_question(grok_alerts) -> None:
    """The live repeats came from two Polymarket events, `...-released-by` and `...-released-on...`."""
    by_date = "next-grok-model-4pt8-released-by"
    on_date = "next-grok-model-4pt8-released-onptptpt-20261201"
    assert grok_alerts(by_date, "next-grok-model-4pt8-released-by-december-31-2026", minutes=0) == 1
    assert grok_alerts(on_date, "will-there-be-no-next-grok-model-4pt8-release-by-december-31-2026", minutes=27) == 0
    assert grok_alerts(on_date, "will-the-next-grok-model-4pt8-be-released-on-december-31-2026", minutes=54) == 0
    another_question = "will-grok-training-be-banned-by-december-31"
    assert grok_alerts(another_question, another_question, minutes=81) == 1


# --- 7. Track 2C --------------------------------------------------------------------------------


class _AllSimilar:
    """Every text is 0.85 similar to every other one."""

    enabled = True

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
        n = len(texts)
        own = np.eye(n, n + 1, k=1) * np.sqrt(0.15)
        own[:, 0] = np.sqrt(0.85)
        return own.astype(np.float32), "fake"


def _confirming_publishers(*items: BotDBItem, store: StateStore | None = None) -> list[str]:
    """The publishers of the one 2C alert for these items, or nothing when there is no alert."""
    found = detect_specialist_convergence(
        db_items=list(items), embedding_engine=_AllSimilar(), state_store=store, now_utc=NOW  # type: ignore[arg-type]
    )
    assert len(found) <= 1
    return found[0]["publishers"] if found else []


def _techmeme(text: str) -> BotDBItem:
    url = "https://www.techmeme.com/261231/p2"
    return _item(2, "Voice assistants learn to watch", url, source="RSS / Techmeme", raw_summary=text)


def test_track2c_counts_the_site_that_published_a_story_and_not_the_channel() -> None:
    """Hacker News and Techmeme pass on stories. Two sites confirm each other through them, one site never
    confirms itself."""
    own = _item(1, "GPT Live gets full-duplex video", "https://openai.com/index/gpt-live", source="RSS / OpenAI News")
    other_site = _hn(2, "Hands on with the new voice model", "https://lab.example/voice")
    same_site = _hn(2, "Hands on with the new voice model", "https://openai.com/index/voice-tour")
    assert _confirming_publishers(own, other_site) == ["lab.example", "openai.com"]
    assert _confirming_publishers(own, same_site) == []

    first_link = _hn(1, "Voice models compared", "https://a.example/1")
    second_link = _hn(2, "A look at live video", "https://b.example/2")
    assert _confirming_publishers(first_link, second_link) == ["a.example", "b.example"]

    techmeme = '<A HREF="http://www.techmeme.com/261231/p2#a1"><IMG></A> <A HREF="{}">{}</A>'
    reuters = _techmeme(techmeme.format("https://www.reuters.com/tech/1", "Reuters"))
    openai = _techmeme(techmeme.format("https://openai.com/index/gpt-live", "OpenAI"))
    assert _confirming_publishers(own, reuters) == ["openai.com", "reuters.com"]
    assert _confirming_publishers(own, openai) == []


@pytest.mark.parametrize(
    ("byline", "own_site", "confirms"),
    [
        ("OpenAI : OpenAI launches a voice model", "https://openai.com/index/gpt-live", False),
        ("METR : Report on agent oversight", "https://metr.org/blog/oversight", False),
        ("Richard Lawler / The Verge : OpenAI launches a voice model", "https://www.theverge.com/voice", False),
        ("Richard Lawler / The Verge : OpenAI launches a voice model", "https://openai.com/index/gpt-live", True),
        ('Someone <A HREF="http://[broken">link</A>', "https://openai.com/index/gpt-live", True),
    ],
)
def test_track2c_knows_a_techmeme_story_by_its_byline_when_the_links_are_gone(
    byline: str, own_site: str, confirms: bool
) -> None:
    own = _item(1, "Full-duplex video arrives", own_site)
    assert bool(_confirming_publishers(own, _techmeme(byline))) is confirms


@pytest.mark.parametrize(
    "second_place",
    [
        "https://eprint.iacr.org/2026/3703",
        "https://semiengineering.com/flat-panels",
        "https://huggingface.co/blog/glass",
    ],
)
def test_track2c_counts_one_text_in_two_places_once_and_treats_all_sites_alike(second_place: str) -> None:
    """A magazine that reprints an abstract confirms nothing, and neither does a second archive with the same paper.
    Two different texts are two sources, also when both sites are archives."""
    abstract = (
        "Reticle-scale packages warp when an organic core and silicon expand at different rates. We build glass core "
        "interposers for an accelerator package and measure them on 48 test vehicles. Warpage falls 35% at 510 mm."
    )
    other_text = (
        "Attention caches fill the memory of a server long before its compute is used. We store cold entries on a "
        "flash tier and fetch them ahead of time, which doubles the number of users that one node can serve at equal "
        "delay."
    )

    def second(text: str) -> BotDBItem:
        title = "Keeping large panels flat (UW-Madison)"
        return _item(2, title, second_place, source="RSS / Second place", raw_summary=text)

    paper = _item(
        1, "Glass cores for reticle-scale packages", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR",
        raw_summary=abstract,
    )
    assert _confirming_publishers(paper, second(f"<p>A new technical paper: {abstract}</p>")) == []
    assert len(_confirming_publishers(paper, second(other_text))) == 2


def test_track2c_does_not_repeat_an_alert_that_was_stored_with_the_channel_name(tmp_path) -> None:
    """Older alerts name Hacker News as publisher where the linked site is named today. That alone is no news."""
    store = StateStore(str(tmp_path / "state.db"))
    keys = ["arxiv:2612.40001", "url:lab.example/panels"]
    old_alert = {
        "cluster_key": keys[0],
        "member_keys": keys,
        "independent_publishers": 2,
        "publishers": ["arxiv", "hacker_news"],
    }
    store.record_convergence_alerts([old_alert], surfaced_at_utc=_iso(5.0))

    paper = _item(1, "Glass cores for packages", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR")
    link = _hn(2, "Keeping large panels flat", "https://lab.example/panels")
    third = _item(3, "Stiff substrates without a ring", "https://other.example/stiff")
    assert _confirming_publishers(paper, link, store=store) == []
    assert _confirming_publishers(paper, link, third, store=store) == ["arxiv", "lab.example", "other.example"]


# --- 8. Daemon ----------------------------------------------------------------------------------


@pytest.fixture
def run_daemon(monkeypatch, tmp_path) -> Callable[..., tuple[list[float], list[str], int]]:
    """Runs the daemon without really sleeping. Returns its sleep times, its scans and the number of database checks."""

    def run(**settings: Any) -> tuple[list[float], list[str], int]:
        sleeps: list[float] = []
        scans: list[str] = []
        checks: list[bool] = []

        class Event:
            def is_set(self) -> bool:
                return False

            def wait(self, timeout: float = 0.0) -> bool:
                sleeps.append(timeout)
                return False

        class Watcher:
            db_configs: list[Any] = []

            def check_and_mark_changed(self, force_inspect: bool = False) -> tuple[bool, str]:
                checks.append(force_inspect)
                return False, ""

        monkeypatch.setattr("src.autonomous_daemon.threading.Event", Event)
        monkeypatch.setattr("src.autonomous_daemon.signal.signal", lambda *_: None)  # Ctrl-C stays with pytest
        run_autonomous_daemon(
            pipeline_callback=scans.append,
            watcher=Watcher(),  # type: ignore[arg-type]
            heartbeat_path=str(tmp_path / "hb.txt"),
            **settings,
        )
        return sleeps, scans, len(checks)

    return run


# With the DB watch on, it checks at the start and after the sleep
@pytest.mark.parametrize(("db_watch", "expected_checks"), [(False, 0), (True, 2)])
def test_daemon_never_sleeps_past_its_schedule_and_checks_databases_only_when_asked(
    run_daemon, db_watch: bool, expected_checks: int
) -> None:
    sleeps, scans, checks = run_daemon(
        schedule_interval_minutes=10, db_watch_poll_seconds=1500, db_watch_enabled=db_watch, max_cycles=1
    )
    assert scans == ["startup"]
    assert checks == expected_checks
    assert len(sleeps) == 1 and sleeps[0] <= 600.0


def test_heartbeat_stays_fresh_on_a_long_schedule_without_db_watch(run_daemon) -> None:
    """The container counts as unhealthy when the heartbeat is older than 45 minutes."""
    sleeps, _, _ = run_daemon(schedule_interval_minutes=120, db_watch_enabled=False, max_cycles=2)
    assert sleeps and max(sleeps) <= 45 * 60


# --- 9. Defaults --------------------------------------------------------------------------------


def test_alert_limits_are_off_unless_switched_on(tmp_path, monkeypatch) -> None:
    """No daily pacing, no cap per trend and no raised bars, neither in the code nor in `.env.example`."""
    defaults = {
        "PREVIRAL_DAILY_PACING_TARGET": ("previral_daily_pacing_target", 0),
        "MAX_TRACK2A_MATCHES_PER_CLUSTER": ("max_track2a_matches_per_cluster", 0),
        "PREVIRAL_MIN_LLM_SCORE": ("previral_min_llm_score", 72),
        "PREVIRAL_MIN_BLENDED_SCORE": ("previral_min_blended_score", 65),
        "PREVIRAL_COHORT_Z_MIN": ("previral_cohort_z_min", 1),
    }
    for key in defaults:
        monkeypatch.delenv(key, raising=False)
    for key in ("STATE_DB_PATH", "OUTPUT_JSON_PATH", "DASHBOARD_MD_PATH", "HEALTHCHECK_FILE"):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))
    monkeypatch.setattr(researcher, "load_dotenv", lambda: None)  # a real .env has its own limits, and real tokens
    used: dict[str, Any] = {}
    monkeypatch.setattr(researcher, "run_pipeline", lambda **kwargs: used.update(kwargs) or {})
    monkeypatch.setattr(sys, "argv", ["researcher", "--once", "--no-llm"])
    researcher.main()

    lines = (ROOT / ".env.example").read_text().splitlines()
    example = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    for key, (param, value) in defaults.items():
        assert float(used[param]) == value, param
        assert float(example[key]) == value, key
