"""Regression tests for post-PR #28 live diagnostic fixes:
1. Track 2B without points for or against a source: same base for every item, points for text that a feed
   left out, a shortlist in pure score order and an LLM that judges blind. Also stub-summary fallback, no
   phantom -8 PR surcharge on clean terse releases, and optional rolling 24h pacing.
2. Yahoo Finance HTML/RSS headline company-relevance guard (blocks US sidebar stories on Asian tickers).
3. SQLite `embedding_cache` compact float32 BLOB storage, legacy JSON fallback, 30d pruning & compaction.
4. Track 2A automated GitHub CI build tag exclusion and optional per-cluster accepted match cap.
5. Output 1 Bluesky authenticated `min_engagement` enforcement and HF Space / model L1 isolation
   (including short-name versioned models like GLM-5.4, Phi-4, Yi-1.5).
6. Catalyst Polymarket event-level sibling-market cooldown. Track 2C counts the sites that published a story,
   not the channels that delivered it, and one text printed in two places only once.
7. Daemon sleep clamping and `db_watch_enabled=False` support.
8. Loopholes found when these fixes were replayed on live data and in the real container.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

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

NOW = datetime(2026, 12, 31, 9, 0, 0, tzinfo=timezone.utc)


def _iso(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat()


def _item(idx: int, title: str, url: str, **kw: Any) -> BotDBItem:
    pub = kw.pop("published_at", _iso(2.0))
    return BotDBItem(
        bot_name=kw.pop("bot_name", "ai_software_stack"),
        item_id=idx,
        composite_id=f"{kw.get('bot_name', 'ai_software_stack')}:{idx}",
        url=url,
        title=title,
        source=kw.pop("source", "RSS / Lab"),
        source_type=kw.pop("source_type", "rss"),
        published_at=pub,
        created_at=kw.pop("created_at", pub),
        domain=kw.pop("domain", "AI Systems"),
        bottleneck_addressed=kw.pop("bottleneck_addressed", ""),
        specific_tech=kw.pop("specific_tech", ""),
        relevance_score=kw.pop("relevance_score", 9.0),
        why_it_matters=kw.pop("why_it_matters", ""),
        thesis=kw.pop("thesis", ""),
        raw_summary=kw.pop("raw_summary", ""),
    )


class _DummyResp:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


# --- 1. Track 2B: no source points, missing text, blind LLM, stub summary, PR surcharge & pacing -


def _score(item: BotDBItem) -> dict[str, Any]:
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
    scores = {
        source: _score(_item(
            1, "Glass core interposer cuts CoWoS-L warpage 35%", url, source=source, source_type=source_type,
            specific_tech="Glass core interposer", raw_summary="Test vehicles verify 35% lower warpage at 510 mm panel size.",
        ))["quant_previral_score"]
        for url, source, source_type in places
    }
    assert len(set(scores.values())) == 1, scores


def test_track2b_gives_points_for_the_text_that_a_feed_left_out() -> None:
    """The evidence score counts what it finds in the delivered text, so a link without text lost about 7 points
    to the same story with a full abstract. Real evidence still counts more, and it stays the upper limit."""
    abstract = "Warpage falls 35% at 510 mm panel size. Vias reach a 40 um pitch at 99.2% yield. " + "We explain the process. " * 60
    full, teaser, link = (
        _score(_item(1, "Glass core interposers for large packages", "https://lab.example/1", raw_summary=text))
        for text in (abstract, abstract[:160], "")
    )
    points = [p["x_signal_breakdown"] for p in (full, teaser, link)]
    assert [b["missing_text"] for b in points] == [0.0, pytest.approx(5.3, abs=0.1), 6.0]
    dense = "Cuts latency 41% and cost 3.2x at 1.1 pJ/bit, 99.2% yield and 3.2 Tbps in an ablation on tape-out silicon; code is open source."
    best = _score(_item(1, "Glass core interposers for large packages", "https://lab.example/1", raw_summary=dense))["x_signal_breakdown"]
    assert best["copy_link_empirical_density"] + best["missing_text"] == pytest.approx(19.0, abs=0.1)
    assert full["quant_previral_score"] > link["quant_previral_score"]
    # Counters and bare links are no text
    for stub in ("Newest Hacker News story. Points: 1. Comments: 0. Text: ", "<p>https://lab.example/1</p>", "Comments"):
        assert _score(_item(1, "Glass core interposers for large packages", "https://lab.example/1", raw_summary=stub)) == link


def test_track2b_stub_summaries_use_the_note_and_get_no_phantom_pr_surcharge() -> None:
    """Terse releases with HN stub summaries fall back to `why_it_matters` in semantic eval, and incur 0.0 PR penalty."""
    glm = _item(
        1,
        title="GLM-5.4 Weights Released",
        url="https://huggingface.co/zai-org/GLM-5.4",
        source="Hugging Face",
        specific_tech="GLM-5.4 open-weight model",
        raw_summary="Newest Hacker News story. Points: 45. Comments: 12. Text: ",
        why_it_matters="Z.ai released open-weight GLM-5.4 checkpoints with strong coding and reasoning gains.",
        relevance_score=9.0,
    )
    nsa = _item(
        2,
        title="USG Follow-Up Joint Statement on Post-Quantum Cryptography",
        url="https://www.nsa.gov/Press-Room/Article/4687735/pqc",
        source="NSA",
        specific_tech="Post-Quantum Cryptography migration",
        raw_summary="",
        why_it_matters="NSA and USG agencies issued an updated post-quantum cryptography migration deadline.",
        relevance_score=9.0,
    )
    # Stub HN wrapper in raw_summary must fall back cleanly to why_it_matters in semantic eval text
    eval_txt = _build_semantic_eval_text(glm)
    assert "Newest Hacker News story" not in eval_txt
    assert "open-weight GLM-5.4 checkpoints" in eval_txt
    for item in (glm, nsa):
        assert _score(item)["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0


def test_track2b_shortlist_is_in_pure_score_order_whoever_published_it() -> None:
    def _cand(idx: int, url: str, source: str, qscore: float) -> _FreshCandidate:
        it = _item(idx, f"Breakthrough {idx}", url, source=source)
        return _FreshCandidate(item=it, dedup_key=f"k:{idx}", effective_dt=NOW, age_hours=2.0, quant_score=qscore)

    papers = [_cand(i, f"https://arxiv.org/abs/2612.{40000 + i}", "arXiv / cs.LG", 72.0 - i) for i in range(15)]
    others = [
        _cand(101, "https://huggingface.co/zai-org/GLM-5.4", "Hugging Face", 61.5),
        _cand(102, "https://tsmc.com/english/news/a14", "RSS / TSMC", 59.5),
    ]
    assert [c.item.item_id for c in _build_merit_shortlist(others + papers, limit=12)] == [*range(11), 101]
    assert [c.item.item_id for c in _build_merit_shortlist(papers, limit=12)] == list(range(12))


def test_track2b_llm_judges_blind_and_reads_the_same_room_of_text_for_every_item() -> None:
    """The prompt asks for proof. A paper came with up to 1,400 characters of it, a Hacker News link with
    `Points: 1. Comments: 0.`, which only says that the bot stored it minutes after it was posted."""
    prompts: list[str] = []

    class CaptureSession:
        def post(self, url: str, headers: Any = None, json: Any = None, timeout: int = 60) -> _DummyResp:
            prompts.append(json["messages"][1]["content"])
            return _DummyResp(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})

    llm = DualLLMClient(provider="openrouter", openrouter_api_key="k", session=CaptureSession(), max_retries=1)
    llm.score_previral_db_items_with_status([
        _item(1, "A paper", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR", source_type="research",
              raw_summary="Warpage falls 35% on glass. " * 80),
        _item(2, "A link", "https://lab.example/2", source="Hacker News / newest", source_type="community",
              raw_summary="Newest Hacker News story. Points: 1. Comments: 0."),
        _item(3, "A post", "https://lab.example/3", source="Hacker News / newest", source_type="community",
              raw_summary="Newest Hacker News story. Points: 1. Comments: 0. Text: Our kernel runs 41% faster."),
    ])
    texts = [line.removeprefix("  Source summary: ") for line in prompts[0].splitlines() if line.startswith("  Source summary:")]
    assert 300 < len(texts[0]) < 410
    assert texts[1:] == ["-", "Our kernel runs 41% faster."]
    for label in ("Source: ", "arXiv", "Hacker News", "Points:"):
        assert label not in prompts[0]


def test_track2b_llm_prompt_uses_positive_scope_without_hardcoded_field_blacklists() -> None:
    """Stage 2 prompt defines positive breakthrough scope in Pillar 1 without hardcoded field
    blacklists ('observational astronomy', 'narrow academic ablations') in Pillar 5."""
    prompts: list[str] = []

    class CaptureSession:
        def post(self, url: str, headers: Any = None, json: Any = None, timeout: int = 60) -> _DummyResp:
            prompts.append(json["messages"][0]["content"])
            return _DummyResp(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})

    llm = DualLLMClient(provider="openrouter", openrouter_api_key="k", session=CaptureSession(), max_retries=1)
    llm.score_previral_db_items_with_status([_item(1, "Test item", "https://example.com/1")])
    sys_prompt = prompts[0]
    assert "directly advances AI/compute" in sys_prompt
    assert "observational astronomy" not in sys_prompt
    assert "narrow academic ablations" not in sys_prompt


def test_track2b_rolling_24h_pacing_raises_stage2_conviction_bar_without_hard_cap(tmp_path) -> None:
    """When trailing 24h picks already reach `daily_pacing_target`, Stage 2 LLM/blended bars rise
    smoothly (+2 pts per excess pick up to +8), silencing 83-score items while still letting 92+ pass."""
    store = StateStore(str(tmp_path / "pacing.db"))
    store.record_previral_picks(
        [
            {"url": f"https://arxiv.org/abs/2612.4000{i}", "composite_id": f"b:{i}", "dedup_key": f"arxiv:2612.4000{i}"}
            for i in range(4)
        ],
        surfaced_at_utc=_iso(3.0),
    )
    assert store.count_recent_previral_picks(hours=24, now_utc=NOW) == 4

    cand = _item(
        10,
        title="Co-Packaged Silicon Photonics Cuts Switch Power 48% at 3.2 Tbps",
        url="https://semiengineering.com/cpo-48-power",
        source="Semiconductor Engineering",
        specific_tech="3.2 Tbps co-packaged silicon photonics",
        bottleneck_addressed="Datacenter optical interconnect power wall",
        raw_summary="Tape-out silicon confirms 48% power reduction at 1.1 pJ/bit and 3.2 Tbps.",
        relevance_score=9.5,
    )

    def _run_with_llm_score(score: int) -> list[dict[str, Any]]:
        class FixedLLM:
            def has_available_provider(self) -> bool:
                return True

            def score_previral_db_items_with_status(
                self, items: list[BotDBItem], max_picks: int = 3, candidate_context: Any = None, min_llm_score: float = 72.0
            ) -> tuple[list[dict[str, Any]], bool]:
                if score < min_llm_score:
                    return [], True
                return [{"composite_id": items[0].composite_id, "x_virality_score": score, "virality_drivers": ["48% cut"]}], True

        return select_previral_standalone_picks(
            db_items=[cand],
            llm_client=FixedLLM(),  # type: ignore[arg-type]
            state_store=store,
            min_quant_score=40.0,
            min_llm_score=82.0,
            min_blended_score=76.0,
            llm_blend_weight=0.85,
            daily_pacing_target=3,
            now_utc=NOW,
        )

    # 4 recent vs target 3 -> +4.0 bump -> min_llm = 86.0 -> score 84 held
    assert _run_with_llm_score(84) == []
    cand_breakout = _item(
        11,
        title="Co-Packaged Silicon Photonics Cuts Switch Power 48% at 3.2 Tbps (Foundry Tape-Out)",
        url="https://semiengineering.com/cpo-48-power-breakout",
        source="Semiconductor Engineering",
        specific_tech="3.2 Tbps co-packaged silicon photonics",
        bottleneck_addressed="Datacenter optical interconnect power wall",
        raw_summary="Tape-out silicon confirms 48% power reduction at 1.1 pJ/bit and 3.2 Tbps.",
        relevance_score=9.5,
    )

    class BreakoutLLM:
        def has_available_provider(self) -> bool:
            return True

        def score_previral_db_items_with_status(
            self, items: list[BotDBItem], max_picks: int = 3, candidate_context: Any = None, min_llm_score: float = 72.0
        ) -> tuple[list[dict[str, Any]], bool]:
            return [{"composite_id": items[0].composite_id, "x_virality_score": 92, "virality_drivers": ["48% cut"]}], True

    accepted = select_previral_standalone_picks(
        db_items=[cand_breakout],
        llm_client=BreakoutLLM(),  # type: ignore[arg-type]
        state_store=store,
        min_quant_score=40.0,
        min_llm_score=82.0,
        min_blended_score=79.0,
        llm_blend_weight=0.85,
        daily_pacing_target=3,
        now_utc=NOW,
    )
    assert len(accepted) == 1 and accepted[0]["x_virality_score"] == 92.0


# --- 2. Market scanner Yahoo HTML/RSS company-relevance filter ---------------------------------


def test_yahoo_headline_relevance_filter_blocks_us_sidebar_contamination_on_asian_tickers() -> None:
    """Generic US Yahoo Finance sidebar stories (`OpenAI`, `CrowdStrike`, `Bitcoin`) scraped from
    `/quote/6727.HK/news/` must be dropped while genuine Transwarp / Photonix / XPeng headlines pass."""
    contaminated = [
        "OpenAI's chip bet could change its IPO story",
        "CrowdStrike and Datadog surge as SaaSpocalypse 2.0 fears fade",
        "Transwarp Technology (6727.HK) surges 30% on enterprise AI database demand",
    ]
    kept = _filter_company_relevant_headlines(
        contaminated,
        sym="6727.HK",
        company_name="Transwarp Technology (Shanghai) Co., Ltd.",
    )
    assert kept == ["Transwarp Technology (6727.HK) surges 30% on enterprise AI database demand"]

    assert _filter_company_relevant_headlines(
        ["OpenAI's chip bet could change its IPO story"],
        sym="2723.HK",
        company_name="Beijing DeepZero Technology Ltd.",
    ) == []
    assert _filter_company_relevant_headlines(
        ["Photonix ships 200G EML lasers for 1.6T clusters"],
        sym="PHOTX",
        company_name="Photonix Optical Systems Inc.",
    ) == ["Photonix ships 200G EML lasers for 1.6T clusters"]


# --- 3. SQLite embedding_cache compact float32 BLOB storage, fallback & pruning ----------------


def test_embedding_cache_blob_roundtrip_legacy_json_fallback_and_compaction(tmp_path) -> None:
    """New embeddings save as compact float32 BLOBs (~5x smaller than JSON), legacy JSON rows
    still read cleanly, `prune_old_snapshots` prunes stale embeddings, and `compact_embedding_cache`
    migrates legacy JSON rows to BLOBs."""
    db_path = str(tmp_path / "state.db")
    store = StateStore(db_path)

    vec = [float(i) / 1536.0 for i in range(1536)]
    store.save_cached_embeddings("qwen/qwen3-embedding-8b", {"k_blob": vec})
    got = store.get_cached_embeddings(["k_blob"])
    assert "k_blob" in got
    assert np.allclose(got["k_blob"], vec, atol=1e-6)

    # Insert one fresh legacy JSON row and one 45-day-old legacy JSON row directly
    fresh_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO embedding_cache (cache_key, model_name, vector_json, vector_blob, created_at_utc) VALUES (?, ?, ?, NULL, ?)",
            ("k_legacy_fresh", "qwen/qwen3-embedding-8b", json.dumps(vec), fresh_iso),
        )
        conn.execute(
            "INSERT INTO embedding_cache (cache_key, model_name, vector_json, vector_blob, created_at_utc) VALUES (?, ?, ?, NULL, ?)",
            ("k_legacy_old", "qwen/qwen3-embedding-8b", json.dumps(vec), old_iso),
        )
        row_blob = conn.execute("SELECT vector_json, length(vector_blob) FROM embedding_cache WHERE cache_key = 'k_blob'").fetchone()
        assert row_blob[0] == ""
        assert row_blob[1] == 1536 * 4

    assert "k_legacy_fresh" in store.get_cached_embeddings(["k_legacy_fresh"])

    stats = store.compact_embedding_cache(retain_days=30, vacuum=True)
    assert stats["pruned"] == 1
    assert stats["converted"] == 1
    assert "k_legacy_old" not in store.get_cached_embeddings(["k_legacy_old"])
    assert np.allclose(store.get_cached_embeddings(["k_legacy_fresh"])["k_legacy_fresh"], vec, atol=1e-6)


# --- 4. Track 2A CI build tag filter & per-cluster cap -----------------------------------------


def test_track2a_drops_llamacpp_build_tags_and_enforces_per_cluster_cap() -> None:
    """Automated `llama.cpp` `b13667` tags are dropped before matching, and `max_matches_per_cluster=2`
    prevents one hub cluster from crowding out other external clusters."""
    c_hub = ExternalTrendCluster(
        cluster_id="ext_hub",
        label="Local LLM inference quantization leaderboard",
        signals=[
            ExternalSignal("s1", "hacker_news", "HN", "https://huggingface.co/spaces/openevals/local-llm-leaderboard",
                           "Local LLM inference quantization leaderboard", "", _iso(2), NOW.isoformat(), score=300.0, age_hours=2.0)
        ],
        platforms=["hacker_news"],
        trend_score=88.0,
        evidence_confidence=0.9,
        top_terms=["local", "llm", "inference", "quantization", "leaderboard"],
    )
    c_hw = ExternalTrendCluster(
        cluster_id="ext_hw",
        label="TSMC CoWoS-L interposer warpage yield study",
        signals=[
            ExternalSignal("s2", "hacker_news", "HN", "https://semiengineering.com/cowos-warpage",
                           "TSMC CoWoS-L interposer warpage yield study", "", _iso(2), NOW.isoformat(), score=120.0, age_hours=2.0)
        ],
        platforms=["hacker_news"],
        trend_score=70.0,
        evidence_confidence=0.85,
        top_terms=["tsmc", "cowos-l", "interposer", "warpage", "yield"],
    )

    db_items = [
        _item(1, "llama.cpp release b13667 local LLM quantization", "https://github.com/ggml-org/llama.cpp/releases/tag/b13667",
              specific_tech="llama.cpp local LLM quantization", relevance_score=9.5),
        _item(2, "Local LLM inference quantization benchmark alpha", "https://example.com/llm-a",
              specific_tech="local LLM quantization leaderboard alpha", relevance_score=9.4),
        _item(3, "Local LLM inference quantization benchmark beta", "https://example.com/llm-b",
              specific_tech="local LLM quantization leaderboard beta", relevance_score=9.3),
        _item(4, "Local LLM inference quantization benchmark gamma", "https://example.com/llm-c",
              specific_tech="local LLM quantization leaderboard gamma", relevance_score=9.2),
        _item(5, "TSMC CoWoS-L interposer warpage yield breakthrough", "https://semiengineering.com/cowos-warpage-2",
              bot_name="ai_hardware", specific_tech="TSMC CoWoS-L interposer warpage", relevance_score=9.0),
    ]

    res = match_db_items_to_external_trends(
        external_trends=[c_hub, c_hw],
        db_items=db_items,
        embedding_engine=None,
        llm_client=None,
        max_matches=5,
        max_matches_per_cluster=2,
        min_match_utility=20.0,
    )
    matched_ids = [m["db_item_id"] for m in res["matched_database_items"]]
    assert 1 not in matched_ids  # b13667 CI tag excluded
    assert 5 in matched_ids
    hub_count = sum(1 for m in res["matched_database_items"] if m["matched_cluster_id"] == "ext_hub")
    assert hub_count == 2


def test_track2a_reads_the_note_when_a_title_is_only_a_version_number() -> None:
    """`v1.108.34` says nothing, and its topic labels alone (`LLM inference`) would fit any broad trend."""
    note = "Fixes a race in the router that dropped streaming tool calls."
    for title, reads_note in (("v1.108.34", True), ("b13667", True), ("vLLM v0.36.0", False), ("推理引擎发布", False)):
        item = _item(1, title, "https://github.com/lab/router/releases/tag/1", specific_tech="LLM inference", why_it_matters=note)
        assert (note in item.match_text()) is reads_note, title


# --- 5. Output 1 Bluesky min_engagement & HF Space / Model L1 isolation ------------------------


def test_bluesky_authenticated_enforces_min_engagement_and_hf_l1_isolation_blocks_cross_repo_merges() -> None:
    """1) Authenticated Bluesky drops 0-engagement promo posts below `min_engagement`.
    2) Unrelated HF Spaces/models do not merge with distinct GitHub repos or arXiv papers."""

    class BskySession:
        def post(self, url: str, json: Any = None, timeout: int = 15) -> _DummyResp:
            return _DummyResp(200, {"accessJwt": "tok_ok"})

        def get(self, url: str, params: Any = None, headers: Any = None, timeout: int = 12) -> _DummyResp:
            return _DummyResp(
                200,
                {
                    "posts": [
                        {
                            "uri": "at://did:plc:spam/app.bsky.feed.post/zero",
                            "author": {"handle": "tensorwire.bsky.social"},
                            "record": {"text": "Check out local LLM quantization tools!", "createdAt": _iso(1)},
                            "likeCount": 0,
                            "replyCount": 0,
                            "repostCount": 0,
                        },
                        {
                            "uri": "at://did:plc:real/app.bsky.feed.post/viral",
                            "author": {"handle": "syseng.bsky.social"},
                            "record": {"text": "New vLLM FP4 kernel cuts latency 40% on H200", "createdAt": _iso(1)},
                            "likeCount": 25,
                            "replyCount": 4,
                            "repostCount": 8,
                        },
                    ]
                },
            )

    sigs, st = collect_bluesky_authenticated(BskySession(), "u", "p", min_engagement=10.0)  # type: ignore[arg-type]
    assert st.status == "ok"
    assert len(sigs) == 1
    assert "syseng.bsky.social" in sigs[0].url

    # L1 isolation: unrelated GitHub repo + HF Space, and unrelated HF model + HF Daily Paper
    l1_sigs = [
        ExternalSignal("gh", "github", "GitHub", "https://github.com/andrew-babo/gflow4ai",
                       "andrew-babo/gflow4ai: MCP server for Google Flow", "", _iso(3), NOW.isoformat()),
        ExternalSignal("sp", "hf_trending_spaces", "HF Spaces", "https://huggingface.co/spaces/org/wan22-i2v-lora",
                       "HF Space org/wan22-i2v-lora", "org/wan22-i2v-lora", _iso(3), NOW.isoformat()),
        ExternalSignal("md", "hf_trending_models", "HF Models", "https://huggingface.co/tencent/Hy4.1-flash",
                       "HF Model tencent/Hy4.1-flash", "tencent/Hy4.1-flash", _iso(3), NOW.isoformat()),
        ExternalSignal("pp", "hf_daily_papers", "HF Papers", "https://huggingface.co/papers/2612.43893",
                       "HyperCLOVA X OMNI: Vision-Based Tool-Use Agent", "", _iso(3), NOW.isoformat()),
    ]
    sim = np.full((4, 4), 0.85, dtype=np.float32)
    np.fill_diagonal(sim, 1.0)
    isolated = _apply_hf_model_isolation(sim, l1_sigs)
    assert isolated[0, 1] == 0.0  # gflow4ai vs unrelated Wan 2.2 Space
    assert isolated[2, 3] == 0.0  # tencent/Hy4.1-flash vs HyperCLOVA X OMNI paper


# --- 6. Catalyst Polymarket event-level cooldown & Track 2C dual-preprint / HN fixes -----------


def test_catalyst_polymarket_event_cooldown_stops_sibling_market_repeat_alerts(tmp_path) -> None:
    """When one DB article alerts on a Polymarket sub-market, sibling sub-markets of the same
    Polymarket event must not re-alert that same article during the cooldown window."""
    store = StateStore(str(tmp_path / "cat.db"))
    article = _item(
        4318,
        title="SpaceX-Anthropic rift over Grok training reshapes AI compute deals",
        url="https://www.digitimes.com/news/a20261231/spacex-anthropic-grok.html",
        bot_name="ai_hardware",
        source="DIGITIMES",
        specific_tech="Grok Anthropic SpaceX",
        relevance_score=9.0,
    )
    cat_sub1 = MarketCatalyst(
        catalyst_id="poly_sub1",
        catalyst_type="polymarket_shock",
        platform="polymarket",
        label="Polymarket (4%, -12pp/24h): Will xAI release Grok 4 by Dec 31?",
        url="https://polymarket.com/event/xai-grok-4-release?market=grok-4-dec-31",
        observed_at_utc=NOW.isoformat(),
        entity_aliases=["grok", "xai"],
        domain_keywords=["grok", "release"],
        prob_now=0.04,
        prob_delta_24h=-0.12,
        volume_24h_usd=90000.0,
        catalyst_strength=80.0,
    )
    cat_sub2 = MarketCatalyst(
        catalyst_id="poly_sub2",
        catalyst_type="polymarket_shock",
        platform="polymarket",
        label="Polymarket (95%, +11pp/24h): Will xAI release Grok 4 by Jan 31?",
        url="https://polymarket.com/event/xai-grok-4-release?market=grok-4-jan-31",
        observed_at_utc=NOW.isoformat(),
        entity_aliases=["grok", "xai"],
        domain_keywords=["grok", "release"],
        prob_now=0.95,
        prob_delta_24h=0.11,
        volume_24h_usd=90000.0,
        catalyst_strength=79.0,
    )

    m1 = retrieve_catalyst_db_context([cat_sub1], [article], state_store=store, now_utc=NOW)
    assert len(m1) == 1
    m2 = retrieve_catalyst_db_context([cat_sub2], [article], state_store=store, now_utc=NOW + timedelta(minutes=30))
    assert m2 == []


class _AllSimilar:
    """Every text is 0.85 similar to every other one."""

    enabled = True

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
        n = len(texts)
        own = np.eye(n, n + 1, k=1) * np.sqrt(0.15)
        own[:, 0] = np.sqrt(0.85)
        return own.astype(np.float32), "fake"


def _confirming_publishers(*items: BotDBItem) -> list[str]:
    found = detect_specialist_convergence(db_items=list(items), embedding_engine=_AllSimilar(), now_utc=NOW)  # type: ignore[arg-type]
    return found[0]["publishers"] if found else []


def _techmeme(idx: int, title: str, text: str) -> BotDBItem:
    return _item(idx, title, f"https://www.techmeme.com/261231/p{idx}", source="RSS / Techmeme", raw_summary=text)


def _hn(idx: int, title: str, url: str) -> BotDBItem:
    return _item(idx, title, url, source="Hacker News / newest", source_type="community",
                 raw_summary="Newest Hacker News story. Points: 1. Comments: 0.")


def test_track2c_counts_the_site_that_published_a_story_and_not_the_channel() -> None:
    """Hacker News and Techmeme pass on stories. Two sites confirm each other through them, one site never confirms itself."""
    own = _item(1, "GPT Live gets full-duplex video", "https://openai.com/index/gpt-live", source="RSS / OpenAI News")
    linked = '<A HREF="http://www.techmeme.com/261231/p2#a1"><IMG></A> <A HREF="{}">{}</A>'

    assert _confirming_publishers(own, _hn(2, "Hands on with the new voice model", "https://lab.example/voice")) == ["lab.example", "openai.com"]
    assert _confirming_publishers(own, _hn(2, "Hands on with the new voice model", "https://openai.com/index/voice-tour")) == []
    assert _confirming_publishers(_hn(1, "Voice models compared", "https://a.example/1"), _hn(2, "A look at live video", "https://b.example/2")) == ["a.example", "b.example"]

    reuters = _techmeme(2, "Voice assistants learn to watch", linked.format("https://www.reuters.com/tech/1", "Reuters"))
    assert _confirming_publishers(own, reuters) == ["openai.com", "reuters.com"]
    assert _confirming_publishers(own, _techmeme(2, "Voice assistants learn to watch", linked.format("https://openai.com/index/gpt-live", "OpenAI"))) == []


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
def test_track2c_knows_a_techmeme_story_by_its_byline_when_the_links_are_gone(byline: str, own_site: str, confirms: bool) -> None:
    pair = (_item(1, "Full-duplex video arrives", own_site), _techmeme(2, "Voice assistants learn to watch", byline))
    assert bool(_confirming_publishers(*pair)) is confirms


def test_track2c_counts_one_text_in_two_places_once_and_treats_all_sites_alike() -> None:
    """A magazine that reprints an abstract confirms nothing, and neither does a second archive with the same paper.
    Two different texts are two sources, also when both sites are archives."""
    abstract = (
        "Reticle-scale packages warp when an organic core and silicon expand at different rates. We build glass core "
        "interposers for an accelerator package and measure them on 48 test vehicles. Warpage falls 35% at 510 mm."
    )
    other = (
        "Attention caches fill the memory of a server long before its compute is used. We store cold entries on a flash "
        "tier and fetch them ahead of time, which doubles the number of users that one node can serve at equal delay."
    )
    paper = _item(1, "Glass cores for reticle-scale packages", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR", raw_summary=abstract)
    for site in ("https://eprint.iacr.org/2026/3703", "https://semiengineering.com/flat-panels", "https://huggingface.co/blog/glass"):
        reprint = _item(2, "Keeping large panels flat (UW-Madison)", site, source="RSS / Second place", raw_summary=f"<p>A new technical paper: {abstract}</p>")
        assert _confirming_publishers(paper, reprint) == [], site
        assert len(_confirming_publishers(paper, _item(2, "Keeping large panels flat", site, source="RSS / Second place", raw_summary=other))) == 2, site


def test_track2c_does_not_repeat_an_alert_that_was_stored_with_the_channel_name(tmp_path) -> None:
    """Older alerts name Hacker News as publisher where the linked site is named today. That alone is no news."""
    store = StateStore(str(tmp_path / "s.db"))
    keys = ["arxiv:2612.40001", "url:lab.example/panels"]
    store.record_convergence_alerts(
        [{"cluster_key": keys[0], "member_keys": keys, "independent_publishers": 2, "publishers": ["arxiv", "hacker_news"]}],
        surfaced_at_utc=_iso(5.0),
    )

    def alerts(*items: BotDBItem) -> list[list[str]]:
        found = detect_specialist_convergence(db_items=list(items), embedding_engine=_AllSimilar(), state_store=store, now_utc=NOW)  # type: ignore[arg-type]
        return [c["publishers"] for c in found]

    paper = _item(1, "Glass cores for packages", "https://arxiv.org/abs/2612.40001", source="arXiv / cs.AR")
    link = _hn(2, "Keeping large panels flat", "https://lab.example/panels")
    assert alerts(paper, link) == []
    third = _item(3, "Stiff substrates without a ring", "https://other.example/stiff", source="RSS / Other")
    assert alerts(paper, link, third) == [["arxiv", "lab.example", "other.example"]]


# --- 7. Daemon sleep clamping & DB_WATCH_ENABLED=false -----------------------------------------


def test_daemon_clamps_sleep_to_schedule_interval_and_respects_db_watch_disabled(monkeypatch, tmp_path) -> None:
    """When `db_watch_enabled=False`, watcher is never polled and wait timeout equals `schedule_interval_minutes`;
    when `db_watch_enabled=True` with a large `db_watch_poll_seconds=1500`, wait timeout clamps to 600s."""
    waits: list[float] = []
    watcher_calls = 0
    runs: list[str] = []

    class FakeWatcher:
        db_configs: list[Any] = []

        def check_and_mark_changed(self, force_inspect: bool = False) -> tuple[bool, str]:
            nonlocal watcher_calls
            watcher_calls += 1
            return False, ""

    class FakeEvent:
        def is_set(self) -> bool:
            return False

        def set(self) -> None:
            pass

        def wait(self, timeout: float = 0.0) -> bool:
            waits.append(timeout)
            return False

    monkeypatch.setattr("src.autonomous_daemon.threading.Event", FakeEvent)
    run_autonomous_daemon(
        pipeline_callback=runs.append,
        watcher=FakeWatcher(),  # type: ignore[arg-type]
        schedule_interval_minutes=10,
        db_watch_poll_seconds=1500,
        db_watch_enabled=False,
        heartbeat_path=str(tmp_path / "hb.txt"),
        max_cycles=1,
    )
    assert watcher_calls == 0
    assert runs == ["startup"]
    assert len(waits) == 1 and waits[0] <= 600.0

    waits.clear()
    run_autonomous_daemon(
        pipeline_callback=runs.append,
        watcher=FakeWatcher(),  # type: ignore[arg-type]
        schedule_interval_minutes=10,
        db_watch_poll_seconds=1500,
        db_watch_enabled=True,
        heartbeat_path=str(tmp_path / "hb.txt"),
        max_cycles=1,
    )
    assert watcher_calls == 2  # startup force_inspect + 1 loop cycle
    assert len(waits) == 1 and waits[0] <= 600.0


def test_state_store_needs_embedding_compaction_detects_legacy_json(tmp_path) -> None:
    """Auto-compaction detector returns True when legacy JSON vectors exist and False after compaction."""
    store = StateStore(str(tmp_path / "auto_compact.db"))
    assert store.needs_embedding_compaction() is False
    now_iso = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO embedding_cache (cache_key, model_name, vector_json, vector_blob, created_at_utc) VALUES (?, ?, ?, NULL, ?)",
            ("legacy_k", "qwen/qwen3-embedding-8b", "[0.1, 0.2, 0.3, 0.4]", now_iso),
        )
    assert store.needs_embedding_compaction() is True
    stats = store.compact_embedding_cache(retain_days=30, vacuum=True)
    assert stats["converted"] == 1
    assert store.needs_embedding_compaction() is False


# --- 8. Loopholes found when these fixes were replayed on live data and in the real container ---

ROOT = Path(__file__).resolve().parent.parent


def _legacy_store(path: Path, rows: int) -> StateStore:
    store = StateStore(str(path))
    now_iso = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.executemany(
            "INSERT INTO embedding_cache (cache_key, model_name, vector_json, created_at_utc) VALUES (?, 'm', '[0.5, 0.25]', ?)",
            [(f"k{i:03d}", now_iso) for i in range(rows)],
        )
    return store


def _converted(store: StateStore) -> int:
    with store._connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM embedding_cache WHERE vector_blob IS NOT NULL").fetchone()[0]


def test_failed_vacuum_never_keeps_the_bot_from_starting(tmp_path, monkeypatch) -> None:
    """`VACUUM` copies the database into the temp folder. The container's /tmp holds 128 MB, so it failed with
    `database or disk is full` on every start and the bot restarted forever without scanning once."""
    store = _legacy_store(tmp_path / "state.db", 3)
    real_connect = sqlite3.connect

    class FullDisk(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            if sql == "VACUUM":
                raise sqlite3.OperationalError("database or disk is full")
            return super().execute(sql, *args)

    monkeypatch.setattr("src.state_store.sqlite3.connect", lambda *a, **k: real_connect(*a, factory=FullDisk, **k))
    assert researcher._compact_state_db(store.db_path) is False
    assert _converted(store) == 3
    monkeypatch.undo()
    assert researcher._compact_state_db(store.db_path, force=True) is True
    assert "SQLITE_TMPDIR=/app/data" in (ROOT / "Dockerfile").read_text()


def test_interrupted_compaction_keeps_the_batches_already_converted(tmp_path, monkeypatch) -> None:
    store = _legacy_store(tmp_path / "state.db", 120)
    real_loads, calls = json.loads, []

    def loads(raw: str) -> Any:
        calls.append(raw)
        if len(calls) > 70:
            raise KeyboardInterrupt
        return real_loads(raw)

    monkeypatch.setattr("src.state_store.json.loads", loads)
    with pytest.raises(KeyboardInterrupt):
        store.compact_embedding_cache(batch_size=50)
    assert _converted(store) == 50


def test_alert_limits_are_off_unless_switched_on(tmp_path, monkeypatch) -> None:
    """The number of alerts is not limited by default: no daily pacing, no cap per trend, no raised bars."""
    keys = {
        "PREVIRAL_DAILY_PACING_TARGET": ("previral_daily_pacing_target", 0),
        "MAX_TRACK2A_MATCHES_PER_CLUSTER": ("max_track2a_matches_per_cluster", 0),
        "PREVIRAL_MIN_LLM_SCORE": ("previral_min_llm_score", 72),
        "PREVIRAL_MIN_BLENDED_SCORE": ("previral_min_blended_score", 65),
        "PREVIRAL_COHORT_Z_MIN": ("previral_cohort_z_min", 1),
    }
    example = dict(line.split("=", 1) for line in (ROOT / ".env.example").read_text().splitlines() if "=" in line and not line.startswith("#"))
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    for key, name in (("STATE_DB_PATH", "s.db"), ("OUTPUT_JSON_PATH", "o.json"), ("DASHBOARD_MD_PATH", "d.md"), ("HEALTHCHECK_FILE", "hb.txt")):
        monkeypatch.setenv(key, str(tmp_path / name))
    seen: dict[str, Any] = {}
    monkeypatch.setattr(researcher, "run_pipeline", lambda **kw: seen.update(kw) or {})
    monkeypatch.setattr(sys, "argv", ["researcher", "--once", "--no-llm"])
    researcher.main()
    for key, (param, value) in keys.items():
        assert float(seen[param]) == value, param
        assert float(example[key]) == value, key


def test_pacing_holds_a_pick_back_instead_of_rejecting_it_for_good(tmp_path) -> None:
    store = StateStore(str(tmp_path / "pacing.db"))
    store.record_previral_picks(
        [{"url": f"https://arxiv.org/abs/2612.5000{i}", "composite_id": f"b:{i}", "dedup_key": f"arxiv:2612.5000{i}"} for i in range(4)],
        surfaced_at_utc=_iso(3.0),
    )
    cand = _item(
        10,
        title="Co-Packaged Silicon Photonics Cuts Switch Power 48% at 3.2 Tbps",
        url="https://semiengineering.com/cpo-48-power",
        source="Semiconductor Engineering",
        specific_tech="3.2 Tbps co-packaged silicon photonics",
        raw_summary="Tape-out silicon confirms 48% power reduction at 1.1 pJ/bit and 3.2 Tbps.",
        relevance_score=9.5,
    )

    class HonestLLM:
        """Scores the item 75 and, as the prompt asks, leaves it out when the bar is higher."""

        def has_available_provider(self) -> bool:
            return True

        def score_previral_db_items_with_status(self, items: list[BotDBItem], min_llm_score: float = 72.0, **_: Any) -> tuple[list[dict[str, Any]], bool]:
            picks = [{"composite_id": i.composite_id, "x_virality_score": 75, "virality_drivers": []} for i in items]
            return (picks if min_llm_score <= 75 else []), True

    def scan(target: int) -> int:
        return len(select_previral_standalone_picks(
            db_items=[cand], llm_client=HonestLLM(), state_store=store, min_quant_score=40.0,  # type: ignore[arg-type]
            min_llm_score=72.0, min_blended_score=65.0, llm_blend_weight=0.85, daily_pacing_target=target, now_utc=NOW,
        ))

    assert scan(target=3) == 0
    assert scan(target=0) == 1


def test_one_article_alerts_once_for_two_events_about_the_same_question(tmp_path) -> None:
    """The live repeats came from two Polymarket events, `...-released-by` and `...-released-on...`."""
    store = StateStore(str(tmp_path / "cat.db"))
    article = _item(
        4318, title="SpaceX-Anthropic rift over Grok puts US$120.5 billion Nvidia GPU deal in focus",
        url="https://www.digitimes.com/news/a20261231VL203/anthropic-spacex-nvidia-capacity-tesla.html",
        bot_name="ai_hardware", source="DIGITIMES", specific_tech="Grok Anthropic SpaceX",
    )

    def alerts(event: str, market: str, minutes: int) -> int:
        cat = MarketCatalyst(
            catalyst_id=market, catalyst_type="polymarket_shock", platform="polymarket", label=market,
            url=f"https://polymarket.com/event/{event}?market={market}", observed_at_utc=NOW.isoformat(),
            entity_aliases=["grok"], domain_keywords=["grok"], prob_now=0.05, prob_delta_24h=-0.14,
            volume_24h_usd=90000.0, catalyst_strength=80.0,
        )
        return len(retrieve_catalyst_db_context([cat], [article], state_store=store, now_utc=NOW + timedelta(minutes=minutes)))

    on_event = "next-grok-model-4pt8-released-onptptpt-20261201"
    assert alerts("next-grok-model-4pt8-released-by", "next-grok-model-4pt8-released-by-december-31-2026", 0) == 1
    assert alerts(on_event, "will-there-be-no-next-grok-model-4pt8-release-by-december-31-2026", 27) == 0
    assert alerts(on_event, "will-the-next-grok-model-4pt8-be-released-on-december-31-2026", 54) == 0
    assert alerts("will-grok-training-be-banned-by-december-31", "will-grok-training-be-banned-by-december-31", 81) == 1


@pytest.mark.parametrize(
    ("sym", "name", "sidebar", "news"),
    [
        ("ONTO", "Onto Innovation Inc.", "Bitcoin holds onto gains as innovation funds rally", "ONTO wins HBM inspection order"),
        ("NET", "Cloudflare, Inc.", "Bitcoin funds see net inflows return", "Cloudflare falls after outage"),
        ("0901.HK", "Shenzhen SDMC Technology Co., Ltd.", "Shenzhen technology index rises", "SDMC wins smart-home order"),
        ("6651.HK", "Beijing 51World Digital Twin Technology Co., Ltd.", "51 digital twin startups to watch", "51World jumps after robotics deal"),
    ],
)
def test_headline_filter_reads_everyday_words_and_short_brand_names_correctly(sym: str, name: str, sidebar: str, news: str) -> None:
    assert _filter_company_relevant_headlines([sidebar, news], sym=sym, company_name=name) == [news]


def test_unrelated_model_never_joins_a_github_repo_but_its_own_repo_and_short_names_do() -> None:
    def sig(platform: str, url: str, title: str) -> ExternalSignal:
        return ExternalSignal(url, platform, platform, url, title, "", _iso(3), NOW.isoformat())

    signals = [
        sig("github", "https://github.com/andrew-babo/gflow4ai", "andrew-babo/gflow4ai: free Windows studio for AI images"),
        sig("hf_trending_models", "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy", "HF Model black-forest-labs/flux-3-image-klein-comfy"),
        sig("github", "https://github.com/QwenLM/Qwen4", "QwenLM/Qwen4: open-weight language models"),
        sig("hf_trending_models", "https://huggingface.co/Qwen/Qwen4-35B-A3B", "HF Model Qwen/Qwen4-35B-A3B"),
        sig("hf_trending_models", "https://huggingface.co/zai-org/GLM-5.4", "HF Model zai-org/GLM-5.4"),
        sig("github_releases", "https://github.com/vllm-project/vllm/releases/tag/v0.9.0", "vLLM v0.9.0 adds GLM 5.4 FP8 serving kernels"),
        sig("hf_trending_models", "https://huggingface.co/microsoft/Phi-4-mini-instruct", "HF Model microsoft/Phi-4-mini-instruct"),
        sig("hf_daily_papers", "https://huggingface.co/papers/2612.49001", "Phi 4 Technical Report: Synthetic Data Reasoning"),
        sig("github", "https://github.com/math-org/golden-phi-rs", "math-org/golden-phi-rs: computing golden ratio phi in Rust"),
        sig("hf_trending_models", "https://huggingface.co/01-ai/Yi-1.5-34B-Chat", "HF Model 01-ai/Yi-1.5-34B-Chat"),
        sig("github_releases", "https://github.com/sgl-project/sglang/releases/tag/v0.5.0", "SGLang v0.5.0 supports Yi 1.5 quantization"),
    ]
    n = len(signals)
    sim = np.full((n, n), 0.85, dtype=np.float32)
    np.fill_diagonal(sim, 1.0)
    out = _apply_hf_model_isolation(sim, signals)
    assert out[0, 1] == 0.0  # gflow4ai vs unrelated flux-3
    assert out[2, 3] == pytest.approx(0.85)  # Qwen4 repo vs Qwen4 model
    assert out[4, 5] == pytest.approx(0.85)  # GLM-5.4 model vs vLLM GLM 5.4 release
    assert out[6, 7] == pytest.approx(0.85)  # Phi-4 model vs Phi 4 paper
    assert out[6, 8] == 0.0  # Phi-4 model vs unrelated golden ratio phi repo
    assert out[9, 10] == pytest.approx(0.85)  # Yi-1.5 model vs SGLang Yi 1.5 release


def test_heartbeat_stays_fresh_on_a_long_schedule_without_db_watch(monkeypatch, tmp_path) -> None:
    """The container counts as unhealthy when the heartbeat is older than 45 minutes."""
    waits: list[float] = []

    class FakeEvent:
        def is_set(self) -> bool:
            return False

        def wait(self, timeout: float = 0.0) -> bool:
            waits.append(timeout)
            return False

    class Watcher:
        db_configs: list[Any] = []

    monkeypatch.setattr("src.autonomous_daemon.threading.Event", FakeEvent)
    run_autonomous_daemon(
        pipeline_callback=lambda _reason: None, watcher=Watcher(), schedule_interval_minutes=120,  # type: ignore[arg-type]
        db_watch_enabled=False, heartbeat_path=str(tmp_path / "hb.txt"), max_cycles=2,
    )
    assert waits and max(waits) <= 45 * 60
