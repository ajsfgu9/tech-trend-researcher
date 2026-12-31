"""Regression tests for post-PR #28 live diagnostic fixes:
1. Track 2B source-neutral structural asymmetry (zero corporate allowlists or preprint penalties),
   stub-summary fallback, removal of phantom -8 PR surcharge on clean terse releases,
   publisher-blind semantic MMR shortlist diversity, unbiased Stage 2 prompt, and optional 24h pacing.
2. Yahoo Finance HTML/RSS headline company-relevance guard (blocks US sidebar stories on Asian tickers).
3. SQLite `embedding_cache` compact float32 BLOB storage, legacy JSON fallback, 30d pruning & compaction.
4. Track 2A automated GitHub CI build tag exclusion and optional per-cluster accepted match cap.
5. Output 1 Bluesky authenticated `min_engagement` enforcement and HF Space / model L1 isolation
   (including short-name versioned models like `GLM-5.4`, `Phi-4`, `Yi-1.5`).
6. Catalyst Polymarket event-level sibling-market cooldown and Track 2C dual-preprint + HN aggregator fixes.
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
    _build_semantic_eval_text,
    _score_source_asymmetry,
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


# --- 1. Track 2B zero-bias structural asymmetry, stub summary, PR surcharge, MMR & pacing ------


def test_track2b_structural_source_asymmetry_has_zero_corporate_or_preprint_bias_and_stops_phantom_pr_surcharge() -> None:
    """Primary research/release/institutional venues all score 9.0 equally (no arXiv/IEEE/ACM
    downgrade, no hardcoded big-lab allowlist favoring OpenAI over Mistral/TSMC), stub HN
    summaries fall back to `why_it_matters`, and terse real releases incur 0.0 PR penalty."""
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
    arxiv = _item(
        3,
        title="Sub-4-Bit KV-Cache Kernel for Long-Context Decoding",
        url="https://arxiv.org/abs/2612.49999",
        source="arXiv / cs.LG",
        source_type="research",
        raw_summary="Measured 2.4x decode speedup on H200.",
        relevance_score=9.0,
    )
    ieee_paper = _item(
        4,
        title="High-Density Hybrid Bonding Reliability",
        url="https://ieeexplore.ieee.org/document/999999",
        source="IEEE Transactions",
        source_type="research",
    )
    openai_post = _item(5, title="Model release", url="https://openai.com/blog/test", source="RSS / OpenAI")
    mistral_post = _item(6, title="Model release", url="https://mistral.ai/news/test", source="RSS / Mistral")
    tsmc_post = _item(7, title="Node update", url="https://tsmc.com/news/test", source="RSS / TSMC")

    assert _score_source_asymmetry(glm)[0] == 9.0
    assert _score_source_asymmetry(nsa)[0] == 9.0
    assert _score_source_asymmetry(arxiv)[0] == 9.0
    assert _score_source_asymmetry(ieee_paper)[0] == 9.0
    # Zero corporate allowlist favoritism: private company RSS blogs score identically
    assert _score_source_asymmetry(openai_post)[0] == _score_source_asymmetry(mistral_post)[0] == _score_source_asymmetry(tsmc_post)[0] == 5.0

    # Stub HN wrapper in raw_summary must fall back cleanly to why_it_matters in semantic eval text
    eval_txt = _build_semantic_eval_text(glm)
    assert "Newest Hacker News story" not in eval_txt
    assert "open-weight GLM-5.4 checkpoints" in eval_txt

    picks = select_previral_standalone_picks(
        db_items=[glm, nsa],
        llm_client=None,
        min_quant_score=0.0,
        cohort_z_min=0.0,
        max_picks=5,
        now_utc=NOW,
    )
    by_id = {p["db_item_id"]: p for p in picks}
    assert by_id[1]["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0
    assert by_id[2]["x_signal_breakdown"]["pr_fluff_penalty"] == 0.0


def test_track2b_shortlist_mmr_prevents_redundant_subtopic_cluster_from_crowding_out_distinct_verticals() -> None:
    """When 10 near-redundant arXiv papers (0.83 cosine, below 0.86 dedup) score slightly above
    3 orthogonal breakthroughs in other verticals, publisher-blind semantic MMR keeps the
    top paper at #1 while bringing all 3 distinct breakthroughs into the Stage 2 shortlist."""
    n_redundant = 10
    n_distinct = 3
    dims = n_redundant + n_distinct + 2
    c_shared = float(np.sqrt(0.83))
    c_orth = float(np.sqrt(1.0 - 0.83))

    vecs: dict[str, np.ndarray] = {}
    items: list[BotDBItem] = []

    for i in range(n_redundant):
        tag = f"redpaper{i:02d}"
        v = np.zeros(dims, dtype=np.float32)
        v[0] = c_shared
        v[i + 1] = c_orth
        vecs[tag] = v
        items.append(
            _item(
                i + 1,
                title=f"Subtopic {tag} Cuts Attention Latency 38% on Benchmarks",
                url=f"https://arxiv.org/abs/2612.{10000 + i}",
                source="arXiv / cs.LG",
                source_type="research",
                specific_tech=f"Sparse kernel {tag}",
                bottleneck_addressed=f"Long-context decode latency bottleneck {tag}",
                raw_summary=f"Experimental benchmark {tag} verified 38% latency reduction.",
                relevance_score=9.5,
            )
        )

    for j in range(n_distinct):
        tag = f"orthvert{j:02d}"
        v = np.zeros(dims, dtype=np.float32)
        v[n_redundant + 1 + j] = 1.0
        vecs[tag] = v
        items.append(
            _item(
                100 + j,
                title=f"Distinct Vertical {tag} Cuts Interconnect Power 34% in Wafer Tests",
                url=f"https://semiengineering.com/{tag}",
                source="Semiconductor Engineering",
                source_type="specialist_rss",
                specific_tech=f"Glass core substrate {tag}",
                bottleneck_addressed=f"Reticle warpage thermal power wall {tag}",
                raw_summary=f"Wafer measurement {tag} verified 34% power cut.",
                relevance_score=9.0,
            )
        )

    proto_axis = np.zeros(dims, dtype=np.float32)
    proto_axis[-1] = 1.0

    class SubtopicEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            rows = []
            for t in texts:
                low = t.lower()
                if "instruct:" in low:
                    rows.append(proto_axis)
                else:
                    rows.append(next((vec for k, vec in vecs.items() if k in low), proto_axis))
            return np.asarray(rows, dtype=np.float32), "synthetic-mmr"

    seen_shortlist: list[int] = []

    class CaptureLLM:
        def has_available_provider(self) -> bool:
            return True

        def score_previral_db_items_with_status(
            self, db_items: list[BotDBItem], **_: Any
        ) -> tuple[list[dict[str, Any]], bool]:
            seen_shortlist.extend(it.item_id for it in db_items)
            return [], True

    select_previral_standalone_picks(
        db_items=items,
        embedding_engine=SubtopicEmbedder(),  # type: ignore[arg-type]
        llm_client=CaptureLLM(),  # type: ignore[arg-type]
        min_quant_score=0.0,
        cohort_z_min=0.0,
        shortlist_size=5,
        now_utc=NOW,
    )
    assert len(seen_shortlist) == 5
    # Slot #1 stays the highest-merit arXiv paper (zero penalty on top merit)
    assert seen_shortlist[0] in range(1, n_redundant + 1)
    # All 3 distinct orthogonal breakthroughs make the 5-item shortlist instead of being crowded out
    assert {100, 101, 102}.issubset(set(seen_shortlist))


def test_track2b_llm_prompt_uses_positive_domain_fit_without_subfield_blacklists_or_anti_ablation_bias() -> None:
    """Stage 2 prompt must not hardcode subfield blacklists or penalize academic ablations."""
    captured: list[str] = []

    class CaptureSession:
        def post(self, url: str, headers: Any = None, json: Any = None, timeout: int = 60) -> _DummyResp:
            captured.append(json["messages"][0]["content"])
            return _DummyResp(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})

    llm = DualLLMClient(provider="openrouter", openrouter_api_key="k", session=CaptureSession(), max_retries=1)
    llm.score_previral_db_items_with_status([_item(1, "Test breakthrough", "https://arxiv.org/abs/2612.00001")])
    sys_prompt = captured[0]
    assert "narrow academic ablations" not in sys_prompt
    assert "observational astronomy" not in sys_prompt
    assert "no engineering or technological application" in sys_prompt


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

    # 4 recent vs target 3 -> +4.0 bump -> min_llm = 86.0 -> score 84 held back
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


def test_short_name_hf_models_merge_with_their_github_releases_and_papers() -> None:
    """Short-named models (`GLM-5.4`, `Phi-4`, `Yi-1.5`) must still merge with GitHub releases
    or papers mentioning them with spaces or hyphens (no bias against short model names)."""

    def sig(platform: str, url: str, title: str) -> ExternalSignal:
        return ExternalSignal(url, platform, platform, url, title, "", _iso(3), NOW.isoformat())

    signals = [
        sig("hf_trending_models", "https://huggingface.co/zai-org/GLM-5.4", "HF Model zai-org/GLM-5.4"),
        sig("github_releases", "https://github.com/vllm-project/vllm/releases/tag/v0.9.0", "vLLM v0.9.0 adds GLM 5.4 FP8 kernel"),
        sig("hf_trending_models", "https://huggingface.co/microsoft/Phi-4-mini-instruct", "HF Model microsoft/Phi-4-mini-instruct"),
        sig("hf_daily_papers", "https://huggingface.co/papers/2612.11111", "Phi-4 Technical Report: Compact Reasoning"),
        sig("hf_trending_models", "https://huggingface.co/01-ai/Yi-1.5-34B-Chat", "HF Model 01-ai/Yi-1.5-34B-Chat"),
        sig("github", "https://github.com/01-ai/Yi-1.5", "01-ai/Yi-1.5: Yi 1.5 open weights and evals"),
    ]
    out = _apply_hf_model_isolation(np.full((6, 6), 0.85, dtype=np.float32), signals)
    assert out[0, 1] == pytest.approx(0.85)  # GLM-5.4 <-> GLM 5.4 release
    assert out[2, 3] == pytest.approx(0.85)  # Phi-4-mini-instruct <-> Phi-4 paper
    assert out[4, 5] == pytest.approx(0.85)  # Yi-1.5-34B-Chat <-> Yi 1.5 GitHub repo
    assert out[0, 3] == 0.0  # GLM-5.4 stays isolated from Phi-4 paper
    assert out[2, 5] == 0.0  # Phi-4 stays isolated from Yi 1.5 repo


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


def test_track2c_blocks_dual_preprint_in_078_082_gap_and_excludes_hacker_news() -> None:
    """1) Dual uploads across `arxiv` + `eprint.iacr.org` at 0.79 cosine must collapse (not alert).
    2) `hacker_news` must not count as a second independent specialist venue."""
    arxiv_item = _item(
        1,
        title="Auditorus: Zero-Knowledge Verification of Post-Quantum Circuits",
        url="https://arxiv.org/abs/2612.48001",
        source="arXiv / cs.CR",
        specific_tech="Auditorus ZK post-quantum",
    )
    iacr_item = _item(
        2,
        title="Auditorus: Formal Proofs for Lattice-Based Circuits",
        url="https://eprint.iacr.org/2026/3710",
        source="IACR ePrint",
        specific_tech="Auditorus lattice ZK",
    )

    v1 = np.array([1.0, 0.0], dtype=np.float32)
    v2 = np.array([0.79, float(np.sqrt(1.0 - 0.79**2))], dtype=np.float32)

    class GapEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            return np.asarray([v1 if "verification" in t.lower() else v2 for t in texts], dtype=np.float32), "fake"

    assert detect_specialist_convergence(
        db_items=[arxiv_item, iacr_item],
        embedding_engine=GapEmbedder(),  # type: ignore[arg-type]
        now_utc=NOW,
    ) == []

    hn_item = _item(
        3,
        title="TSMC CoWoS-L interposer warpage yield study hits HN",
        url="https://news.ycombinator.com/item?id=99999",
        source="Hacker News",
        specific_tech="TSMC CoWoS-L interposer warpage",
    )
    semi_item = _item(
        4,
        title="TSMC CoWoS-L interposer warpage yield study",
        url="https://semiengineering.com/cowos-l-warpage",
        source="Semiconductor Engineering",
        specific_tech="TSMC CoWoS-L interposer warpage",
    )
    assert detect_specialist_convergence(db_items=[hn_item, semi_item], now_utc=NOW) == []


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


def test_unrelated_model_never_joins_a_github_repo_but_its_own_repo_does() -> None:
    def sig(platform: str, url: str, title: str) -> ExternalSignal:
        return ExternalSignal(url, platform, platform, url, title, "", _iso(3), NOW.isoformat())

    signals = [
        sig("github", "https://github.com/andrew-babo/gflow4ai", "andrew-babo/gflow4ai: free Windows studio for AI images"),
        sig("hf_trending_models", "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy", "HF Model black-forest-labs/flux-3-image-klein-comfy"),
        sig("github", "https://github.com/QwenLM/Qwen4", "QwenLM/Qwen4: open-weight language models"),
        sig("hf_trending_models", "https://huggingface.co/Qwen/Qwen4-35B-A3B", "HF Model Qwen/Qwen4-35B-A3B"),
    ]
    out = _apply_hf_model_isolation(np.full((4, 4), 0.85, dtype=np.float32), signals)
    assert out[0, 1] == 0.0
    assert out[2, 3] == pytest.approx(0.85)


def test_crypto_paper_archive_counts_as_primary_research_and_ieee_spectrum_as_press() -> None:
    """IACR ePrint shares primary research standing (9.0) with arXiv even when tagged `specialist_media`,
    while IEEE Spectrum scores as specialist trade press (7.5) rather than an IEEE journal paper."""
    paper = _item(1, "Feistel networks", "https://eprint.iacr.org/2026/3703", source="RSS / IACR ePrint", source_type="specialist_media")
    magazine = _item(2, "Robot hands", "https://spectrum.ieee.org/robot-hands", source="Web / IEEE Spectrum Robotics", source_type="scraped_web")
    assert _score_source_asymmetry(paper)[0] == 9.0
    assert _score_source_asymmetry(magazine)[0] == 7.5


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
