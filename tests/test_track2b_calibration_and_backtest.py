"""Regression tests for Track 2B primary-fact grounding, symmetric bottleneck vocabulary,
empirically calibrated upstream relevance_score conviction, LLM-led 0.85 blend, permanent
alert_feedback storage, and offline signal_snapshots scoring backtest."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from src.llm_client import DualLLMClient
from src.models import BotDBItem, SourceDBConfig
from src.previral_x import (
    _build_semantic_eval_text,
    _score_db_conviction,
    select_previral_standalone_picks,
)
from src.researcher import DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT, run_pipeline
from src.scoring_backtest import (
    _make_snapshot_signal_id,
    export_feedback_csv,
    format_backtest_report,
    import_feedback_csv,
    run_scoring_backtest,
)
from src.state_store import StateStore


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_item(
    idx: int,
    *,
    bot_name: str = "ai_hardware",
    url: str = "",
    title: str = "New Wafer-Level Silicon Interposer Study",
    source: str = "arXiv / cs.AR",
    source_type: str = "research",
    published_at: str = "",
    tech: str = "Silicon interposer",
    bottleneck: str = "Thermal",
    rel: float = 9.0,
    why: str = "Routine summary note.",
    thesis: str = "Background thesis.",
    raw_summary: str = "Measured wafer-level interposer characteristics in lab tests.",
) -> BotDBItem:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    pub = published_at or now_iso
    return BotDBItem(
        bot_name=bot_name,
        item_id=idx,
        composite_id=f"{bot_name}:{idx}",
        url=url or f"https://arxiv.org/abs/2612.{idx:05d}",
        title=title,
        source=source,
        source_type=source_type,
        published_at=pub,
        created_at=pub,
        domain="Semiconductors",
        bottleneck_addressed=bottleneck,
        specific_tech=tech,
        relevance_score=rel,
        why_it_matters=why,
        thesis=thesis,
        raw_summary=raw_summary,
    )


def _create_bot_db(db_path: str, rows: list[tuple[Any, ...]]) -> None:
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


def test_track2b_power_and_thermal_bottlenecks_score_symmetrically() -> None:
    """Identical items differing only in fixed upstream enum (`Thermal` vs `Power`) must score identically."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=4)).isoformat()

    item_thermal = _make_item(
        1,
        url="https://semiengineering.com/interposer-thermal-study",
        title="New Datacenter Rack Substrate Architecture",
        tech="Substrate module",
        bottleneck="Thermal",
        published_at=fresh,
        rel=9.0,
        raw_summary="Experimental rack module evaluation.",
    )
    item_power = _make_item(
        2,
        url="https://semiengineering.com/interposer-power-study",
        title="New Datacenter Rack Substrate Architecture",
        tech="Substrate module",
        bottleneck="Power",
        published_at=fresh,
        rel=9.0,
        raw_summary="Experimental rack module evaluation.",
    )

    p_th = select_previral_standalone_picks(
        db_items=[item_thermal], llm_client=None, min_quant_score=0.0, now_utc=now
    )[0]
    p_pw = select_previral_standalone_picks(
        db_items=[item_power], llm_client=None, min_quant_score=0.0, now_utc=now
    )[0]
    assert p_th["quant_previral_score"] == p_pw["quant_previral_score"]
    assert (
        p_th["x_signal_breakdown"]["semantic_breakthrough_depth"]
        == p_pw["x_signal_breakdown"]["semantic_breakthrough_depth"]
    )


def test_track2b_ignores_upstream_bot_commentary_rewording_and_fabricated_metrics() -> None:
    """Adding '40% gain' or '$NVDA' strictly inside upstream bot `why_it_matters`/`thesis` notes
    must NOT inflate Track 2B quantitative scores or semantic eval text when `raw_summary` exists."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()

    plain_notes = _make_item(
        10,
        url="https://example.com/unchanged-story-a",
        title="Modular Cryogenic Wiring Loom for Lab Cabinets",
        source="Specialist Blog",
        source_type="rss",
        tech="Cryo wiring harness",
        bottleneck="Cable routing",
        published_at=fresh,
        rel=8.0,
        why="Engineers published an overview of cabinet wiring.",
        thesis="Supports future lab setups.",
        raw_summary="A technical note describing modular cryogenic wiring looms for lab racks.",
    )
    hyped_notes = _make_item(
        11,
        url="https://example.com/unchanged-story-b",
        title="Modular Cryogenic Wiring Loom for Lab Cabinets",
        source="Specialist Blog",
        source_type="rss",
        tech="Cryo wiring harness",
        bottleneck="Cable routing",
        published_at=fresh,
        rel=8.0,
        why="Huge 40% gain and 3x breakthrough slashing NVIDIA Blackwell thermal warpage on TSMC CoWoS-L!",
        thesis="Could reshape $NVDA and $TSM datacenter unit economics with verified ablation benchmarks.",
        raw_summary="A technical note describing modular cryogenic wiring looms for lab racks.",
    )

    p_plain = select_previral_standalone_picks(
        db_items=[plain_notes], llm_client=None, min_quant_score=0.0, now_utc=now
    )[0]
    p_hyped = select_previral_standalone_picks(
        db_items=[hyped_notes], llm_client=None, min_quant_score=0.0, now_utc=now
    )[0]

    assert p_plain["quant_previral_score"] == p_hyped["quant_previral_score"]
    assert p_plain["target_cashtags"] == p_hyped["target_cashtags"] == []
    assert _build_semantic_eval_text(plain_notes) == _build_semantic_eval_text(hyped_notes)


def test_empirical_relevance_score_conviction_curve_separates_9_plus_from_routine_7_8() -> None:
    """Empirical curve calibrated to live {7,8,9,10} DB distribution:
    7.0 -> 0.0, 8.0 -> 2.5, 9.0 -> 9.5 (+7.0 pt jump for top-decile tier), 10.0 -> 14.0."""
    assert _score_db_conviction(6.0) == 0.0
    assert _score_db_conviction(7.0) == 0.0
    assert _score_db_conviction(8.0) == 2.5
    assert _score_db_conviction(8.5) == 6.0
    assert _score_db_conviction(9.0) == 9.5
    assert _score_db_conviction(10.0) == 14.0
    assert _score_db_conviction(11.0) == 14.0
    assert (_score_db_conviction(9.0) - _score_db_conviction(8.0)) > (
        _score_db_conviction(8.0) - _score_db_conviction(7.0)
    )


def test_track2b_llm_led_085_blend_via_param_env_and_run_pipeline(monkeypatch, tmp_path) -> None:
    """Track 2B supports configurable LLM-led blending (0.85 * LLM + 0.15 * Quant),
    defaulting to 0.85 in `run_pipeline()` and via `PREVIRAL_LLM_BLEND_WEIGHT`."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()

    item = _make_item(
        20,
        url="https://arxiv.org/abs/2612.20001",
        title="Co-Packaged Silicon Photonics Switch Cuts NVLink Power 46% at 3.2 Tbps",
        tech="Co-packaged silicon photonics",
        bottleneck="Optical interconnect power wall on NVIDIA racks",
        published_at=fresh,
        rel=9.0,
        raw_summary="Tape-out silicon confirms 46% lower energy (1.1 pJ/bit) at 3.2 Tbps on NVIDIA Blackwell.",
    )

    class FixedScoreLLMSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            payload = {
                "picks": [
                    {
                        "composite_id": "ai_hardware:20",
                        "x_virality_score": 90,
                        "target_cashtags": ["$NVDA"],
                        "virality_drivers": ["46% lower optical power"],
                    },
                    {
                        "composite_id": "ai_hardware:1",
                        "x_virality_score": 90,
                        "target_cashtags": ["$NVDA"],
                        "virality_drivers": ["46% lower optical power"],
                    },
                ]
            }
            return _DummyResponse(200, {"choices": [{"message": {"content": __import__("json").dumps(payload)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        openrouter_api_key="test_key",
        session=FixedScoreLLMSession(),
        max_retries=1,
    )

    # 1. Explicit llm_blend_weight=0.85
    p_param = select_previral_standalone_picks(
        db_items=[item],
        llm_client=llm,
        llm_blend_weight=0.85,
        now_utc=now,
    )[0]
    expected = round(0.85 * 90.0 + 0.15 * p_param["quant_previral_score"], 1)
    assert p_param["blended_previral_score"] == expected

    # 2. Env var PREVIRAL_LLM_BLEND_WEIGHT=0.85
    monkeypatch.setenv("PREVIRAL_LLM_BLEND_WEIGHT", "0.85")
    p_env = select_previral_standalone_picks(db_items=[item], llm_client=llm, now_utc=now)[0]
    assert p_env["blended_previral_score"] == expected

    # 3. `run_pipeline()` uses DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT == 0.85 even without env var
    monkeypatch.delenv("PREVIRAL_LLM_BLEND_WEIGHT", raising=False)
    assert DEFAULT_PREVIRAL_LLM_BLEND_WEIGHT == 0.85
    db_file = str(tmp_path / "hw" / "hw.db")
    _create_bot_db(
        db_file,
        [
            (
                item.url,
                item.title,
                item.source,
                item.source_type,
                item.published_at,
                "optics",
                item.domain,
                item.bottleneck_addressed,
                item.specific_tech,
                item.relevance_score,
                item.why_it_matters,
                item.thesis,
                item.raw_summary,
                item.created_at,
            )
        ],
    )
    payload, _md = run_pipeline(
        db_configs=[SourceDBConfig("ai_hardware", db_file)],
        state_db_path=str(tmp_path / "state.db"),
        output_json_path=str(tmp_path / "out.json"),
        dashboard_md_path=str(tmp_path / "dash.md"),
        llm_client=llm,
        external_signals_override=[],
        trigger_reason="test_blend",
    )
    pipe_pick = payload["output_2_database_viral_matches"]["previral_standalone_picks"][0]
    assert pipe_pick["composite_id"] == "ai_hardware:1"
    assert pipe_pick["blended_previral_score"] == round(
        0.85 * 90.0 + 0.15 * pipe_pick["quant_previral_score"], 1
    )


def test_alert_feedback_persistence_survives_prune_and_csv_roundtrip(tmp_path) -> None:
    """Human ground-truth feedback persists permanently across 30-day pruning and CSV export/import."""
    store = StateStore(str(tmp_path / "fb.db"))
    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()

    store.record_alert_feedback(
        url="https://arxiv.org/abs/2612.00101",
        label="gold",
        dedup_key="arxiv:2612.00101",
        track="2b",
        title="Photonic Switch Breakthrough",
        notes="Called it 2 days before HN",
        recorded_at_utc=old_ts,
    )
    store.record_alert_feedback(
        url="https://example.com/noisy-pr",
        label="junk",
        dedup_key="url:example.com/noisy-pr",
        track="2a",
        recorded_at_utc=old_ts,
    )
    with pytest.raises(ValueError):
        store.record_alert_feedback(url="https://example.com/bad", label="invalid_label")

    # Pruning old snapshots must NOT delete permanent alert_feedback
    store.prune_old_snapshots(retain_days=30)
    all_fb = store.get_alert_feedback()
    assert len(all_fb) == 2
    assert all_fb["arxiv:2612.00101"]["label"] == "gold"

    # CSV round-trip into a fresh StateStore
    csv_path = str(tmp_path / "feedback.csv")
    assert export_feedback_csv(store, csv_path) == 2
    store2 = StateStore(str(tmp_path / "fb2.db"))
    assert import_feedback_csv(store2, csv_path) == 2
    assert set(store2.get_alert_feedback().keys()) == set(all_fb.keys())


def test_offline_scoring_backtest_joins_signal_snapshots_and_human_feedback(tmp_path) -> None:
    """Offline backtest joins historical bot DB rows against `signal_snapshots` (including
    arXiv <-> HF Daily Papers URL hashes) and `alert_feedback`, reporting lift & missed breakouts."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    t_5d_ago = (now - timedelta(days=5)).isoformat()
    t_4d_ago = (now - timedelta(days=4)).isoformat()

    db_file = str(tmp_path / "hw" / "hw.db")
    state_path = str(tmp_path / "state.db")

    strong_hit_url = "https://arxiv.org/abs/2612.55555"
    missed_hit_url = "https://example.com/quiet-breakout-blog"
    quiet_miss_url = "https://www.theverge.com/2026/12/25/routine-company-newsletter"

    _create_bot_db(
        db_file,
        [
            # 1. Strong breakthrough arXiv paper -> later picked up on HF Daily Papers
            (
                strong_hit_url,
                "Co-Packaged Silicon Photonics Switch Cuts NVLink Power 46% at 3.2 Tbps",
                "arXiv / physics.optics",
                "research",
                t_5d_ago,
                "optics",
                "Photonics",
                "Optical interconnect power wall on NVIDIA Blackwell racks",
                "Monolithic silicon photonics switch",
                9.0,
                "Note.",
                "Thesis.",
                "Tape-out silicon confirms 46% lower energy (1.1 pJ/bit) at 3.2 Tbps on NVIDIA.",
                t_5d_ago,
            ),
            # 2. Low-scoring terse blog post -> later surged on Hacker News (missed breakout!)
            (
                missed_hit_url,
                "Short note on wafer logistics",
                "Personal Blog",
                "rss",
                t_5d_ago,
                "misc",
                "Packaging",
                "Routing",
                "Shipping",
                7.0,
                "Note.",
                "Thesis.",
                "Brief personal logistics note.",
                t_5d_ago,
            ),
            # 3. Mainstream PR/newsletter fluff -> never broke out externally
            (
                quiet_miss_url,
                "Quarterly newsletter and strategic partnership webinar recap",
                "The Verge",
                "rss",
                t_5d_ago,
                "news",
                "General",
                "",
                "",
                7.0,
                "Note.",
                "Thesis.",
                "Company announces partnership and webinar fireside chat.",
                t_5d_ago,
            ),
        ],
    )

    store = StateStore(state_path)
    store.update_similarity_calibration(
        model_id="qwen/qwen3-embedding-8b",
        dimensions=1536,
        observed_median=0.4274,
        observed_sigma=0.1006,
        sample_count=74917560,
    )
    # Record HF Daily Papers snapshot for the arXiv ID (tests arXiv -> HF Papers mirror matching)
    hf_sid = _make_snapshot_signal_id("hf_daily_papers", "https://huggingface.co/papers/2612.55555")
    store.record_snapshot(
        signal_id=hf_sid,
        platform="hf_daily_papers",
        observed_at_utc=t_4d_ago,
        score=85.0,
        comments=12.0,
        shares=0.0,
        engagement_total=109.0,
        engagement_rate_per_hour=18.0,
    )
    # Record HN breakout for the terse missed blog post
    hn_sid = _make_snapshot_signal_id("hacker_news", missed_hit_url)
    store.record_snapshot(
        signal_id=hn_sid,
        platform="hacker_news",
        observed_at_utc=t_4d_ago,
        score=320.0,
        comments=90.0,
        shares=0.0,
        engagement_total=500.0,
        engagement_rate_per_hour=55.0,
    )
    # Log human ground-truth feedback
    store.record_alert_feedback(strong_hit_url, "gold", dedup_key="arxiv:2612.55555", track="2b")
    store.record_alert_feedback(quiet_miss_url, "junk", dedup_key="url:theverge.com/2026/12/25/routine-company-newsletter", track="2b")

    report = run_scoring_backtest(
        db_configs=[SourceDBConfig("ai_hardware", db_file)],
        state_db_path=state_path,
        min_age_days=2.0,
        max_age_days=30.0,
        min_external_engagement=15.0,
        now_utc=now,
    )

    assert len(report["calibrations"]) == 1
    assert report["calibrations"][0]["derived_min_fit_cosine_025"] == pytest.approx(0.646, abs=0.002)
    assert report["relevance_distributions"]["combined"] == {"7.0": 2, "9.0": 1}

    px = report["snapshot_proxy_backtest"]
    assert px["evaluated_items"] == 3
    assert px["external_breakouts"] == 2
    assert px["hit_mean_quant"] > px["miss_mean_quant"]
    assert len(px["missed_breakouts_below_floor"]) == 1
    assert px["missed_breakouts_below_floor"][0]["url"] == missed_hit_url

    hf = report["human_feedback_evaluation"]
    assert hf["counts"] == {"gold": 1, "meh": 0, "junk": 1}
    assert hf["gold_mean_quant"] > hf["junk_mean_quant"]

    rendered = format_backtest_report(report)
    assert "Scoring Diagnostics & Offline Backtest" in rendered
    assert "qwen/qwen3-embedding-8b" in rendered
