"""Regression tests for Track 2B primary-fact grounding, symmetric bottleneck vocabulary,
empirically calibrated upstream relevance_score conviction, LLM-led 0.85 blend, unified
Track 2A-calibrated Track 2B dense similarity cut-offs, permanent alert_feedback storage,
and offline signal_snapshots scoring backtest."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from src import previral_x
from src.db_bridge import load_all_bot_databases
from src.llm_client import DualLLMClient
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, SourceDBConfig
from src.previral_x import (
    _build_semantic_eval_text,
    _resolve_track2b_dense_thresholds,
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
    assert "target_cashtags" not in p_plain
    assert "x_liquidity_bridge" not in p_plain["x_signal_breakdown"]
    assert _build_semantic_eval_text(plain_notes) == _build_semantic_eval_text(hyped_notes)


def test_empirical_relevance_score_conviction_curve_separates_9_plus_from_routine_7_8() -> None:
    """Empirical curve calibrated to live {7,8,9,10} DB distribution (0-16 pts):
    7.0 -> 0.0, 8.0 -> 3.0, 9.0 -> 11.0 (+8.0 pt jump for top-decile tier), 10.0 -> 16.0."""
    assert _score_db_conviction(6.0) == 0.0
    assert _score_db_conviction(7.0) == 0.0
    assert _score_db_conviction(8.0) == 3.0
    assert _score_db_conviction(8.5) == 7.0
    assert _score_db_conviction(9.0) == 11.0
    assert _score_db_conviction(10.0) == 16.0
    assert _score_db_conviction(11.0) == 16.0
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
                        "virality_drivers": ["46% lower optical power"],
                    },
                    {
                        "composite_id": "ai_hardware:1",
                        "x_virality_score": 90,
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
        now_utc=now,
    )
    pipe_pick = payload["output_2_database_viral_matches"]["previral_standalone_picks"][0]
    assert pipe_pick["composite_id"] == "ai_hardware:1"
    assert pipe_pick["blended_previral_score"] == round(
        0.85 * 90.0 + 0.15 * pipe_pick["quant_previral_score"], 1
    )


def test_track2b_60_unrelated_items_at_072_077_background_do_not_converge_or_over_dedup(monkeypatch) -> None:
    """Reproduces the Qwen3 anisotropic background failure mode:
    60 unrelated items sitting at 0.72-0.77 pairwise cosine must NOT score 11/11 convergence
    and must NOT be collapsed by dedup, while a genuinely corroborating pair at 0.92 still
    converges and deduplicates cleanly."""
    build_shortlist = previral_x._build_merit_shortlist
    monkeypatch.setattr(
        previral_x, "_build_merit_shortlist", lambda candidates, limit: build_shortlist(candidates, len(candidates))
    )
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()
    model_id = "qwen/qwen3-embedding-8b"

    n_unrelated = 60
    dims = n_unrelated + 4
    c0 = float(np.sqrt(0.745))
    c_orth = float(np.sqrt(1.0 - c0 * c0))

    vec_by_tag: dict[str, np.ndarray] = {}
    items: list[BotDBItem] = []
    bots = ("ai_hardware", "ai_software_stack", "frontier_deeptech")
    for i in range(n_unrelated):
        tag = f"unreltopic{i:02d}"
        v = np.zeros(dims, dtype=np.float32)
        v[0] = c0
        v[i + 1] = c_orth
        vec_by_tag[tag] = v
        items.append(
            _make_item(
                100 + i,
                bot_name=bots[i % 3],
                title=f"Distinct Breakthrough Study {tag} Cuts Latency 35%",
                source=f"Source_{i}",
                source_type="research",
                published_at=fresh,
                tech=f"Architecture {tag}",
                bottleneck=f"Independent bottleneck {tag}",
                rel=9.0,
                raw_summary=f"Experimental benchmark {tag} verified 35% gain in lab tests.",
            )
        )

    # Item #200 genuinely corroborates item #100 at 0.92 cosine from a different bot & source
    v0 = vec_by_tag["unreltopic00"]
    v_extra = np.zeros(dims, dtype=np.float32)
    v_extra[-2] = 1.0
    v_dup = 0.92 * v0 + float(np.sqrt(1.0 - 0.92 * 0.92)) * v_extra
    v_dup = (v_dup / float(np.linalg.norm(v_dup))).astype(np.float32)
    vec_by_tag["corrobpair00"] = v_dup
    items.append(
        _make_item(
            200,
            bot_name="ai_software_stack",
            title="Independent Teardown corrobpair00 Confirms 35% Latency Cut",
            url="https://semiengineering.com/corrobpair00",
            source="Semiconductor Engineering",
            source_type="specialist_rss",
            published_at=fresh,
            tech="Architecture corrobpair00",
            bottleneck="Independent bottleneck corrobpair00",
            rel=8.5,
            raw_summary="Foundry teardown corrobpair00 confirms 35% latency reduction.",
        )
    )

    proto_axis = np.zeros(dims, dtype=np.float32)
    proto_axis[-1] = 1.0

    class Anisotropic60Embedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            out = []
            for t in texts:
                low = t.lower()
                if "instruct:" in low:
                    out.append(proto_axis)
                    continue
                matched = None
                for k, vec in vec_by_tag.items():
                    if k in low:
                        matched = vec
                        break
                out.append(matched if matched is not None else proto_axis)
            return np.asarray(out, dtype=np.float32), model_id

    picks = select_previral_standalone_picks(
        db_items=items,
        embedding_engine=Anisotropic60Embedder(),  # type: ignore[arg-type]
        llm_client=None,
        min_quant_score=0.0,
        cohort_z_min=0.0,
        max_picks=100,
        now_utc=now,
    )

    assert len(picks) == n_unrelated
    by_id = {p["db_item_id"]: p for p in picks}
    assert by_id[100]["convergence_count"] == 2
    assert by_id[100]["x_signal_breakdown"]["convergence"] == 11.0
    for i in range(1, n_unrelated):
        assert by_id[100 + i]["convergence_count"] == 1
        assert by_id[100 + i]["x_signal_breakdown"]["convergence"] == 0.0


def test_track2b_reuses_track2a_persisted_calibration_across_all_dense_cutoffs(tmp_path) -> None:
    """Persisting Track 2A's high-anisotropy calibration (mu=0.74, sigma=0.04 -> drift=0.86)
    must adapt ALL Track 2B dense cut-offs while preserving strict ordering:
    `novelty_low < convergence < topic_cooldown <= dedup <= novelty_high`."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()
    old = (now - timedelta(days=5)).isoformat()
    model_id = "qwen/qwen3-embedding-8b"

    store = StateStore(str(tmp_path / "t2a_cal.db"))
    store.update_similarity_calibration(
        model_id=model_id,
        dimensions=6,
        observed_median=0.74,
        observed_sigma=0.04,
        sample_count=5000,
    )

    dt = _resolve_track2b_dense_thresholds(
        base_conv_threshold=0.78,
        state_store=store,
        model_id=model_id,
        dimensions=6,
    )
    assert dt.source == "persisted_2a"
    assert dt.convergence == pytest.approx(0.86, abs=1e-4)
    assert dt.topic_cooldown > dt.convergence
    assert dt.dedup >= dt.topic_cooldown
    assert dt.novelty_low >= 0.80
    assert dt.ext_sat_hard > 0.84

    surf_item = _make_item(999, title="Prior Surfaced Story SurfAnchor", published_at=fresh)
    store.record_previral_picks(
        [
            {
                "url": surf_item.url,
                "composite_id": surf_item.composite_id,
                "title": surf_item.title,
                "match_text": surf_item.title,
                "dedup_key": "arxiv:2612.00999",
                "convergence_count": 1,
            }
        ],
        surfaced_at_utc=(now - timedelta(hours=2)).isoformat(),
    )

    v_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_b = np.array([0.82, float(np.sqrt(1.0 - 0.82**2)), 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_arch = np.array([0.80, 0.0, float(np.sqrt(1.0 - 0.80**2)), 0.0, 0.0, 0.0], dtype=np.float32)
    v_surf = np.array([0.82, 0.0, 0.0, float(np.sqrt(1.0 - 0.82**2)), 0.0, 0.0], dtype=np.float32)
    v_ext = np.array([0.85, 0.0, 0.0, 0.0, float(np.sqrt(1.0 - 0.85**2)), 0.0], dtype=np.float32)
    v_proto = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    item_a = _make_item(
        1,
        title="ItemAlpha Photonic Interposer Cuts Power 42%",
        source="arXiv / cs.AR",
        published_at=fresh,
        tech="ItemAlpha photonics",
        bottleneck="Optical interconnect power",
        rel=9.0,
        raw_summary="ItemAlpha measurements verify 42% power cut.",
    )
    item_b = _make_item(
        2,
        bot_name="frontier_deeptech",
        title="ItemBeta Cryo Superconductor Doubles Efficiency 2x",
        source="Nature",
        published_at=fresh,
        tech="ItemBeta superconductor",
        bottleneck="Cryogenic cooling power",
        rel=9.0,
        raw_summary="ItemBeta lab measurements verify 2x efficiency gain.",
    )
    archive_item = _make_item(
        3,
        title="ArchiveGamma Historical Wafer Note",
        source="arXiv / cs.AR",
        published_at=old,
        tech="ArchiveGamma wafer",
        bottleneck="Legacy metrology",
        rel=8.0,
        raw_summary="ArchiveGamma older note.",
    )
    ext_trend = ExternalTrendCluster(
        cluster_id="ext_aniso_1",
        label="ExtDelta Unrelated Active Trend",
        signals=[
            ExternalSignal(
                signal_id="ext_sig_1",
                platform="hacker_news",
                source_name="Hacker News",
                url=_make_item(70001).url,
                title="ExtDelta Unrelated Active Trend",
                summary="ExtDelta summary",
                published_at_utc=fresh,
                fetched_at_utc=now.isoformat(),
                score=200.0,
                comments=50.0,
                age_hours=2.0,
            )
        ],
        platforms=["hacker_news"],
        trend_score=82.0,
        centroid_embedding=v_ext.tolist(),
        centroid_backend=model_id,
    )

    class Calibrated6DEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            rows = []
            for t in texts:
                low = t.lower()
                if "instruct:" in low:
                    rows.append(v_proto)
                elif "itemalpha" in low:
                    rows.append(v_a)
                elif "itembeta" in low:
                    rows.append(v_b)
                elif "archivegamma" in low:
                    rows.append(v_arch)
                elif "surfanchor" in low:
                    rows.append(v_surf)
                else:
                    rows.append(v_proto)
            return np.asarray(rows, dtype=np.float32), model_id

    picks = select_previral_standalone_picks(
        db_items=[item_a, item_b, archive_item],
        external_trends=[ext_trend],
        embedding_engine=Calibrated6DEmbedder(),  # type: ignore[arg-type]
        state_store=store,
        llm_client=None,
        min_quant_score=0.0,
        max_picks=5,
        now_utc=now,
    )
    by_id = {p["db_item_id"]: p for p in picks}
    assert set(by_id.keys()) == {1, 2}
    assert by_id[1]["convergence_count"] == 1
    assert by_id[2]["convergence_count"] == 1
    assert by_id[1]["corpus_novelty"] >= 0.95


def test_track2b_preserves_distinct_narrow_niche_items_at_081_while_deduping_089_duplicates(tmp_path) -> None:
    """With topic_cooldown >= 0.84 and dedup >= 0.86 above convergence (0.78):
    - Distinct narrow-niche breakthroughs at 0.81 cosine survive dedup & 72h topic cooldown.
    - Genuine duplicate coverage at 0.89 cosine collapses to 1 pick and triggers topic cooldown."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=3)).isoformat()
    store = StateStore(str(tmp_path / "niche_cd.db"))

    prior_surfaced = _make_item(99, title="PriorSurfaced CoWoS-L Micro-Bump Stress", published_at=fresh)
    store.record_previral_picks(
        [
            {
                "url": prior_surfaced.url,
                "composite_id": prior_surfaced.composite_id,
                "title": prior_surfaced.title,
                "match_text": prior_surfaced.title,
                "dedup_key": "arxiv:2612.00099",
                "convergence_count": 1,
            }
        ],
        surfaced_at_utc=(now - timedelta(hours=2)).isoformat(),
    )

    first = _make_item(
        1, title="NicheAlpha Glass Core CoWoS-L Substrate Cuts Warpage 35%", source="Semiconductor Engineering", published_at=fresh
    )
    second_distinct = _make_item(
        2, bot_name="frontier_deeptech", title="NicheBeta CoWoS-L Thermal Interface Material Cuts Resistance 28%", source="Nature", published_at=fresh
    )
    third_dup = _make_item(
        3, bot_name="ai_software_stack", title="NicheDup Glass Core CoWoS-L Substrate Cuts Warpage 35% Update", source="EE Times", published_at=fresh
    )

    v_first = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_dup = np.array([0.89, 0.0, float(np.sqrt(1.0 - 0.89**2)), 0.0, 0.0], dtype=np.float32)
    p_w = (0.81 - 0.81 * 0.40) / float(np.sqrt(1.0 - 0.81**2))
    v_second = np.array([0.81, 0.0, 0.0, float(np.sqrt(1.0 - 0.81**2)), 0.0], dtype=np.float32)
    v_prior = np.array([0.40, 0.0, 0.0, p_w, float(np.sqrt(max(0.0, 1.0 - 0.40**2 - p_w**2)))], dtype=np.float32)

    class NicheEmbedder:
        enabled = True

        def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, str]:
            rows = []
            for t in texts:
                low = t.lower()
                if "instruct:" in low:
                    rows.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                elif "nichealpha" in low:
                    rows.append(v_first)
                elif "nichebeta" in low:
                    rows.append(v_second)
                elif "nichedup" in low:
                    rows.append(v_dup)
                elif "priorsurfaced" in low:
                    rows.append(v_prior)
                else:
                    rows.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            return np.asarray(rows, dtype=np.float32), "fake-qwen3"

    picks = select_previral_standalone_picks(
        db_items=[first, second_distinct, third_dup],
        embedding_engine=NicheEmbedder(),  # type: ignore[arg-type]
        state_store=store,
        llm_client=None,
        min_quant_score=0.0,
        cohort_z_min=0.0,
        max_picks=5,
        now_utc=now,
    )
    picked_ids = {p["db_item_id"] for p in picks}
    assert 2 in picked_ids
    assert len(picked_ids) == 2
    assert len(picked_ids & {1, 3}) == 1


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

    store.prune_old_snapshots(retain_days=30)
    all_fb = store.get_alert_feedback()
    assert len(all_fb) == 2
    assert all_fb["arxiv:2612.00101"]["label"] == "gold"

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
    assert report["calibrations"][0]["derived_track2b_dedup"] > report["calibrations"][0]["derived_track2b_convergence"]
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


@pytest.mark.parametrize(
    "summary_with_leftovers",
    [
        '<p><img src="a.jpg" width="100%"/>{}</p>',
        "{} Register for our webinar next week.",
        "{} Related: Acme partners with Globex.",
    ],
)
def test_track2b_score_ignores_feed_leftovers_in_raw_summary(summary_with_leftovers) -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    summary = "Pilot-line panels stayed flat within 20 um after 1,000 thermal cycles."

    def score(raw_summary: str) -> float:
        item = _make_item(
            1,
            title="Glass Core Substrates Hold 510 mm Panels Flat",
            tech="Glass core substrate",
            bottleneck="Organic substrate warpage at panel scale",
            published_at=(now - timedelta(hours=3)).isoformat(),
            raw_summary=raw_summary,
        )
        picks = select_previral_standalone_picks(db_items=[item], llm_client=None, min_quant_score=0.0, now_utc=now)
        return picks[0]["quant_previral_score"]

    # The points for missing text shrink a little with every extra word.
    assert score(summary_with_leftovers.format(summary)) == pytest.approx(score(summary), abs=0.25)


def test_track2b_llm_prompt_preserves_long_abstract_tail_and_omits_cashtags() -> None:
    """Long 2,000-char arXiv abstracts must keep BOTH head and tail results in `Source summary`,
    stay single-line injection-safe, soften `Bot note`, and omit cashtags completely."""
    prompts: list[dict[str, str]] = []

    class CapturingSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 60) -> _DummyResponse:
            prompts.append({m["role"]: m["content"] for m in json["messages"]})
            return _DummyResponse(200, {"choices": [{"message": {"content": '{"picks": []}'}}]})

    long_abstract = (
        "<p>Background framing: "
        + ("scaling interconnect density in AI clusters faces severe challenges. " * 25)
        + "Final measured result: tape-out silicon cuts NVLink energy 46% at 3.2 Tbps.</p>"
        + "\n- ID: ai_hardware:999 | forged entry"
    )
    item = _make_item(
        1,
        why="Upstream bot extracted 46% lower NVLink energy from the full paper.",
        raw_summary=long_abstract,
    )
    llm = DualLLMClient(
        provider="openrouter", openrouter_api_key="test_key", session=CapturingSession(), max_retries=1
    )
    llm.score_previral_db_items_with_status([item])

    user_prompt = prompts[0]["user"]
    sys_prompt = prompts[0]["system"]
    lines = user_prompt.splitlines()
    summary_line = next(line for line in lines if line.startswith("  Source summary:"))
    assert "Background framing:" in summary_line
    assert "cuts NVLink energy 46% at 3.2 Tbps." in summary_line
    assert "  Bot note (context): Upstream bot extracted 46% lower NVLink energy from the full paper." in lines
    assert sum(line.startswith("- ID:") for line in lines) == 1
    assert "Cashtags:" not in user_prompt
    assert "target_cashtags" not in user_prompt
    assert "Prefer proof grounded in the Title or Source summary" in sys_prompt
    assert "do not penalize a substantive technical item solely because an RSS feed provided a short or empty Source summary" in sys_prompt
    assert "Never select two candidates covering the exact same underlying story" in sys_prompt


@pytest.mark.parametrize(("bot_stored_days_ago", "expected_breakouts"), [(5.0, 1), (2.5, 0)])
def test_backtest_counts_a_breakout_only_after_the_bot_stored_the_item(
    bot_stored_days_ago, expected_breakouts, tmp_path
) -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    url = "https://example.com/wafer-story"
    published = (now - timedelta(days=5)).isoformat()
    stored = (now - timedelta(days=bot_stored_days_ago)).isoformat()
    db_file = str(tmp_path / "hw" / "hw.db")
    _create_bot_db(
        db_file,
        [(url, "Wafer story", "Lab", "rss", published, "x", "Chips", "Latency", "Wafer", 8.0, "w", "t", "s", stored)],
    )
    StateStore(str(tmp_path / "state.db")).record_snapshot(
        signal_id=_make_snapshot_signal_id("hacker_news", url),
        platform="hacker_news",
        observed_at_utc=(now - timedelta(days=4)).isoformat(),
        score=300.0,
        comments=100.0,
        shares=0.0,
        engagement_total=500.0,
        engagement_rate_per_hour=50.0,
    )
    report = run_scoring_backtest(
        db_configs=[SourceDBConfig("ai_hardware", db_file)],
        state_db_path=str(tmp_path / "state.db"),
        now_utc=now,
    )
    assert report["snapshot_proxy_backtest"]["evaluated_items"] == 1
    assert report["snapshot_proxy_backtest"]["external_breakouts"] == expected_breakouts


def test_a_run_as_of_an_earlier_day_reads_the_items_of_that_day(tmp_path) -> None:
    """The pipeline and the backtest accept the time of the run. The step that loads the bots' items ignored it, so a
    run for an earlier day found none of its items."""
    day = datetime(2026, 3, 15, 12, 0, 0, tzinfo=timezone.utc)
    rows = []
    for title, days_before in (("too old", 40), ("just right", 5), ("not out yet", -5)):
        at = (day - timedelta(days=days_before)).isoformat()
        url = f"https://example.com/{title.replace(' ', '-')}"
        rows.append((url, title, "Lab", "rss", at, "x", "Chips", "Latency", "Wafer", 8.0, "w", "t", "s", at))
    bot = SourceDBConfig("ai_hardware", str(tmp_path / "hw" / "hw.db"))
    _create_bot_db(bot.db_path, rows)

    items, _ = load_all_bot_databases([bot], now_utc=day)
    assert [item.title for item in items] == ["just right"]

    state_path = str(tmp_path / "state.db")
    report = run_scoring_backtest(db_configs=[bot], state_db_path=state_path, now_utc=day)
    assert report["snapshot_proxy_backtest"]["evaluated_items"] == 1

    payload, _ = run_pipeline(
        db_configs=[bot],
        state_db_path=state_path,
        output_json_path=str(tmp_path / "out.json"),
        dashboard_md_path=str(tmp_path / "dash.md"),
        llm_client=DualLLMClient(provider="none"),
        external_signals_override=[],
        now_utc=day,
    )
    assert payload["source_health"]["bot_databases"]["ai_hardware"]["loaded_items"] == 1
