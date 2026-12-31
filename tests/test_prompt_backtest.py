"""The Track 2B prompt test: both prompts get the same stored items and the run leaves no trace."""

from __future__ import annotations

import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from src import prompt_backtest
from src.llm_client import DualLLMClient
from src.models import BotDBItem
from src.state_store import StateStore

TOPICS = [
    ("https://arxiv.org/abs/2612.40001", "Speculative decoding reaches 3.1x tokens per second on H200"),
    ("https://arxiv.org/abs/2612.40002", "Perovskite tandem solar cell holds 33.9% efficiency for 2000 hours"),
    ("https://arxiv.org/abs/2612.40003", "Surface code logical qubit error falls to 1e-7 per cycle"),
    ("https://semiengineering.com/hybrid-bonding", "Hybrid bonding pitch shrinks to 400 nm with 99.98% yield"),
    ("https://www.eetimes.com/gan-inverter", "GaN traction inverter cuts switching losses 62% at 800 V"),
    ("https://example.com/crispr-delivery", "Lipid nanoparticle delivers CRISPR editor to 71% of lung cells"),
    ("https://example.com/sodium-battery", "Sodium-ion pack passes 9000 cycles at 185 Wh/kg"),
    ("https://example.com/robot-hand", "Tactile robot hand folds laundry with 94% success"),
]


@pytest.fixture()
def bot(tmp_path, monkeypatch) -> StateStore:
    cols = (
        "url", "title", "source", "source_type", "published_at", "category", "hardware_domain", "bottleneck_addressed",
        "specific_tech", "relevance_score", "why_it_matters", "ai_revolution_thesis", "raw_summary", "created_at",
    )
    now = datetime.now(timezone.utc)
    with sqlite3.connect(tmp_path / "bot.db") as conn:
        conn.execute(f"CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(cols)})")
        for age, (url, title) in enumerate(TOPICS, 1):
            at = (now - timedelta(hours=age)).isoformat()
            row = (url, title, "RSS / Lab", "rss", at, "tech", "Systems", title, title, 9.5, f"Nvidia: {title}", title, title, at)
            conn.execute(f"INSERT INTO items ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", row)
    for key, value in {
        "SOURCE_DB_SPECS": f"ai_hardware={tmp_path / 'bot.db'}", "STATE_DB_PATH": str(tmp_path / "state.db"),
        "PREVIRAL_MIN_QUANT_SCORE": "1", "PREVIRAL_COHORT_Z_MIN": "-9", "LLM_PROVIDER": "openrouter",
        "LLM_FALLBACK_PROVIDER": "gemini", "OPENROUTER_API_KEY": "test-key", "OPENROUTER_MODEL": "live/model",
    }.items():
        monkeypatch.setenv(key, value)
    return StateStore(str(tmp_path / "state.db"))


def _ids(prompt: str) -> list[str]:
    return re.findall(r"^- ID: (\S+)", prompt, flags=re.M)


def test_both_prompts_and_models_judge_the_same_items_and_nothing_is_saved(bot, monkeypatch, capsys) -> None:
    calls: list[tuple[str, bool, list[str]]] = []

    def answer(self: DualLLMClient, system_prompt: str, user_prompt: str, max_retries: int | None = None) -> dict[str, Any] | None:
        is_old = "tickers ($NVDA" in system_prompt
        assert is_old == ("Cashtags: $NVDA" in user_prompt) and is_old != ("Source summary:" in user_prompt)
        ids = _ids(user_prompt)
        calls.append((self.openrouter_model, is_old, ids))
        if self.openrouter_model == "older/model" and len(ids) == 2:
            return None  # no answer for the second list: it must not count as "picked nothing"
        chosen = ids[3:5] if is_old else ids[:3]
        return {"picks": [{"composite_id": i, "x_virality_score": 80} for i in chosen]}

    monkeypatch.setattr(DualLLMClient, "_call_openrouter", answer)
    monkeypatch.setattr(sys, "argv", ["prompt_backtest", "--also-model", "older/model"])
    prompt_backtest.main()

    first, second = [ids for _, _, ids in calls[:4]], [ids for _, _, ids in calls[4:]]
    assert [c[:2] for c in calls[:4]] == [("live/model", True), ("live/model", False), ("older/model", True), ("older/model", False)]
    assert all(ids == first[0] and len(ids) == 6 for ids in first)
    assert all(ids == second[0] and len(ids) == 2 for ids in second)

    out = capsys.readouterr().out
    assert "8 stored items in 2 lists, 8 LLM calls" in out
    assert "list 2 of 2: left out, no answer for old prompt, OpenRouter (older/model)" in out
    rows = {line.split(")")[0]: re.findall(r"\d+ of \d+", line) for line in out.splitlines() if "%" in line and " of " in line}
    assert rows["old prompt, OpenRouter (live/model"] == ["0 of 3", "2 of 3"]
    assert rows["today's prompt, OpenRouter (live/model"] == ["3 of 3", "0 of 3"]
    assert out.index("Picked only by: old prompt") < out.index("GaN traction inverter") < out.index("Picked only by: today's prompt")
    assert "test-key" not in out
    with bot._connect() as conn:
        for table in ("previral_history", "previral_evaluations", "embedding_cache", "pipeline_state"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


def test_old_ticker_hints_ignore_lookalike_words() -> None:
    def hints(title: str) -> str:
        return prompt_backtest._old_tickers(BotDBItem(
            bot_name="b", item_id=1, composite_id="b:1", url="https://example.com", title=title, source="s", source_type="rss",
            published_at="", created_at="", domain="", bottleneck_addressed="", specific_tech="", relevance_score=9.0,
            why_it_matters="", thesis="", raw_summary="",
        ))

    assert hints("Meta-learning for robot arms with a meta analysis") == "-"
    assert hints("TSMC CoWoS-L for NVIDIA Rubin; Meta buys Arm-based servers") == "$NVDA $TSM $META $ARM"


def test_without_a_key_it_stops_with_a_clear_message(bot, monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(sys, "argv", ["prompt_backtest"])
    with pytest.raises(SystemExit, match="No LLM key found"):
        prompt_backtest.main()
