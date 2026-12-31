"""Track 2B prompt test: how does a change of the prompt change the picks, for papers and for everything else?

Sends the same stored items through the prompt that PR #28 brought and through today's prompt, and compares what the
LLM picks. The PR #28 prompt showed the source and up to 1,400 characters of its text, so papers came with far more
proof than a news link; today's prompt gives every item the same room and leaves the source out. Uses the bot's own
LLM key, sends no alert and saves no result. Run it next to the live bot:

    docker compose exec tech-trend-researcher python -m src.prompt_backtest

    # Also run both prompts on a second model, such as the one used before PR #28
    docker compose exec tech-trend-researcher python -m src.prompt_backtest --also-model deepseek/deepseek-v4-flash

Same model, different share of arXiv: the prompt did it. Same prompt, different share: the model did it.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from src.db_bridge import load_all_bot_databases, parse_source_db_specs
from src.llm_client import DualLLMClient, _format_source_summary
from src.models import BotDBItem
from src.previral_x import select_previral_standalone_picks
from src.scoring_backtest import _StoredEmbeddings
from src.security_utils import sanitize_single_line
from src.similarity import EmbeddingEngine
from src.state_store import StateStore
from src.trend_detector import _extract_arxiv_id

LIST_SIZE = 6  # a list gives at most 3 picks, so longer lists would hide how much a prompt accepts

OLD_SYSTEM_PROMPT = (
    "You are a ruthless principal technology research scientist and X/Twitter (AI, Semiconductor "
    "& Deep-Tech) chief editor selecting ONLY unmistakable, outlier fresh (<72h) technological "
    "developments that are BOTH technically important AND primed to break out organically on X.\n"
    "Score each candidate 0-100 across 5 pillars calibrated to technical rigor and X's Dec 2026 "
    "Phoenix (`xai-org/x-algorithm` `param.rs`) weights:\n"
    "1. Technological Breakthrough & Physical Impact (0-30): Prerequisite — breaks a fundamental "
    "hardware, compute, algorithmic, energy, materials, robotics, quantum, or biomedical bottleneck, "
    "or unlocks a step-change capability.\n"
    "2. Copy-Link & DM-Share Proof Density (0-25): Concrete numbers, yield/latency/cost deltas, "
    "open weights, or visualizable chart/table proof that engineers & analysts copy-link (+20 in Phoenix), "
    "DM-share (+5), and read to the end (click/dwell). Prefer proof grounded in the Title or Source "
    "summary; treat Bot note and Thesis as upstream bot context (discount unsupported hype, but do not "
    "penalize a substantive technical item solely because an RSS feed provided a short or empty Source summary).\n"
    "3. Substantive Reply & Quote-Tweet Polarity (0-20): Real engineering trade-offs, architectural "
    "shifts, or supply-chain stakes that spark strong replies (+5 / +20 mutual) and quote-tweets (+7).\n"
    "4. Downstream Ecosystem & Industry Reach (0-15): Magnitude of real-world impact across compute "
    "infrastructure, silicon supply chains, open-source stacks, research labs, or scientific fields — "
    "judge purely on technological leverage, never on public stock tickers or ticker name-dropping.\n"
    "5. Pre-Viral Timing & Anti-PR Rigor (0-10): Primary research/specialist edge ahead of mainstream "
    "X saturation. HARD REJECT corporate PR, partnerships, awards, webinars, literature surveys, "
    "minor incremental tweaks, or patch notes that trigger X's `not_interested` (-61.8) / `mute` (-58.8).\n"
    "DEDUP RULE: Never select two candidates covering the exact same underlying story or release; "
    "pick the single strongest primary source.\n"
    "ABSOLUTE SCORE CALIBRATION (DO NOT GRADE ON A CURVE):\n"
    "- 90-100: World-media shockwave or paradigm-shifting breakthrough engineers will quote all week.\n"
    "- 75-89: High-conviction technical breakthrough with hard empirical proof primed to travel on X.\n"
    "- 55-74: Solid routine research, survey, or incremental improvement — DO NOT SELECT.\n"
    "- <55: Routine news, PR fluff, or commentary — REJECT.\n"
    'SILENCE-BY-DEFAULT EDITORIAL RULE: Returning {"picks": []} is the expected, preferred '
    "outcome on quiet cycles. NEVER pad up to max_picks with mediocre items.\n"
    "Return strict JSON only. Do NOT write tweets or drafts."
)


def _old_item_lines(it: BotDBItem, ctx: dict[str, Any]) -> str:
    adjacent = str(ctx.get("adjacent_external_trend") or "").strip()
    return (
        f"- ID: {it.composite_id} | DB: {it.bot_name} | Age: {ctx['age_hours']:.1f}h | "
        f"Source: {it.source} ({it.source_type or 'rss'}) | Rel: {it.relevance_score:.1f} | "
        f"QuantX: {ctx['quant_previral_score']:.1f} | CohortZ: {ctx['cohort_z_score']:+.2f}σ | "
        f"Conv: {ctx['convergence_count']}x | Novelty: {ctx['corpus_novelty_pct']}%\n"
        f"  Title: {it.title}\n"
        f"  Domain: {it.domain} | Tech: {it.specific_tech}\n"
        f"  Bottleneck: {it.bottleneck_addressed}\n"
        f"  Source summary: {_format_source_summary(it.raw_summary, max_len=1400)}\n"
        f"  Bot note (context): {sanitize_single_line(it.why_it_matters, max_len=320) or '-'}\n"
        f"  Thesis: {sanitize_single_line(it.thesis, max_len=200) or '-'}"
        + (f"\n  Adjacent Active Wave: {adjacent}" if adjacent else "")
    )


class OldPromptClient(DualLLMClient):
    """Sends the PR #28 prompt: its instructions and item texts in today's frame, which has not changed."""

    _old_items = ""

    def score_previral_db_items_with_status(
        self,
        db_items: list[BotDBItem],
        max_picks: int = 3,
        candidate_context: dict[str, dict[str, Any]] | None = None,
        min_llm_score: float = 72.0,
    ) -> tuple[list[dict[str, Any]], bool]:
        self._old_items = "\n".join(_old_item_lines(it, (candidate_context or {})[it.composite_id]) for it in db_items)
        return super().score_previral_db_items_with_status(db_items, max_picks, candidate_context, min_llm_score)

    def generate_json(self, system_prompt: str, user_prompt: str, max_retries: int | None = None) -> dict[str, Any] | None:
        intro, schema = user_prompt.split("\n\n", 1)[0], user_prompt.rsplit("\n\n", 1)[1]
        return super().generate_json(OLD_SYSTEM_PROMPT, f"{intro}\n\n{self._old_items}\n\n{schema}", max_retries)


class _ListRecorder:
    """Stands in for the LLM: notes what a live scan would send and picks nothing."""

    def __init__(self) -> None:
        self.items: list[BotDBItem] = []
        self.context: dict[str, dict[str, Any]] = {}

    def has_available_provider(self) -> bool:
        return True

    def score_previral_db_items_with_status(
        self, db_items: list[BotDBItem], candidate_context: dict[str, dict[str, Any]], **_: Any
    ) -> tuple[list[dict[str, Any]], bool]:
        self.items, self.context = db_items, candidate_context
        return [], True


def _env(key: str, default: Any) -> Any:
    return type(default)(os.getenv(key, "").strip() or default)


def collect_lists(
    db_items: list[BotDBItem], embeddings: Any, max_items: int, now: datetime
) -> tuple[list[list[BotDBItem]], dict[str, dict[str, Any]]]:
    """The items that clear today's score bar, newest first, in lists as the LLM would get them."""
    recorder = _ListRecorder()
    select_previral_standalone_picks(
        db_items=db_items,
        llm_client=recorder,  # type: ignore[arg-type]
        embedding_engine=embeddings,
        lookback_hours=_env("PREVIRAL_LOOKBACK_HOURS", 72),
        min_relevance=_env("PREVIRAL_MIN_RELEVANCE", 7.0),
        min_quant_score=_env("PREVIRAL_MIN_QUANT_SCORE", 48.0),
        cohort_z_min=_env("PREVIRAL_COHORT_Z_MIN", 1.0),
        shortlist_size=max_items,
        now_utc=now,
    )
    items = sorted(recorder.items, key=lambda it: recorder.context[it.composite_id]["age_hours"])
    return [items[i : i + LIST_SIZE] for i in range(0, len(items), LIST_SIZE)], recorder.context


def compare(
    lists: list[list[BotDBItem]],
    context: dict[str, dict[str, Any]],
    clients: dict[str, DualLLMClient],
    max_picks: int,
    min_llm_score: float,
) -> tuple[list[BotDBItem], dict[str, set[str]]]:
    """Ask every client about every list. A list that one of them left unanswered counts for none of them."""
    judged: list[BotDBItem] = []
    picked: dict[str, set[str]] = {name: set() for name in clients}
    for number, items in enumerate(lists, 1):
        answers = {
            name: client.score_previral_db_items_with_status(items, max_picks, context, min_llm_score)
            for name, client in clients.items()
        }
        silent = [name for name, (_, answered) in answers.items() if not answered]
        if silent:
            print(f"list {number} of {len(lists)}: left out, no answer for {'; '.join(silent)}", flush=True)
            continue
        judged += items
        for name, (picks, _) in answers.items():
            picked[name].update(p["composite_id"] for p in picks)
        print(f"list {number} of {len(lists)}: picks {' / '.join(str(len(p)) for p, _ in answers.values())}", flush=True)
    return judged, picked


def format_report(judged: list[BotDBItem], picked: dict[str, set[str]]) -> str:
    papers = {it.composite_id for it in judged if _extract_arxiv_id(it.url)}
    others = {it.composite_id for it in judged} - papers

    def share(chosen: set[str], group: set[str]) -> str:
        return f"{len(chosen & group)} of {len(group)} ({100 * len(chosen & group) / max(1, len(group)):.0f}%)"

    width = max(len(name) for name in picked)
    lines = [f"{'':{width}}  {'arXiv picked':>18}  {'others picked':>18}"]
    lines += [f"{name:{width}}  {share(c, papers):>18}  {share(c, others):>18}" for name, c in picked.items()]
    old, new = list(picked)[:2]
    for name, only in ((old, picked[old] - picked[new]), (new, picked[new] - picked[old])):
        lines.append(f"\nPicked only by: {name}")
        lines += [f"- {it.title[:110]} ({it.url})" for it in judged if it.composite_id in only] or ["- nothing"]
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Compare the Track 2B prompt from PR #28 with today's prompt")
    parser.add_argument("--max-items", type=int, default=120, help="Stored items to send (default: 120)")
    parser.add_argument("--also-model", default="", help="Run both prompts on this OpenRouter model too")
    args = parser.parse_args()

    clients: dict[str, DualLLMClient] = {}
    for model in dict.fromkeys(("", args.also_model.strip())):
        for name, kind in (("PR #28 prompt", OldPromptClient), ("today's prompt", DualLLMClient)):
            client = kind(provider="openrouter" if model else None, fallback_provider="none", openrouter_model=model or None)
            if not client.has_available_provider():
                raise SystemExit("No LLM key found; run this inside the bot's container.")
            clients[f"{name}, {client.active_label()}"] = client

    db_items, health = load_all_bot_databases(
        parse_source_db_specs(specs_raw=os.getenv("SOURCE_DB_SPECS"), legacy_single_path=os.getenv("AI_HARDWARE_DB_PATH")),
        lookback_hours=_env("DB_LOOKBACK_HOURS", 336),
        min_relevance=_env("MIN_DB_RELEVANCE_SCORE", 7.0),
        auto_detect_single_db=os.getenv("AUTO_DETECT_SINGLE_DB", "true").strip().lower() in ("1", "true", "yes", "on"),
    )
    engine = EmbeddingEngine(state_store=StateStore(os.getenv("STATE_DB_PATH", "./data/researcher_state.db")))
    lists, context = collect_lists(db_items, _StoredEmbeddings(engine), max(1, args.max_items), datetime.now(timezone.utc))
    if not lists:
        raise SystemExit(f"No stored item clears the score bar. Bot databases: {health}")
    print(f"{sum(map(len, lists))} stored items in {len(lists)} lists, {len(lists) * len(clients)} LLM calls", flush=True)
    judged, picked = compare(lists, context, clients, _env("MAX_PREVIRAL_PICKS", 3), _env("PREVIRAL_MIN_LLM_SCORE", 72.0))
    if not judged:
        raise SystemExit("The LLM answered no list completely; see the messages above.")
    print("\n" + format_report(judged, picked))


if __name__ == "__main__":
    main()
