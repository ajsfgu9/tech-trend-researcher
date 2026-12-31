"""Track 2B prompt test: is it the prompt or the model that decides how many arXiv papers get through?

Sends the same stored items through the prompt from before PR #28 and through today's prompt, and compares what the
LLM picks. Uses the bot's own LLM key, sends no alert and saves no result. Run it next to the live bot:

    docker compose exec tech-trend-researcher python -m src.prompt_backtest

    # Also run both prompts on the model used before PR #28
    docker compose exec tech-trend-researcher python -m src.prompt_backtest --also-model deepseek/deepseek-v4-flash

Same model, different share of arXiv: the prompt did it. Same prompt, different share: the model did it.
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from src.db_bridge import load_all_bot_databases, parse_source_db_specs
from src.llm_client import DualLLMClient
from src.models import BotDBItem
from src.previral_x import select_previral_standalone_picks
from src.scoring_backtest import _StoredEmbeddings
from src.similarity import EmbeddingEngine
from src.state_store import StateStore
from src.trend_detector import _extract_arxiv_id

LIST_SIZE = 6  # a list gives at most 3 picks, so longer lists would hide how much a prompt accepts

# The ticker hints of the old prompt, in their old order
OLD_TICKER_NAMES = {
    "$NVDA": r"nvidia|blackwell|rubin|cuda|nvlink",
    "$TSM": r"tsmc|cowos|cowos-l|cowos-s",
    "$ASML": r"asml|high-na|euv",
    "$AMD": r"amd|mi350|mi400",
    "$AVGO": r"broadcom",
    "$MU": r"micron|hbm4|hbm3e",
    "$INTC": r"intel",
    "$GOOG": r"google|deepmind|tpu",
    "$META": (
        r"meta(?:'s)?(?![a-z0-9-])(?!\s+(?:learning|analysis|analyses|heuristic|heuristics|model|models|surface|surfaces|"
        r"material|materials|atom|atoms|data|stable|stability|bolic|bolism|static|stasis|cognitive|programming|language|"
        r"study|studies|review|reviews)\b)"
    ),
    "$MSFT": r"microsoft",
    "$AMZN": r"amazon|aws|trainium",
    "$AAPL": r"apple",
    "$TSLA": r"tesla|optimus",
    "$ARM": r"arm holdings|arm cortex|arm neoverse|arm64|aarch64|armv9|armv8",
    "$QCOM": r"qualcomm",
    "$MRVL": r"marvell",
    "$ALAB": r"astera",
    "$SNPS": r"synopsys",
    "$CDNS": r"cadence",
    "$AMAT": r"applied materials",
    "$LRCX": r"lam research",
    "$IONQ": r"ionq",
    "$RGTI": r"rigetti",
    "$OKLO": r"oklo",
    "$CEG": r"constellation energy",
    "$BE": r"bloom energy",
    "$NBIS": r"nebius",
}
OLD_ARM_CHIP_RE = re.compile(
    r"(?<![a-z0-9-])arm(?:'s|-based)?\s+(?:cpu|cpus|core|cores|soc|socs|chip|chips|isa|architecture|processor|"
    r"processors|server|servers|silicon|foundry|license|licensing|ipo)\b"
    r"|\b(?:cpu|soc|isa|neoverse|cortex|graviton|grace)\s+arm(?![a-z0-9-])"
)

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
    "DM-share (+5), and read to the end (click/dwell).\n"
    "3. Substantive Reply & Quote-Tweet Polarity (0-20): Real engineering trade-offs, architectural "
    "shifts, or supply-chain stakes that spark strong replies (+5 / +20 mutual) and quote-tweets (+5).\n"
    "4. Out-of-Network X Ecosystem Reach (0-15): Connects a real technical mechanism to major "
    "ecosystems/tickers ($NVDA, $TSM, $ASML, $AMD, $AVGO, $MU, OpenAI, Anthropic, etc.) — do NOT "
    "reward empty ticker name-dropping over substantive foundational breakthroughs.\n"
    "5. Pre-Viral Timing & Anti-PR Rigor (0-10): Primary research/specialist edge ahead of mainstream "
    "X saturation. HARD REJECT corporate PR, partnerships, awards, webinars, literature surveys, "
    "minor incremental tweaks, or patch notes that trigger X's `not_interested` (-55.72) / `mute` (-58.8).\n"
    "ABSOLUTE SCORE CALIBRATION (DO NOT GRADE ON A CURVE):\n"
    "- 90-100: World-media shockwave or paradigm-shifting breakthrough engineers will quote all week.\n"
    "- 75-89: High-conviction technical breakthrough with hard empirical proof primed to travel on X.\n"
    "- 55-74: Solid routine research, survey, or incremental improvement — DO NOT SELECT.\n"
    "- <55: Routine news, PR fluff, or commentary — REJECT.\n"
    'SILENCE-BY-DEFAULT EDITORIAL RULE: Returning {"picks": []} is the expected, preferred '
    "outcome on quiet cycles. NEVER pad up to max_picks with mediocre items.\n"
    "Return strict JSON only. Do NOT write tweets or drafts."
)


def _old_tickers(it: BotDBItem) -> str:
    text = f"{it.title} {it.specific_tech} {it.bottleneck_addressed} {it.why_it_matters or ''} {it.thesis or ''}".lower()
    tags = [tag for tag, names in OLD_TICKER_NAMES.items() if re.search(rf"(?<![a-z0-9-])(?:{names})(?![a-z0-9-])", text)]
    if "$ARM" not in tags and OLD_ARM_CHIP_RE.search(text):
        tags.append("$ARM")
    return " ".join(tags[:5]) or "-"


def _old_user_prompt(items: list[BotDBItem], context: dict[str, dict[str, Any]], max_picks: int, min_llm_score: float) -> str:
    lines = []
    for it in items:
        ctx = context[it.composite_id]
        lines.append(
            f"- ID: {it.composite_id} | DB: {it.bot_name} | Age: {ctx['age_hours']:.1f}h | "
            f"Source: {it.source} ({it.source_type or 'rss'}) | Rel: {it.relevance_score:.1f} | "
            f"QuantX: {ctx['quant_previral_score']:.1f} | CohortZ: {ctx['cohort_z_score']:+.2f}σ | "
            f"Conv: {ctx['convergence_count']}x | Novelty: {ctx['corpus_novelty_pct']}% | Cashtags: {_old_tickers(it)}\n"
            f"  Title: {it.title}\n"
            f"  Domain: {it.domain} | Tech: {it.specific_tech}\n"
            f"  Bottleneck: {it.bottleneck_addressed}\n"
            f"  Why: {it.why_it_matters[:260]}\n"
            f"  Thesis: {it.thesis[:180]}"
        )
    items_block = "\n".join(lines)
    return (
        f"Evaluate these {len(items)} fresh (<72h) database items and select ONLY true outlier "
        f"breakthroughs (0 to {max_picks} items; strictly require score >= {int(round(min_llm_score))}; "
        f'return {{"picks": []}} if none unmistakably qualify):\n\n'
        f"{items_block}\n\n"
        "Return JSON with exact schema:\n"
        "{\n"
        '  "picks": [\n'
        "    {\n"
        '      "composite_id": "exact ID from above",\n'
        '      "x_virality_score": 86,\n'
        '      "target_cashtags": ["$TSM", "$NVDA"],\n'
        '      "virality_drivers": ["short technical/X driver 1", "short driver 2"]\n'
        "    }\n"
        "  ]\n"
        "}"
    )


class OldPromptClient(DualLLMClient):
    """Sends the old prompt; the answer is read by today's code, as for today's prompt."""

    _old_prompt = ""

    def score_previral_db_items_with_status(
        self,
        db_items: list[BotDBItem],
        max_picks: int = 3,
        candidate_context: dict[str, dict[str, Any]] | None = None,
        min_llm_score: float = 72.0,
    ) -> tuple[list[dict[str, Any]], bool]:
        self._old_prompt = _old_user_prompt(db_items, candidate_context or {}, max_picks, min_llm_score)
        return super().score_previral_db_items_with_status(db_items, max_picks, candidate_context, min_llm_score)

    def generate_json(self, system_prompt: str, user_prompt: str, max_retries: int | None = None) -> dict[str, Any] | None:
        return super().generate_json(OLD_SYSTEM_PROMPT, self._old_prompt, max_retries)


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
    parser = argparse.ArgumentParser(description="Compare the Track 2B prompt from before PR #28 with today's prompt")
    parser.add_argument("--max-items", type=int, default=120, help="Stored items to send (default: 120)")
    parser.add_argument("--also-model", default="", help="Run both prompts on this OpenRouter model too")
    args = parser.parse_args()

    clients: dict[str, DualLLMClient] = {}
    for model in dict.fromkeys(("", args.also_model.strip())):
        for name, kind in (("old prompt", OldPromptClient), ("today's prompt", DualLLMClient)):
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
