"""Dual-provider LLM client (OpenRouter + Official Gemini API with automatic failover).

Mirrors the exact `.env` contract and hardened calling semantics of:
- jijiji88888/ai-hardware-bot
- ajsfgu9/frontier-deeptech-bot
- ajsfgu9/ai-software-stack-quantum-bot

Security & reliability:
- Sends Gemini credentials via `x-goog-api-key` header (never `?key=` in URLs).
- Filters Gemini `thought: true` parts before JSON parsing.
- Supports configurable `OPENROUTER_MODEL` and `GEMINI_MODEL` (default `gemini-3.5-flash-lite`).
- Retries transient 429/5xx failures with exponential backoff and fails over to
  `LLM_FALLBACK_PROVIDER` if configured.
- Trips a per-provider circuit breaker on non-retryable auth/billing errors
  (HTTP 401/402/403) so an expired API key fails fast once instead of spamming
  dozens of doomed requests every pipeline cycle.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

from src.http_client import build_http_session
from src.models import BotDBItem, ExternalTrendCluster

log = logging.getLogger(__name__)

SUPPORTED_LLM_PROVIDERS = {"openrouter", "gemini", "none"}
AUTH_FAILURE_STATUS_CODES = frozenset({401, 402, 403})
DEFAULT_AUTH_COOLDOWN_SECONDS = 3600.0
VALID_X_ARCHETYPES = frozenset(
    {
        "contrarian_bottleneck",
        "benchmark_shock",
        "supply_chain_alpha",
        "architecture_breakdown",
        "david_vs_goliath",
    }
)
VALID_X_FORMATS = frozenset(
    {
        "single_post_with_chart",
        "3_post_mini_thread",
        "quote_tweet_sniper",
    }
)


def normalize_provider(name: str | None) -> str:
    val = (name or "").strip().lower()
    if val in {"google", "gemini-official", "google-gemini"}:
        return "gemini"
    return val


def parse_llm_json(text: str, provider_name: str = "LLM") -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError(f"{provider_name} returned empty text.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError(f"{provider_name} JSON response was not an object.")
    return parsed


class DualLLMClient:
    """OpenRouter + Official Gemini API JSON client with configurable failover and auth circuit breaker."""

    def __init__(
        self,
        provider: str | None = None,
        fallback_provider: str | None = None,
        openrouter_api_key: str | None = None,
        openrouter_model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        session: requests.Session | None = None,
        max_retries: int = 3,
        auth_cooldown_seconds: float | None = None,
    ) -> None:
        raw_primary = provider if provider is not None else os.getenv("LLM_PROVIDER", "openrouter")
        raw_fallback = (
            fallback_provider
            if fallback_provider is not None
            else os.getenv("LLM_FALLBACK_PROVIDER", "")
        )
        self.primary = normalize_provider(raw_primary) or "none"
        if self.primary not in SUPPORTED_LLM_PROVIDERS:
            log.warning("Unsupported LLM_PROVIDER=%r; defaulting to 'none'.", raw_primary)
            self.primary = "none"

        self.fallback = normalize_provider(raw_fallback)
        if self.fallback and (self.fallback not in {"openrouter", "gemini"} or self.fallback == self.primary):
            self.fallback = ""

        self.openrouter_api_key = (
            openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.openrouter_model = (
            openrouter_model or os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")
        ).strip()
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.gemini_model = (
            gemini_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        ).strip().removeprefix("models/")

        self.session = session or build_http_session(total_retries=1)
        self.max_retries = max(1, int(max_retries))

        raw_cooldown = (
            auth_cooldown_seconds
            if auth_cooldown_seconds is not None
            else float(os.getenv("LLM_AUTH_COOLDOWN_SECONDS", str(int(DEFAULT_AUTH_COOLDOWN_SECONDS))))
        )
        self.auth_cooldown_seconds = max(0.0, float(raw_cooldown))
        self._provider_disabled_until: dict[str, float] = {}
        self._provider_disabled_reason: dict[str, str] = {}
        self._warned_missing_key: set[str] = set()

    def provider_chain(self) -> list[str]:
        if self.primary == "none":
            return []
        chain = [self.primary]
        if self.fallback:
            chain.append(self.fallback)
        return chain

    def _has_api_key(self, provider: str) -> bool:
        if provider == "openrouter":
            return bool(self.openrouter_api_key)
        if provider == "gemini":
            return bool(self.gemini_api_key)
        return False

    def _trip_provider(self, provider: str, status_code: int, detail: str) -> None:
        cooldown = self.auth_cooldown_seconds
        self._provider_disabled_until[provider] = time.monotonic() + cooldown
        self._provider_disabled_reason[provider] = f"HTTP {status_code}"
        provider_title = "Gemini" if provider == "gemini" else "OpenRouter"
        log.error(
            "%s HTTP %s (non-retryable auth/billing failure): %s — disabling %s for %ds.",
            provider_title,
            status_code,
            detail,
            provider,
            int(cooldown),
        )

    def _is_provider_disabled(self, provider: str) -> bool:
        until = self._provider_disabled_until.get(provider)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._provider_disabled_until.pop(provider, None)
            self._provider_disabled_reason.pop(provider, None)
            log.info("Auth cooldown expired for %s; re-enabling provider.", provider)
            return False
        return True

    def available_providers(self) -> list[str]:
        """Return configured providers that have credentials and are not tripped by auth failures."""
        avail: list[str] = []
        for prov in self.provider_chain():
            if not self._has_api_key(prov):
                if prov not in self._warned_missing_key:
                    self._warned_missing_key.add(prov)
                    env_name = "GEMINI_API_KEY" if prov == "gemini" else "OPENROUTER_API_KEY"
                    log.warning("Missing %s; skipping %s calls.", env_name, prov)
                continue
            if self._is_provider_disabled(prov):
                continue
            avail.append(prov)
        return avail

    def has_available_provider(self) -> bool:
        return bool(self.available_providers())

    def active_label(self) -> str:
        chain = self.provider_chain()
        if not chain:
            return "none (deterministic)"
        labels = []
        for p in chain:
            base = f"Gemini ({self.gemini_model})" if p == "gemini" else f"OpenRouter ({self.openrouter_model})"
            if self._is_provider_disabled(p):
                reason = self._provider_disabled_reason.get(p, "auth error")
                base = f"{base} [disabled: {reason}]"
            labels.append(base)
        return " -> fallback ".join(labels)

    def _call_openrouter(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if not self.openrouter_api_key:
            if "openrouter" not in self._warned_missing_key:
                self._warned_missing_key.add("openrouter")
                log.warning("Missing OPENROUTER_API_KEY; skipping OpenRouter calls.")
            return None
        if self._is_provider_disabled("openrouter"):
            return None

        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }

        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=60)
                if resp.status_code == 200:
                    text = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                    return parse_llm_json(text, provider_name="OpenRouter")
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_provider("openrouter", resp.status_code, resp.text[:300])
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    wait_s = 2 ** (attempt + 1)
                    log.warning("OpenRouter HTTP %s; retrying in %ss.", resp.status_code, wait_s)
                    time.sleep(wait_s)
                    continue
                log.error("OpenRouter HTTP %s: %s", resp.status_code, resp.text[:300])
                return None
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.warning("OpenRouter exception: %s", exc)
                return None
        return None

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if not self.gemini_api_key:
            if "gemini" not in self._warned_missing_key:
                self._warned_missing_key.add("gemini")
                log.warning("Missing GEMINI_API_KEY; skipping Gemini calls.")
            return None
        if self._is_provider_disabled("gemini"):
            return None

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent"
        headers = {
            "x-goog-api-key": self.gemini_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt.strip()}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt.strip()}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                    non_thought = [
                        str(p.get("text") or "")
                        for p in parts
                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                    ]
                    text = "".join(non_thought) or "".join(
                        str(p.get("text") or "") for p in parts if isinstance(p, dict)
                    )
                    return parse_llm_json(text, provider_name="Gemini")
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_provider("gemini", resp.status_code, resp.text[:300])
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    wait_s = 2 ** (attempt + 1)
                    log.warning("Gemini HTTP %s; retrying in %ss.", resp.status_code, wait_s)
                    time.sleep(wait_s)
                    continue
                log.error("Gemini HTTP %s: %s", resp.status_code, resp.text[:300])
                return None
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.warning("Gemini exception: %s", exc)
                return None
        return None

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        chain = self.available_providers()
        for idx, prov in enumerate(chain):
            if idx > 0:
                log.warning("Primary LLM failed; failing over to %s.", prov)
            result = (
                self._call_gemini(system_prompt, user_prompt)
                if prov == "gemini"
                else self._call_openrouter(system_prompt, user_prompt)
            )
            if result is not None:
                return result
        return None

    def analyze_external_trend(self, cluster: ExternalTrendCluster) -> dict[str, Any]:
        """Synthesize why an external trend cluster is gaining traction right now."""
        if not self.provider_chain():
            return {
                "mode": "deterministic",
                "summary": (
                    f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s), "
                    f"peak rate {cluster.max_engagement_rate_per_hour:.1f}/hr)."
                ),
                "core_debate": "",
                "editorial_priority": "HIGH" if cluster.trend_score >= 65 else ("MEDIUM" if cluster.trend_score >= 40 else "LOW"),
            }

        if not self.has_available_provider():
            return {
                "mode": "fallback_deterministic",
                "summary": f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s)).",
                "core_debate": "",
                "editorial_priority": "MEDIUM",
            }

        items_text = "\n".join(
            f"- [{s.platform} | {s.engagement_rate_per_hour:.1f}/hr] {s.title} ({s.url})"
            for s in cluster.signals[:6]
        )
        system_prompt = (
            "You are a concise technical intelligence editor covering AI hardware, AI software stacks, "
            "and frontier deep-tech. Return strict JSON only."
        )
        user_prompt = (
            f"Analyze this live external trend cluster:\n"
            f"Lead Label: {cluster.label}\n"
            f"Platforms: {cluster.platforms}\n"
            f"Top Terms: {cluster.top_terms}\n"
            f"Signals:\n{items_text}\n\n"
            "Return JSON with exact keys:\n"
            '  "summary": "1-2 factual sentences explaining what is actually happening",\n'
            '  "core_debate": "1 sentence on the main engineering trade-off or controversy",\n'
            '  "editorial_priority": "HIGH" | "MEDIUM" | "LOW"'
        )
        parsed = self.generate_json(system_prompt, user_prompt)
        if not parsed:
            return {
                "mode": "fallback_deterministic",
                "summary": f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s)).",
                "core_debate": "",
                "editorial_priority": "MEDIUM",
            }
        parsed["mode"] = "llm"
        return parsed

    def verify_and_angle_db_match(
        self,
        cluster: ExternalTrendCluster,
        db_item: BotDBItem,
    ) -> dict[str, Any]:
        """Verify direct or adjacent causal link between a DB item and a live trend, and draft X angles."""
        if not self.provider_chain():
            return {
                "is_true_match": None,
                "match_type": "direct",
                "rationale": "",
                "x_hook": "",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }

        if not self.has_available_provider():
            return {
                "is_true_match": None,
                "match_type": "direct",
                "rationale": "LLM verification unavailable; kept based on similarity threshold.",
                "x_hook": "",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }

        system_prompt = (
            "You are a sharp technical strategist and X/Twitter content editor covering AI hardware, "
            "AI software stacks, and frontier deep-tech. Accept BOTH:\n"
            "1. 'direct' matches: same technology, paper, product, company, or engineering bottleneck.\n"
            "2. 'adjacent' matches: genuine second-order supply-chain link, competing bottleneck, or "
            "sharp counter-angle to the live debate (e.g., live debate on GPU power limits + DB item on "
            "two-phase liquid cooling or solid-state transformers).\n"
            "Reject ONLY superficial keyword coincidences with no real technical or market connection.\n"
            "For accepted matches, write high-signal X posts: lead with stakes/tension/concrete numbers "
            "(never dry 'New paper shows...' phrasing), put ZERO external URLs in the root post, and "
            "provide a concise sniper reply/quote-tweet angle to drop under larger active X threads. "
            "Return strict JSON only."
        )
        user_prompt = (
            "LIVE EXTERNAL TREND:\n"
            f"- Label: {cluster.label}\n"
            f"- Platforms: {cluster.platforms}\n"
            f"- Top Terms: {cluster.top_terms}\n"
            f"- Sample Titles: {[s.title for s in cluster.signals[:4]]}\n\n"
            "ARCHIVED BOT DATABASE ITEM:\n"
            f"- Bot Source DB: {db_item.bot_name}\n"
            f"- Title: {db_item.title}\n"
            f"- Domain/Layer: {db_item.domain}\n"
            f"- Bottleneck: {db_item.bottleneck_addressed}\n"
            f"- Specific Tech: {db_item.specific_tech}\n"
            f"- Why It Matters: {db_item.why_it_matters}\n"
            f"- Thesis: {db_item.thesis}\n\n"
            "Return JSON with exact keys:\n"
            '  "is_true_match": true or false,\n'
            '  "match_type": "direct" | "adjacent" | "none",\n'
            '  "rationale": "1 sentence explaining the exact direct or second-order technical link (or why false positive)",\n'
            '  "x_hook": "If true, a contrarian/stakes-first <=240 char root post with concrete numbers (NO URL, NO hype); empty string if false",\n'
            '  "sniper_reply_angle": "If true, a <=220 char data-backed reply/QT to post under a big X thread on this trend; empty string if false",\n'
            '  "reply_prompt": "If true, 1 sharp technical/market question that sparks replies; empty string if false",\n'
            '  "visual_idea": "If true, 1 concrete chart, die-shot, or 3-row spec table to attach natively; empty string if false"'
        )
        parsed = self.generate_json(system_prompt, user_prompt)
        if not parsed:
            return {
                "is_true_match": None,
                "match_type": "direct",
                "rationale": "LLM verification unavailable; kept based on similarity threshold.",
                "x_hook": "",
                "sniper_reply_angle": "",
                "reply_prompt": "",
                "visual_idea": "",
            }
        is_match = bool(parsed.get("is_true_match", False))
        raw_type = str(parsed.get("match_type") or "").strip().lower()
        match_type = raw_type if raw_type in {"direct", "adjacent"} else ("direct" if is_match else "none")
        return {
            "is_true_match": is_match,
            "match_type": match_type,
            "rationale": str(parsed.get("rationale") or "").strip(),
            "x_hook": str(parsed.get("x_hook") or "").strip(),
            "sniper_reply_angle": str(parsed.get("sniper_reply_angle") or "").strip(),
            "reply_prompt": str(parsed.get("reply_prompt") or "").strip(),
            "visual_idea": str(parsed.get("visual_idea") or "").strip(),
        }

    def score_previral_db_items(
        self,
        db_items: list[BotDBItem],
        max_picks: int = 3,
        candidate_context: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Score strictly fresh DB items for standalone X/Twitter pre-viral breakout potential.

        Calibrated to X's open-sourced 2026 Phoenix ranking code (`xai-org/x-algorithm`):
        - Reply & Quote-Tweet Polarity (0-30): models Phoenix reply (+5, +20 mutual) & quote (+5)
        - Copy-Link / DM Share Density (0-25): models Phoenix share_via_copy_link (+20) & share_via_dm (+5)
        - Out-of-Network X Liquidity Bridge (0-20): SimClusters / Phoenix retrieval on $NVDA/$TSM/flagship entities
        - Pre-Viral Timing & Info Asymmetry (0-15): primary research/supply-chain edge; hard-reject PR fluff
          that triggers `not_interested` (-53.07) / `mute` (-58.8)
        - Full-Read Dwell & Native Visual Potential (0-10): chart/table/die-shot; ZERO root URL
        """
        if not db_items or not self.has_available_provider() or max_picks <= 0:
            return []

        shortlist = db_items[:15]
        valid_ids = {item.composite_id for item in shortlist}
        ctx_map = candidate_context or {}

        lines: list[str] = []
        for it in shortlist:
            ctx = ctx_map.get(it.composite_id) or {}
            age_h = ctx.get("age_hours")
            age_str = f"{age_h:.1f}h" if isinstance(age_h, (int, float)) else "fresh"
            q_score = ctx.get("quant_previral_score")
            q_str = f"{q_score:.1f}" if isinstance(q_score, (int, float)) else "n/a"
            conv = int(ctx.get("convergence_count") or 1)
            nov = ctx.get("corpus_novelty_pct")
            nov_str = f"{nov}%" if isinstance(nov, (int, float)) else "n/a"
            tags = " ".join(ctx.get("target_cashtags") or []) or "-"
            adj = str(ctx.get("adjacent_external_trend") or "").strip()
            adj_line = f"\n  Adjacent Hot Debate: {adj}" if adj else ""
            lines.append(
                f"- ID: {it.composite_id} | DB: {it.bot_name} | Age: {age_str} | "
                f"Source: {it.source} ({it.source_type or 'rss'}) | Rel: {it.relevance_score:.1f} | "
                f"QuantX: {q_str} | Conv: {conv}x | Novelty: {nov_str} | Cashtags: {tags}\n"
                f"  Title: {it.title}\n"
                f"  Domain: {it.domain} | Tech: {it.specific_tech}\n"
                f"  Bottleneck: {it.bottleneck_addressed}\n"
                f"  Why: {it.why_it_matters[:260]}\n"
                f"  Thesis: {it.thesis[:180]}{adj_line}"
            )
        items_block = "\n".join(lines)

        system_prompt = (
            "You are a ruthless X/Twitter (FinTwit + AI/Semiconductor Engineering Twitter) growth "
            "strategist hunting PRE-VIRAL breakthroughs from private research databases BEFORE "
            "mainstream X accounts or Hacker News catch on.\n"
            "Score each candidate 0-100 using X's actual 2026 Phoenix ranking weights (`xai-org/x-algorithm`):\n"
            "1. Reply & Quote-Tweet Polarity (0-30): Will engineers/traders argue or quote-tweet it? "
            "(Phoenix weights replies +5, mutual-follow replies +20, quotes +5 vs like +0.708.)\n"
            "2. Copy-Link & DM Share Density (0-25): Hard numbers, yield/latency/cost deltas, "
            "or physical limits people copy-link (+20 weight) or DM (+5 weight) to colleagues.\n"
            "3. Out-of-Network X Liquidity Bridge (0-20): Connects a niche mechanism to high-liquidity "
            "X tickers/entities ($NVDA, $TSM, $ASML, $AMD, $AVGO, $MU, OpenAI, Anthropic, etc.).\n"
            "4. Pre-Viral Timing & Info Asymmetry (0-15): Primary research/supply-chain edge X hasn't "
            "digested yet. HARD REJECT corporate PR, partnerships, incremental patch notes, or stale consensus "
            "(anything that invites `not_interested` at -53.07 or `mute` at -58.8).\n"
            "5. Full-Read Dwell & Native Visual Potential (0-10): Pairs cleanly with one cropped chart, "
            "die-shot, or 3-row table so readers finish the post (Phoenix dwell + full-read retrieval).\n"
            "STRICT ANTI-SLOP RULES:\n"
            "- BANNED openers: 'Most people are watching...', 'Everyone is talking about...', "
            "'New paper shows...', 'In a groundbreaking...', 'Thread', hashtag/emoji spam.\n"
            "- Sound like a sharp semiconductor/AI systems insider dropping concrete stakes in <=240 chars.\n"
            "- ZERO external URLs in x_hook (put source link in reply #1).\n"
            "Return strict JSON only."
        )
        user_prompt = (
            f"Evaluate these {len(shortlist)} fresh (<72h) database items and pick up to {max_picks} "
            "true PRE-VIRAL X/Twitter bangers (score >= 62; return fewer if none deserve it):\n\n"
            f"{items_block}\n\n"
            "Return JSON with exact schema:\n"
            "{\n"
            '  "picks": [\n'
            "    {\n"
            '      "composite_id": "exact ID from above",\n'
            '      "x_virality_score": 86,\n'
            '      "x_archetype": "contrarian_bottleneck" | "benchmark_shock" | "supply_chain_alpha" | "architecture_breakdown" | "david_vs_goliath",\n'
            '      "target_cashtags": ["$TSM", "$NVDA"],\n'
            '      "recommended_format": "single_post_with_chart" | "3_post_mini_thread" | "quote_tweet_sniper",\n'
            '      "virality_drivers": ["specific driver 1", "specific driver 2", "specific driver 3"],\n'
            '      "x_hook": "Insider, concrete-numbers <=240 char root post (NO URL, NO cliché opener)",\n'
            '      "sniper_reply_angle": "<=220 char data-backed reply/QT to drop under a big active X thread",\n'
            '      "reply_prompt": "1 polarizing engineering/market question that forces replies",\n'
            '      "visual_idea": "1 specific native chart/table/die-shot crop to attach",\n'
            '      "first_30m_playbook": "1 concise action plan for X\'s 2-hour cold-start window (original post + native visual, link in reply #1, engage mutual replies)"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        parsed = self.generate_json(system_prompt, user_prompt)
        if not parsed or not isinstance(parsed.get("picks"), list):
            return []

        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in parsed["picks"]:
            if not isinstance(entry, dict):
                continue
            cid = str(entry.get("composite_id") or "").strip()
            if not cid or cid not in valid_ids or cid in seen:
                continue
            try:
                score = float(entry.get("x_virality_score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            score = max(0.0, min(100.0, score))
            if score < 55.0:
                continue
            seen.add(cid)
            drivers = [str(d).strip() for d in (entry.get("virality_drivers") or []) if str(d).strip()][:5]
            raw_arch = str(entry.get("x_archetype") or "").strip().lower()
            raw_fmt = str(entry.get("recommended_format") or "").strip().lower()
            raw_tags = [str(t).strip() for t in (entry.get("target_cashtags") or []) if str(t).strip()][:5]
            cleaned.append(
                {
                    "composite_id": cid,
                    "x_virality_score": round(score, 1),
                    "x_archetype": raw_arch if raw_arch in VALID_X_ARCHETYPES else "",
                    "target_cashtags": raw_tags,
                    "recommended_format": raw_fmt if raw_fmt in VALID_X_FORMATS else "",
                    "virality_drivers": drivers,
                    "x_hook": str(entry.get("x_hook") or "").strip(),
                    "sniper_reply_angle": str(entry.get("sniper_reply_angle") or "").strip(),
                    "reply_prompt": str(entry.get("reply_prompt") or "").strip(),
                    "visual_idea": str(entry.get("visual_idea") or "").strip(),
                    "first_30m_playbook": str(entry.get("first_30m_playbook") or "").strip(),
                }
            )

        cleaned.sort(key=lambda r: r["x_virality_score"], reverse=True)
        return cleaned[:max_picks]
