"""Dual-provider LLM client (OpenRouter + Official Gemini API with automatic failover).

Mirrors the exact `.env` contract and hardened calling semantics of:
- jijiji8888/ai-hardware-bot
- ajsfgu9/frontier-deeptech-bot
- ajsfgu9/ai-software-stack-quantum-bot

Security & reliability:
- Sends Gemini credentials via `x-goog-api-key` header (never `?key=` in URLs).
- Validates Gemini model identifiers strictly against `[A-Za-z0-9._-]+` before URL construction.
- Redacts credentials from all error logs and exception messages.
- Validates structured LLM outputs strictly (booleans, cashtags, single-line drivers).
- Filters Gemini `thought: true` parts before JSON parsing.
- Supports configurable `OPENROUTER_MODEL` and `GEMINI_MODEL` (default `gemini-3.5-flash-lite`).
- Retries transient 408/429/5xx and parse failures with exponential backoff and fails over to
  `LLM_FALLBACK_PROVIDER` if configured, tracking redacted failure reasons and attempt counts
  so callers can fail closed and report persistent failures directly via Telegram.
- Trips a per-provider circuit breaker on non-retryable auth/billing errors
  (HTTP 401/402/403) so an expired API key fails fast once instead of spamming
  dozens of doomed requests every pipeline cycle.
- Preserves full technical input context and combined technological-significance +
  X Phoenix qualification rubrics while keeping LLM output schemas lean (no tweet
  drafting inside this repo; downstream publishing consumes the qualified items).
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
from src.security_utils import (
    is_valid_cashtag,
    parse_optional_bool,
    redact_secrets,
    sanitize_single_line,
    strip_html,
    validate_gemini_model_id,
)

log = logging.getLogger(__name__)

SUPPORTED_LLM_PROVIDERS = {"openrouter", "gemini", "none"}
AUTH_FAILURE_STATUS_CODES = frozenset({401, 402, 403})
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_AUTH_COOLDOWN_SECONDS = 3600.0
# A provider that hangs costs up to a minute per attempt for every remaining check, so one 30-minute cycle
# could take hours. After this long without a single answer it is paused for the rest of the cycle.
OUTAGE_PATIENCE_SECONDS = 300.0
OUTAGE_COOLDOWN_SECONDS = 600.0
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def normalize_provider(name: str | None) -> str:
    val = (name or "").strip().lower()
    if val in {"google", "gemini-official", "google-gemini"}:
        return "gemini"
    return val


def _format_source_summary(raw_summary: str, max_len: int = 1400) -> str:
    """Return HTML-stripped single-line source summary up to `max_len`, preserving head + tail
    when longer so arXiv abstract results/conclusions at the end are never truncated away."""
    clean = sanitize_single_line(strip_html(raw_summary))
    if not clean:
        return "-"
    if len(clean) <= max_len:
        return clean
    head_len = max(200, int(max_len * 0.45))
    tail_len = max(200, max_len - head_len - 5)
    return f"{clean[:head_len].rstrip()} ... {clean[-tail_len:].lstrip()}"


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
        max_retries: int | None = None,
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
        self.gemini_model = validate_gemini_model_id(
            gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            default=DEFAULT_GEMINI_MODEL,
        )

        self.session = session or build_http_session(total_retries=1)
        if max_retries is None:
            try:
                resolved_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
            except ValueError:
                resolved_retries = 3
        else:
            resolved_retries = int(max_retries)
        self.max_retries = max(1, resolved_retries)

        raw_cooldown = (
            auth_cooldown_seconds
            if auth_cooldown_seconds is not None
            else float(os.getenv("LLM_AUTH_COOLDOWN_SECONDS", str(int(DEFAULT_AUTH_COOLDOWN_SECONDS))))
        )
        self.auth_cooldown_seconds = max(0.0, float(raw_cooldown))
        self._provider_disabled_until: dict[str, float] = {}
        self._provider_disabled_reason: dict[str, str] = {}
        self._seconds_without_answer: dict[str, float] = {}
        self._warned_missing_key: set[str] = set()
        self.last_error: str = ""
        self.last_attempts: int = 0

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
        safe_detail = redact_secrets(
            detail,
            extra_secrets=(self.openrouter_api_key, self.gemini_api_key),
        )
        log.error(
            "%s HTTP %s (non-retryable auth/billing failure): %s — disabling %s for %ds.",
            provider_title,
            status_code,
            safe_detail,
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
            log.info("Cooldown expired for %s; re-enabling provider.", provider)
            return False
        return True

    def _unavailable_reason(self) -> str:
        parts: list[str] = []
        for prov in self.provider_chain():
            label = "Gemini" if prov == "gemini" else "OpenRouter"
            if not self._has_api_key(prov):
                parts.append(f"{label} missing API key")
            elif self._is_provider_disabled(prov):
                reason = self._provider_disabled_reason.get(prov, "auth error")
                parts.append(f"{label} disabled ({reason})")
        return "; ".join(parts) or "No configured LLM provider available"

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

    def _call_openrouter(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.openrouter_api_key:
            if "openrouter" not in self._warned_missing_key:
                self._warned_missing_key.add("openrouter")
                log.warning("Missing OPENROUTER_API_KEY; skipping OpenRouter calls.")
            self.last_error = "OpenRouter missing API key"
            return None
        if self._is_provider_disabled("openrouter"):
            reason = self._provider_disabled_reason.get("openrouter", "auth error")
            self.last_error = f"OpenRouter disabled ({reason})"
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

        attempts_limit = max(1, int(max_retries)) if max_retries is not None else self.max_retries
        for attempt in range(attempts_limit):
            self.last_attempts += 1
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=60)
                if resp.status_code == 200:
                    text = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                    return parse_llm_json(text, provider_name="OpenRouter")
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_provider("openrouter", resp.status_code, resp.text[:300])
                    self.last_error = f"OpenRouter HTTP {resp.status_code} (auth/billing failure)"
                    return None
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < attempts_limit - 1:
                    wait_s = 2 ** (attempt + 1)
                    log.warning("OpenRouter HTTP %s; retrying in %ss.", resp.status_code, wait_s)
                    time.sleep(wait_s)
                    continue
                safe_body = redact_secrets(resp.text[:300], extra_secrets=(self.openrouter_api_key,))
                self.last_error = f"OpenRouter HTTP {resp.status_code}: {safe_body[:120]}"
                log.error("OpenRouter HTTP %s: %s", resp.status_code, safe_body)
                return None
            except Exception as exc:
                safe_exc = redact_secrets(exc, extra_secrets=(self.openrouter_api_key,))
                if attempt < attempts_limit - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                self.last_error = f"OpenRouter exception: {safe_exc}"
                log.warning("OpenRouter exception: %s", safe_exc)
                return None
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.gemini_api_key:
            if "gemini" not in self._warned_missing_key:
                self._warned_missing_key.add("gemini")
                log.warning("Missing GEMINI_API_KEY; skipping Gemini calls.")
            self.last_error = "Gemini missing API key"
            return None
        if self._is_provider_disabled("gemini"):
            reason = self._provider_disabled_reason.get("gemini", "auth error")
            self.last_error = f"Gemini disabled ({reason})"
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

        attempts_limit = max(1, int(max_retries)) if max_retries is not None else self.max_retries
        for attempt in range(attempts_limit):
            self.last_attempts += 1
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
                    self.last_error = f"Gemini HTTP {resp.status_code} (auth/billing failure)"
                    return None
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < attempts_limit - 1:
                    wait_s = 2 ** (attempt + 1)
                    log.warning("Gemini HTTP %s; retrying in %ss.", resp.status_code, wait_s)
                    time.sleep(wait_s)
                    continue
                safe_body = redact_secrets(resp.text[:300], extra_secrets=(self.gemini_api_key,))
                self.last_error = f"Gemini HTTP {resp.status_code}: {safe_body[:120]}"
                log.error("Gemini HTTP %s: %s", resp.status_code, safe_body)
                return None
            except Exception as exc:
                safe_exc = redact_secrets(exc, extra_secrets=(self.gemini_api_key,))
                if attempt < attempts_limit - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                self.last_error = f"Gemini exception: {safe_exc}"
                log.warning("Gemini exception: %s", safe_exc)
                return None
        return None

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int | None = None,
    ) -> dict[str, Any] | None:
        self.last_error = ""
        self.last_attempts = 0
        chain = self.available_providers()
        if not chain:
            self.last_error = self._unavailable_reason()
            return None
        errors: list[str] = []
        for idx, prov in enumerate(chain):
            if idx > 0:
                log.warning("Primary LLM failed; failing over to %s.", prov)
            started = time.monotonic()
            result = (
                self._call_gemini(system_prompt, user_prompt, max_retries=max_retries)
                if prov == "gemini"
                else self._call_openrouter(system_prompt, user_prompt, max_retries=max_retries)
            )
            if result is not None:
                self._seconds_without_answer[prov] = 0.0
                self.last_error = ""
                return result
            wasted = self._seconds_without_answer.get(prov, 0.0) + time.monotonic() - started
            self._seconds_without_answer[prov] = wasted
            if wasted >= OUTAGE_PATIENCE_SECONDS:
                log.error("%s gave no answer for %.0fs; pausing it for %ds.", prov, wasted, int(OUTAGE_COOLDOWN_SECONDS))
                self._seconds_without_answer[prov] = 0.0
                self._provider_disabled_until[prov] = time.monotonic() + OUTAGE_COOLDOWN_SECONDS
                self._provider_disabled_reason[prov] = f"no answer for {wasted / 60:.0f} min"
            if self.last_error:
                errors.append(self.last_error)
        if errors:
            self.last_error = " | ".join(errors)
        return None

    def analyze_external_trend(self, cluster: ExternalTrendCluster) -> dict[str, Any]:
        """Generate a concise 1-sentence factual overview of the technological development in a cluster."""
        if not self.provider_chain():
            return {
                "mode": "deterministic",
                "summary": (
                    f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s), "
                    f"peak rate {cluster.max_engagement_rate_per_hour:.1f}/hr)."
                ),
            }

        if not self.has_available_provider():
            return {
                "mode": "fallback_deterministic",
                "summary": f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s)).",
            }

        items_text = "\n".join(
            f"- [{s.platform} | {s.engagement_rate_per_hour:.1f}/hr] {s.title} ({s.url})"
            for s in cluster.signals[:6]
        )
        system_prompt = (
            "You are a concise technical research analyst covering AI hardware, AI software stacks, "
            "and frontier deep-tech. State the concrete technological development or engineering shift "
            "happening in this live cluster in one brief factual sentence. Return strict JSON only."
        )
        user_prompt = (
            f"Analyze this live external trend cluster:\n"
            f"Lead Label: {cluster.label}\n"
            f"Platforms: {cluster.platforms}\n"
            f"Top Terms: {cluster.top_terms}\n"
            f"Signals:\n{items_text}\n\n"
            'Return JSON with exact key:\n'
            '  "summary": "1 brief factual sentence (<=120 chars) naming the concrete technical development"'
        )
        parsed = self.generate_json(system_prompt, user_prompt)
        if not parsed:
            return {
                "mode": "fallback_deterministic",
                "summary": f"Active across {', '.join(cluster.platforms)} ({len(cluster.signals)} signal(s)).",
            }
        return {
            "mode": "llm",
            "summary": str(parsed.get("summary") or "").strip(),
        }

    def verify_and_angle_db_match(
        self,
        cluster: ExternalTrendCluster,
        db_item: BotDBItem,
        max_retries: int | None = None,
    ) -> dict[str, Any]:
        """Verify direct or adjacent technical causal link between a DB item and a live external trend.

        Distinguishes intentional deterministic mode (`verification_status='disabled'`) from
        retry-exhausted provider failures (`verification_status='failed'`) so callers fail closed
        and report failed verifications directly via Telegram instead of auto-publishing them.
        """
        if not self.provider_chain():
            return {
                "is_true_match": None,
                "match_type": "direct",
                "rationale": "",
                "verification_status": "disabled",
                "attempts": 0,
                "error": "",
            }

        if not self.has_available_provider():
            reason = self._unavailable_reason()
            return {
                "is_true_match": None,
                "match_type": "none",
                "rationale": reason,
                "verification_status": "failed",
                "attempts": 0,
                "error": reason,
            }

        system_prompt = (
            "You are a rigorous technical research analyst covering AI hardware, AI software stacks, "
            "and frontier deep-tech. Decide whether an archived bot database item genuinely connects "
            "to an important technological development in a live external trend. Accept BOTH:\n"
            "1. 'direct' matches: same technology, paper, architecture, product, or engineering bottleneck.\n"
            "2. 'adjacent' matches: genuine second-order supply-chain dependency, physical bottleneck, "
            "or competing technical approach to the live development (e.g., live debate on GPU power "
            "limits + DB item on two-phase liquid cooling or solid-state transformers).\n"
            "Reject superficial keyword coincidences, unrelated scientific fields, and non-technical "
            "career/hiring/politics chatter with no concrete technical link.\n"
            "Return strict JSON only. Do NOT generate tweets, hooks, replies, or visual specs."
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
            '  "rationale": "1 concise sentence explaining the exact direct or second-order technical link (or why false positive)"'
        )
        parsed = self.generate_json(system_prompt, user_prompt, max_retries=max_retries)
        # An answer without a clear true/false (missing key, null, "unsure") is a failed check, not a
        # rejection: callers hold the pair and ask again, instead of caching a "no" nobody gave.
        is_match = parse_optional_bool(parsed.get("is_true_match")) if parsed else None
        if is_match is None:
            err = (
                "LLM answer had no clear true/false verdict"
                if parsed
                else self.last_error or "LLM verification failed after retries"
            )
            return {
                "is_true_match": None,
                "match_type": "none",
                "rationale": err,
                "verification_status": "failed",
                "attempts": self.last_attempts,
                "error": err,
            }
        raw_type = str(parsed.get("match_type") or "").strip().lower()
        match_type = raw_type if raw_type in {"direct", "adjacent"} else ("direct" if is_match else "none")
        return {
            "is_true_match": is_match,
            "match_type": match_type,
            "rationale": str(parsed.get("rationale") or "").strip(),
            "verification_status": "verified",
            "attempts": self.last_attempts,
            "error": "",
        }

    def score_previral_db_items_with_status(
        self,
        db_items: list[BotDBItem],
        max_picks: int = 3,
        candidate_context: dict[str, dict[str, Any]] | None = None,
        min_llm_score: float = 72.0,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Score strictly fresh DB items for breakthrough importance AND X Phoenix virality (0-100).

        Returns `(cleaned_picks, succeeded)` so callers can cleanly distinguish an intentional
        editorial rejection (`([], True)`) from an LLM/network/parse outage (`([], False)`).

        Combines technical merit with Dec 2026 X Phoenix (`xai-org/x-algorithm` `param.rs`) distribution:
        - Technological Breakthrough & Physical Impact (0-30): real compute/silicon/algorithmic/deep-tech step-change.
        - Copy-Link & DM-Share Proof Density (0-25): hard metrics, benchmarks, or visualizable data driving
          Phoenix `share_via_copy_link` (+20), `share_via_dm` (+5), and read-through dwell (+0.385 / +0.05).
        - Substantive Reply & Quote-Tweet Polarity (0-20): engineering trade-offs and stakes driving
          Phoenix replies (+5 / +20 mutual) and quote-tweets (+7).
        - Out-of-Network X Ecosystem Reach (0-15): bridges real technical mechanisms to major ecosystems/tickers
          without rewarding empty ticker name-dropping over foundational breakthroughs.
        - Pre-Viral Timing & Anti-PR Rigor (0-10): primary research/specialist edge ahead of saturation;
          hard-rejects corporate PR fluff that triggers `not_interested` (-61.8) or `mute` (-58.8).
        Returns lean scores, cashtags, and concise drivers only (no tweet drafting).
        """
        if not db_items or max_picks <= 0:
            return [], True
        if not self.has_available_provider():
            return [], False

        shortlist = db_items[:12]
        valid_ids = {item.composite_id for item in shortlist}
        ctx_map = candidate_context or {}
        score_bar = max(55.0, min(95.0, float(min_llm_score)))

        lines: list[str] = []
        for it in shortlist:
            ctx = ctx_map.get(it.composite_id) or {}
            age_h = ctx.get("age_hours")
            age_str = f"{age_h:.1f}h" if isinstance(age_h, (int, float)) else "fresh"
            q_score = ctx.get("quant_previral_score")
            q_str = f"{q_score:.1f}" if isinstance(q_score, (int, float)) else "n/a"
            z_val = ctx.get("cohort_z_score")
            z_str = f"{z_val:+.2f}σ" if isinstance(z_val, (int, float)) else "n/a"
            conv = int(ctx.get("convergence_count") or 1)
            nov = ctx.get("corpus_novelty_pct")
            nov_str = f"{nov}%" if isinstance(nov, (int, float)) else "n/a"
            tags = " ".join(ctx.get("target_cashtags") or []) or "-"
            adj = str(ctx.get("adjacent_external_trend") or "").strip()
            adj_line = f"\n  Adjacent Active Wave: {adj}" if adj else ""
            twins = ", ".join(ctx.get("possible_same_story") or [])
            twin_line = f"\n  Possibly the same story as: {twins}" if twins else ""
            sent = sanitize_single_line(ctx.get("similar_alert_sent"), max_len=160)
            sent_line = f"\n  Similar alert already sent: {sent}" if sent else ""
            src_summary = _format_source_summary(it.raw_summary, max_len=1400)
            lines.append(
                f"- ID: {it.composite_id} | DB: {it.bot_name} | Age: {age_str} | "
                f"Source: {it.source} ({it.source_type or 'rss'}) | Rel: {it.relevance_score:.1f} | "
                f"QuantX: {q_str} | CohortZ: {z_str} | Conv: {conv}x | Novelty: {nov_str} | Cashtags: {tags}\n"
                f"  Title: {it.title}\n"
                f"  Domain: {it.domain} | Tech: {it.specific_tech}\n"
                f"  Bottleneck: {it.bottleneck_addressed}\n"
                f"  Source summary: {src_summary}\n"
                f"  Bot note (context): {sanitize_single_line(it.why_it_matters, max_len=320) or '-'}\n"
                f"  Thesis: {sanitize_single_line(it.thesis, max_len=200) or '-'}{adj_line}{twin_line}{sent_line}"
            )
        items_block = "\n".join(lines)

        system_prompt = (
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
            "4. Out-of-Network X Ecosystem Reach (0-15): Connects a real technical mechanism to major "
            "ecosystems/tickers ($NVDA, $TSM, $ASML, $AMD, $AVGO, $MU, OpenAI, Anthropic, etc.) — do NOT "
            "reward empty ticker name-dropping over substantive foundational breakthroughs.\n"
            "5. Pre-Viral Timing & Anti-PR Rigor (0-10): Primary research/specialist edge ahead of mainstream "
            "X saturation. HARD REJECT corporate PR, partnerships, awards, webinars, literature surveys, "
            "minor incremental tweaks, or patch notes that trigger X's `not_interested` (-61.8) / `mute` (-58.8).\n"
            "DEDUP RULE: Never select two candidates covering the exact same underlying story or release; "
            "pick the single strongest primary source. Skip a candidate that adds nothing to its `Similar alert "
            "already sent`; new facts or a first independent confirmation do add something.\n"
            "ABSOLUTE SCORE CALIBRATION (DO NOT GRADE ON A CURVE):\n"
            "- 90-100: World-media shockwave or paradigm-shifting breakthrough engineers will quote all week.\n"
            "- 75-89: High-conviction technical breakthrough with hard empirical proof primed to travel on X.\n"
            "- 55-74: Solid routine research, survey, or incremental improvement — DO NOT SELECT.\n"
            "- <55: Routine news, PR fluff, or commentary — REJECT.\n"
            'SILENCE-BY-DEFAULT EDITORIAL RULE: Returning {"picks": []} is the expected, preferred '
            "outcome on quiet cycles. NEVER pad up to max_picks with mediocre items.\n"
            "Return strict JSON only. Do NOT write tweets or drafts."
        )
        user_prompt = (
            f"Evaluate these {len(shortlist)} fresh (<72h) database items and select ONLY true outlier "
            f"breakthroughs (0 to {max_picks} items; strictly require score >= {int(round(score_bar))}; "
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

        parsed = self.generate_json(system_prompt, user_prompt)
        if not parsed or not isinstance(parsed.get("picks"), list):
            return [], False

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
            if score < score_bar:
                continue
            seen.add(cid)
            drivers = [
                sanitize_single_line(d)
                for d in (entry.get("virality_drivers") or [])
                if sanitize_single_line(d)
            ][:3]
            raw_tags = [
                str(t).strip().upper()
                for t in (entry.get("target_cashtags") or [])
                if is_valid_cashtag(str(t))
            ][:5]
            cleaned.append(
                {
                    "composite_id": cid,
                    "x_virality_score": round(score, 1),
                    "target_cashtags": raw_tags,
                    "virality_drivers": drivers,
                }
            )

        cleaned.sort(key=lambda r: r["x_virality_score"], reverse=True)
        return cleaned[:max_picks], True

    def score_previral_db_items(
        self,
        db_items: list[BotDBItem],
        max_picks: int = 3,
        candidate_context: dict[str, dict[str, Any]] | None = None,
        min_llm_score: float = 72.0,
    ) -> list[dict[str, Any]]:
        """Backwards-compatible wrapper returning only the selected Track 2B picks."""
        picks, _ = self.score_previral_db_items_with_status(
            db_items=db_items,
            max_picks=max_picks,
            candidate_context=candidate_context,
            min_llm_score=min_llm_score,
        )
        return picks
