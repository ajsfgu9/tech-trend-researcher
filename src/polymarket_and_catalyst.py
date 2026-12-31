"""Polymarket Tech/AI Odds-Shock Detector and Entity-Catalyst Reverse Retrieval."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
import requests

from src.db_bridge import DB_FUTURE_TIMESTAMP_SKEW_HOURS
from src.external_collectors import _AUTO_RELEASE_TAG_RE, canonicalize_url
from src.market_taxonomy import (
    TICKER_ENTITY_PROFILES,
    _AMBIGUOUS_SINGLE_WORD_ALIASES,
    _ARM_SILICON_CTX_RE,
    _META_COMPANY_CTX_RE,
    _POLY_STOPWORDS,
    _SAFE_SHORT_TECH_ALIASES,
    _is_amd_company_mention,
    _is_nvidia_rubin_mention,
    _mentions_name,
    _make_catalyst_id,
)
from src.models import (
    BotDBItem,
    CatalystContextMatch,
    CollectorStatus,
    ExternalSignal,
    ExternalTrendCluster,
    MarketCatalyst,
)
from src.security_utils import is_safe_http_url, redact_secrets
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import _artifact_key

log = logging.getLogger(__name__)

DEFAULT_POLYMARKET_TAG_SLUGS: tuple[str, ...] = ("tech", "ai", "science")
_POLYMARKET_TAG_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,48}$")
_POLYMARKET_SPORTS_TAG_SLUGS = frozenset(
    {
        "sports", "nba", "nfl", "mlb", "nhl", "ufc", "mma", "soccer", "football",
        "tennis", "golf", "cricket", "boxing", "esports", "ncaa", "college-basketball",
        "college-football", "premier-league", "champions-league", "la-liga", "serie-a",
        "bundesliga", "f1", "formula-1", "nascar", "olympics", "baseball", "basketball",
        "hockey", "crypto-prices",
    }
)

_POLYMARKET_TECH_RE = re.compile(
    r"\b(?:"
    r"openai|anthropic|claude|gpt-?\d|gemini|deepseek|xai|grok|llama|mistral|qwen|agi|superintelligence"
    r"|ai\s+(?:model|lab|chip|chips|agent|safety|regulation|benchmark|frontier|datacenter)"
    r"|nvidia|tsmc|asml|semiconductor|chip\s+(?:ban|tariff|export)|hbm4|blackwell|rubin|foundry|lithography"
    r"|spacex|starship|blue\s+origin|rocket\s+lab|humanoid|robotics?|optimus|waymo|robotaxi"
    r"|quantum\s+(?:computer|computing|supremacy|qubit)|fusion\s+(?:energy|reactor|ignition)|smr|nuclear\s+reactor"
    r"|fda\s+approv|crispr|gene\s+therapy|clinical\s+trial|biotech|neuralink|brain-computer"
    r"|apple\s+(?:ai|intelligence|vision|chip)|tesla\s+(?:fsd|optimus|robotaxi)|tiktok\s+ban|antitrust.*(?:google|nvidia|apple|meta)"
    r")\b",
    re.IGNORECASE,
)

_POLYMARKET_EXCLUDE_RE = re.compile(
    r"\b(?:"
    r"bitcoin|btc|ethereum|eth|solana|sol|dogecoin|xrp|memecoin|airdrop|fdv|market\s+cap\s+of\s+.*coin"
    r"|nba|nfl|mlb|nhl|ufc|premier\s+league|champions\s+league|world\s+cup|super\s+bowl|oscar|grammy|box\s+office"
    r")\b",
    re.IGNORECASE,
)

_EXCESS_METRIC_RE = re.compile(r"\(([+-]?\d+(?:\.\d+)?%\s+vs\s+[A-Z0-9.-]+(?:\s+β=\d+\.\d+)?)")
_POLY_OUTCOME_PREFIX_RE = re.compile(r"^Polymarket\s*\(([^,()%]+?)\s+(?:\d+%|n/a),")
_POLY_QUESTION_AFTER_PREFIX_RE = re.compile(r"^Polymarket\s*\([^)]*\)\s*:\s*(.+)$")
_VOLATILE_LABEL_PREFIX_RE = re.compile(
    r"^(?:Polymarket\s*\([^)]*\)\s*:\s*|\$[A-Z0-9.-]+\s*\([^)]*\)\s*(?:surges|drops)\s+[^:]*)",
    re.IGNORECASE,
)
_POLYMARKET_EVENT_PATH_RE = re.compile(r"^/event/([^/?#]+)", re.IGNORECASE)
# The date part ending an event slug. `...-released-by` and `...-released-onptptpt-20261201` ask the same question.
_EVENT_DATE_TAIL_RE = re.compile(
    r"(?:-(?:by|on|in|before|until|end|of)(?:pt)*|-q[1-4]|-20\d\d(?:\d{4})?"
    r"|-(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:-\d{1,2})?)+$"
)


def _catalyst_event_key(catalyst: MarketCatalyst) -> str:
    """Group sibling sub-markets of one Polymarket event, and events that differ only in their date, under
    a shared key so the same DB article cannot re-alert on consecutive cycles for the same question."""
    if catalyst.catalyst_type == "polymarket_shock" and catalyst.url:
        parsed = urlsplit(catalyst.url.strip())
        host = parsed.netloc.lower().removeprefix("www.")
        if host == "polymarket.com":
            m = _POLYMARKET_EVENT_PATH_RE.match(parsed.path or "")
            if m:
                ev_slug = m.group(1).strip().strip("/").lower()
                if ev_slug:
                    return f"polymarket_event:{_EVENT_DATE_TAIL_RE.sub('', ev_slug) or ev_slug}"
    return catalyst.catalyst_id


def _is_automated_ci_release_url(url: str) -> bool:
    """Return True for automated GitHub CI/nightly/rolling build tags (e.g. llama.cpp `b13663`)."""
    parsed = urlsplit((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        return False
    m = re.search(r"/releases/tag/(.+)$", unquote(parsed.path or ""), re.IGNORECASE)
    if not m:
        return False
    return bool(_AUTO_RELEASE_TAG_RE.search(m.group(1).strip("/")))


def _extract_polymarket_entities(question: str) -> tuple[list[str], list[str]]:
    """Extract matched tech entities and high-signal keywords from a Polymarket question."""
    low = (question or "").lower()
    entities: list[str] = []
    seen_ent: set[str] = set()

    for _sym, (company, aliases, _kw) in TICKER_ENTITY_PROFILES.items():
        matched = False
        for alias in aliases:
            if alias == "meta":
                ok = bool(_META_COMPANY_CTX_RE.search(low))
            elif alias == "arm":
                ok = bool(_ARM_SILICON_CTX_RE.search(low))
            elif alias == "amd":
                ok = _is_amd_company_mention(low)
            elif alias == "rubin":
                ok = _is_nvidia_rubin_mention(low)
            else:
                ok = _mentions_name(alias, low)
            if ok:
                if alias not in seen_ent:
                    seen_ent.add(alias)
                    entities.append(alias)
                matched = True
        if matched and company.lower() not in seen_ent:
            seen_ent.add(company.lower())
            entities.append(company.lower())

    for priv in (
        "openai", "anthropic", "claude", "deepseek", "xai", "grok", "spacex", "starship",
        "gpt-5", "gpt-6", "gemini", "qwen", "llama", "mistral", "waymo", "neuralink",
        "crispr", "fusion", "quantum", "humanoid", "robotics",
    ):
        if re.search(rf"(?<![a-z0-9-]){re.escape(priv)}(?![a-z0-9-])", low) and priv not in seen_ent:
            seen_ent.add(priv)
            entities.append(priv)

    raw_words = re.findall(r"[a-z0-9][a-z0-9.-]{2,}", low)
    keywords = [
        w.strip(".-")
        for w in raw_words
        if len(w.strip(".-")) >= 3 and w.strip(".-") not in _POLY_STOPWORDS and not w.isdigit()
    ]
    keywords = list(dict.fromkeys(keywords))[:10]
    return entities[:8], keywords


def _parse_yes_probability(raw_prices: Any) -> float | None:
    """Safely parse Polymarket's `outcomePrices` (JSON-encoded string or list) into primary outcome probability [0, 1]."""
    prices = raw_prices
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except json.JSONDecodeError:
            return None
    if not isinstance(prices, list) or not prices:
        return None
    try:
        val = float(prices[0])
    except (TypeError, ValueError):
        return None
    if 0.0 <= val <= 1.0:
        return val
    return None


def _parse_primary_outcome_label(raw_outcomes: Any) -> str:
    """Return `outcomes[0]` label when non-binary (e.g. `'OpenAI'` on `['OpenAI', 'Google']`), else `''`."""
    outcomes = raw_outcomes
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except json.JSONDecodeError:
            return ""
    if not isinstance(outcomes, list) or not outcomes:
        return ""
    first = " ".join(str(outcomes[0] or "").split()).strip()
    if not first or first.lower() == "yes":
        return ""
    return first[:28]


def _is_near_settled_theta_decay(prob_now: float | None, prob_delta: float) -> bool:
    """Detect routine deadline-expiry theta decay (`0.10 -> 0.001`) or resolution convergence (`0.91 -> 0.999`)."""
    if prob_now is None:
        return False
    if abs(prob_delta) >= 0.35:
        return False
    return prob_now <= 0.02 or prob_now >= 0.98


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes"}


def _is_excluded_polymarket_event_tags(event: dict[str, Any]) -> bool:
    """Return True when a Gamma `/events` record carries unmistakable sports or crypto-price tags."""
    tags = event.get("tags")
    if not isinstance(tags, list):
        return False
    for t in tags:
        if isinstance(t, dict):
            slug = str(t.get("slug") or t.get("label") or "").strip().lower()
        elif isinstance(t, str):
            slug = t.strip().lower()
        else:
            continue
        if slug in _POLYMARKET_SPORTS_TAG_SLUGS:
            return True
    return False


def _unpack_gamma_event_markets(
    payload_items: list[dict[str, Any]],
    seen_event_ids: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Unpack Gamma `/events` payloads (nested `markets[]`) or flat market dicts cleanly."""
    unpacked: list[dict[str, Any]] = []
    events_seen = 0
    for obj in payload_items:
        if not isinstance(obj, dict):
            continue
        nested = obj.get("markets")
        if isinstance(nested, list):
            ev_id = str(obj.get("id") or obj.get("slug") or "").strip()
            if ev_id and ev_id in seen_event_ids:
                continue
            if ev_id:
                seen_event_ids.add(ev_id)
            events_seen += 1
            if _is_excluded_polymarket_event_tags(obj):
                continue
            ev_slug = str(obj.get("slug") or "").strip().strip("/")
            ev_title = str(obj.get("title") or "").strip()
            ev_desc = str(obj.get("description") or "").strip()
            for mkt in nested:
                if not isinstance(mkt, dict):
                    continue
                if _is_truthy_flag(mkt.get("closed")) or _is_truthy_flag(mkt.get("archived")):
                    continue
                if "active" in mkt and mkt["active"] is not None and not _is_truthy_flag(mkt["active"]):
                    continue
                row = dict(mkt)
                if ev_slug and not row.get("events"):
                    row["events"] = [{"slug": ev_slug}]
                if ev_title and not row.get("_event_title"):
                    row["_event_title"] = ev_title
                if ev_desc and not str(row.get("description") or "").strip():
                    row["description"] = ev_desc
                unpacked.append(row)
        else:
            if _is_truthy_flag(obj.get("closed")) or _is_truthy_flag(obj.get("archived")):
                continue
            if "active" in obj and obj["active"] is not None and not _is_truthy_flag(obj["active"]):
                continue
            unpacked.append(obj)
    return unpacked, events_seen


def collect_polymarket_shocks(
    session: requests.Session,
    min_prob_shift: float = 0.08,
    min_volume_24h: float = 15000.0,
    max_items: int = 12,
    max_pages: int = 3,
    tag_slugs: list[str] | tuple[str, ...] | None = None,
    include_global_events: bool = True,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect real-money 24h odds repricing shocks on AI/tech/semiconductor/deep-tech Polymarket contracts (Layer L3)."""
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    if tag_slugs is None:
        raw_tags = os.getenv("POLYMARKET_TAG_SLUGS")
        if raw_tags is not None:
            resolved_tags = [
                t.strip().lower()
                for t in raw_tags.split(",")
                if t.strip() and _POLYMARKET_TAG_SLUG_RE.fullmatch(t.strip().lower())
            ]
        else:
            resolved_tags = list(DEFAULT_POLYMARKET_TAG_SLUGS)
    else:
        resolved_tags = [
            str(t).strip().lower()
            for t in tag_slugs
            if str(t).strip() and _POLYMARKET_TAG_SLUG_RE.fullmatch(str(t).strip().lower())
        ]
    resolved_tags = list(dict.fromkeys(resolved_tags))

    query_lanes: list[tuple[str | None, int]] = [
        (tslug, min(2, max(1, int(max_pages)))) for tslug in resolved_tags
    ]
    if include_global_events or not query_lanes:
        query_lanes.append((None, max(1, int(max_pages))))

    markets: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    events_scanned = 0
    successful_requests = 0
    errors: list[str] = []
    page_size = 50

    for tslug, lane_pages in query_lanes:
        for page_idx in range(lane_pages):
            params: dict[str, Any] = {
                "active": "true",
                "closed": "false",
                "archived": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": page_size,
                "offset": page_idx * page_size,
            }
            if tslug is not None:
                params["tag_slug"] = tslug
            try:
                resp = session.get(
                    "https://gamma-api.polymarket.com/events",
                    params=params,
                    timeout=15,
                )
                if resp.status_code != 200:
                    msg = redact_secrets(f"{tslug or 'global'} HTTP {resp.status_code}: {resp.text[:120]}")
                    log.warning("Polymarket /events query failed (%s page %d): %s", tslug or "global", page_idx, msg)
                    errors.append(msg)
                    break

                successful_requests += 1
                payload = resp.json()
                page_items = [m for m in payload if isinstance(m, dict)] if isinstance(payload, list) else []
                unpacked, ev_cnt = _unpack_gamma_event_markets(page_items, seen_event_ids)
                markets.extend(unpacked)
                events_scanned += ev_cnt

                if len(page_items) < page_size:
                    break
                raw_last_vol = page_items[-1].get("volume24hr")
                if raw_last_vol is None:
                    raw_last_vol = page_items[-1].get("volume24hrClob")
                if raw_last_vol is not None:
                    try:
                        if float(raw_last_vol) < float(min_volume_24h):
                            break
                    except (TypeError, ValueError):
                        pass
            except Exception as exc:
                safe_exc = redact_secrets(repr(exc))
                log.warning("Polymarket /events exception (%s): %s", tslug or "global", safe_exc)
                errors.append(safe_exc)
                break

    if successful_requests == 0 and errors:
        return [], [], CollectorStatus("polymarket", True, "error", 0, "; ".join(errors[:2]))

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    seen_market_keys: set[str] = set()

    for mkt in markets:
        question = str(mkt.get("question") or "").strip()
        if not question:
            continue

        desc = " ".join(str(mkt.get("description") or "").split()).strip()
        ev_title = str(mkt.get("_event_title") or "").strip()
        outcome_label = _parse_primary_outcome_label(mkt.get("outcomes"))
        check_text = f"{question} {outcome_label} {ev_title} {desc[:240]}"
        if _POLYMARKET_EXCLUDE_RE.search(check_text):
            continue
        if not _POLYMARKET_TECH_RE.search(check_text):
            continue

        try:
            vol_24h = float(mkt.get("volume24hr") or mkt.get("volume24hrClob") or 0.0)
        except (TypeError, ValueError):
            vol_24h = 0.0
        if vol_24h < float(min_volume_24h):
            continue

        raw_delta = mkt.get("oneDayPriceChange")
        try:
            prob_delta = float(raw_delta) if raw_delta is not None else 0.0
        except (TypeError, ValueError):
            prob_delta = 0.0
        if abs(prob_delta) < float(min_prob_shift):
            continue

        prob_now = _parse_yes_probability(mkt.get("outcomePrices"))
        if _is_near_settled_theta_decay(prob_now, prob_delta):
            continue

        slug = str(mkt.get("slug") or "").strip().strip("/")
        mkt_id = str(mkt.get("id") or "").strip()
        events = mkt.get("events") if isinstance(mkt.get("events"), list) else []
        event_slug = (
            str(events[0].get("slug") or "").strip().strip("/")
            if events and isinstance(events[0], dict)
            else ""
        )
        market_key = slug or mkt_id or event_slug
        if not market_key or market_key in seen_market_keys:
            continue

        if event_slug and slug and event_slug != slug:
            raw_url = f"https://polymarket.com/event/{event_slug}?market={slug}"
        else:
            raw_url = f"https://polymarket.com/event/{event_slug or slug or mkt_id}"
        url = canonicalize_url(raw_url)
        if not url or not is_safe_http_url(url):
            continue
        seen_market_keys.add(market_key)

        delta_pp = prob_delta * 100.0
        sign = "+" if delta_pp > 0 else ""
        pct_str = f"{prob_now * 100.0:.0f}%" if prob_now is not None else "n/a"
        prob_str = f"{outcome_label} {pct_str}" if outcome_label else pct_str
        vol_k = vol_24h / 1000.0
        entities, keywords = _extract_polymarket_entities(f"{question} {outcome_label}")

        strength = round(
            min(
                100.0,
                25.0
                + min(45.0, abs(delta_pp) * 2.0)
                + min(30.0, math.log1p(vol_24h / 1000.0) * 6.0),
            ),
            1,
        )

        label = f"Polymarket ({prob_str}, {sign}{delta_pp:.0f}pp/24h, ${vol_k:.0f}k vol): {question}"[:200]
        if desc:
            summary = (
                f"{desc[:300]} — Polymarket ({prob_str}, {sign}{delta_pp:.1f}pp/24h, "
                f"${vol_24h:,.0f} vol): {question}"
            )
        else:
            summary = f"{question} — Polymarket ({prob_str}, {sign}{delta_pp:.1f}pp/24h, ${vol_24h:,.0f} vol)"

        eng_score = round(abs(delta_pp) * 4.0 + math.log1p(vol_24h / 1000.0) * 12.0, 2)
        cat_id = _make_catalyst_id("polymarket", market_key)

        catalysts.append(
            MarketCatalyst(
                catalyst_id=cat_id,
                catalyst_type="polymarket_shock",
                platform="polymarket",
                label=label,
                url=url,
                observed_at_utc=now_iso,
                entity_aliases=entities,
                domain_keywords=keywords,
                prob_now=round(prob_now, 4) if prob_now is not None else None,
                prob_delta_24h=round(prob_delta, 4),
                volume_24h_usd=round(vol_24h, 2),
                catalyst_strength=strength,
                summary=summary[:1000],
            )
        )
        signals.append(
            ExternalSignal(
                signal_id=cat_id,
                platform="polymarket",
                source_name="Polymarket",
                url=url,
                title=label[:220],
                summary=summary[:1000],
                published_at_utc=now_iso,
                fetched_at_utc=now_iso,
                score=eng_score,
                comments=0.0,
                shares=round(math.log1p(vol_24h / 1000.0) * 10.0, 2),
                tags=list(dict.fromkeys(["polymarket"] + entities[:4] + keywords[:3]))[:8],
                age_hours=24.0,
            )
        )

    paired = sorted(
        zip(catalysts, signals),
        key=lambda pair: pair[0].catalyst_strength,
        reverse=True,
    )[:max_items]
    catalysts = [p[0] for p in paired]
    signals = [p[1] for p in paired]
    detail = f"events={events_scanned}, shocks={len(catalysts)}"
    return signals, catalysts, CollectorStatus("polymarket", True, "ok", len(signals), detail)


def _match_catalyst_entities_in_item(
    catalyst: MarketCatalyst,
    item: BotDBItem,
) -> tuple[list[str], bool]:
    """Return `(matched_aliases, primary_hit)` using strict context-aware boundary matching."""
    primary_low = f"{item.title} {item.specific_tech}".lower()
    full_low = f"{item.title} {item.specific_tech} {item.bottleneck_addressed} {item.why_it_matters}".lower()

    matched: list[str] = []
    primary_hit = False
    seen: set[str] = set()

    if catalyst.ticker:
        cashtag = f"${catalyst.ticker.lower()}"
        if re.search(rf"(?<![a-z0-9]){re.escape(cashtag)}(?![a-z0-9])", full_low):
            seen.add(cashtag)
            matched.append(f"${catalyst.ticker}")
            if re.search(rf"(?<![a-z0-9]){re.escape(cashtag)}(?![a-z0-9])", primary_low):
                primary_hit = True

    for alias in catalyst.entity_aliases:
        a = (alias or "").strip().lower()
        if not a or a in seen:
            continue
        if a == "meta":
            ok_full = bool(_META_COMPANY_CTX_RE.search(full_low))
            ok_prim = bool(_META_COMPANY_CTX_RE.search(primary_low))
        elif a == "arm":
            ok_full = bool(_ARM_SILICON_CTX_RE.search(full_low))
            ok_prim = bool(_ARM_SILICON_CTX_RE.search(primary_low))
        elif a == "amd":
            ok_full = _is_amd_company_mention(full_low)
            ok_prim = _is_amd_company_mention(primary_low)
        elif a == "rubin":
            ok_full = _is_nvidia_rubin_mention(full_low)
            ok_prim = _is_nvidia_rubin_mention(primary_low)
        else:
            if len(a.split()) == 1 and (
                (len(a) < 4 and a not in _SAFE_SHORT_TECH_ALIASES)
                or a in _AMBIGUOUS_SINGLE_WORD_ALIASES
            ):
                continue
            ok_full = _mentions_name(a, full_low)
            ok_prim = _mentions_name(a, primary_low)
        if ok_full:
            seen.add(a)
            matched.append(alias)
            if ok_prim:
                primary_hit = True

    if catalyst.ticker == "ARM" and "arm" not in seen:
        if _ARM_SILICON_CTX_RE.search(full_low):
            seen.add("arm")
            matched.append("arm (silicon)")
            if _ARM_SILICON_CTX_RE.search(primary_low):
                primary_hit = True

    return matched, primary_hit


def _format_catalyst_metric(catalyst: MarketCatalyst, include_question: bool = False) -> str:
    if catalyst.catalyst_type == "ticker_anomaly" and catalyst.pct_change is not None:
        sign = "+" if catalyst.pct_change > 0 else ""
        ex_m = _EXCESS_METRIC_RE.search(catalyst.label or "")
        ex_str = f", {ex_m.group(1)}" if ex_m else ""
        z_str = f", z={catalyst.return_z_score:+.1f}σ" if catalyst.return_z_score is not None else ""
        v_str = f", {catalyst.rel_volume:.1f}x vol" if catalyst.rel_volume is not None else ""
        return f"${catalyst.ticker} {sign}{catalyst.pct_change:.1f}%{ex_str}{z_str}{v_str}"
    if catalyst.catalyst_type == "polymarket_shock" and catalyst.prob_delta_24h is not None:
        pp = catalyst.prob_delta_24h * 100.0
        sign = "+" if pp > 0 else ""
        out_m = _POLY_OUTCOME_PREFIX_RE.search(catalyst.label or "")
        out_prefix = f"{out_m.group(1).strip()} " if out_m else ""
        p_str = (
            f"{out_prefix}{catalyst.prob_now * 100.0:.0f}%, "
            if catalyst.prob_now is not None
            else (f"{out_prefix}" if out_prefix else "")
        )
        base = f"{p_str}{sign}{pp:.0f}pp/24h"
        if include_question:
            q_m = _POLY_QUESTION_AFTER_PREFIX_RE.match(catalyst.label or "")
            if q_m:
                q_clean = " ".join(q_m.group(1).split()).strip()
                if len(q_clean) > 46:
                    q_clean = q_clean[:45].rstrip(" ,;:-") + "…"
                if q_clean:
                    return f"{base} · {q_clean}"
        return base
    return catalyst.catalyst_type


def _catalyst_embedding_text(catalyst: MarketCatalyst) -> str:
    """Build a cache-stable semantic query string free of volatile daily percentages/z-scores."""
    if catalyst.catalyst_type == "ticker_anomaly":
        parts = [
            catalyst.company_name,
            catalyst.ticker,
            " ".join(catalyst.entity_aliases),
            " ".join(catalyst.domain_keywords),
        ]
        raw_sum = catalyst.summary or ""
        if " — $" in raw_sum:
            parts.append(raw_sum.split(" — $", 1)[0].strip()[:300])
        elif "Live Yahoo headlines:" in raw_sum:
            parts.append(raw_sum.split("Live Yahoo headlines:", 1)[1].strip()[:300])
        return " ".join(p for p in parts if p).strip()

    clean_q = _VOLATILE_LABEL_PREFIX_RE.sub("", catalyst.label or "").strip() or (catalyst.label or "")
    parts = [
        clean_q,
        " ".join(catalyst.entity_aliases),
        " ".join(catalyst.domain_keywords),
    ]
    raw_sum = catalyst.summary or ""
    if " — Polymarket" in raw_sum:
        lead_desc = raw_sum.split(" — Polymarket", 1)[0].strip()
        if lead_desc and lead_desc.lower() != clean_q.lower():
            parts.append(lead_desc[:240])
    return " ".join(p for p in parts if p).strip()


def _verify_catalyst_context_with_status(
    llm_client: Any,
    catalyst: MarketCatalyst,
    item: BotDBItem,
    age_h: float,
    now_iso: str,
    max_retries: int | None = None,
) -> tuple[bool | None, str, int, str]:
    """Verify via a dedicated catalyst-causality prompt and return `(verdict, rationale, attempts, error)`.

    Retries transient HTTP/network/parse errors up to `max_retries` (plus configured fallback
    provider) so callers can fail closed and report persistent failures via Telegram.
    """
    if hasattr(llm_client, "generate_json"):
        system_prompt = (
            "You are a senior semiconductor, AI systems, and deep-tech market analyst. "
            "A public equity just experienced an abnormal beta-adjusted valuation shock or a "
            "Polymarket tech contract just repriced sharply. Decide whether the archived technical "
            "database item provides GENUINE, concrete technical/supply-chain/product/regulatory "
            "context that plausibly explains or directly illuminates this market repricing.\n"
            "ACCEPT (true) ONLY if the DB item describes a concrete engineering bottleneck, yield/supply "
            "constraint, major product/model/architecture release, benchmark leap, customer win/loss, "
            "export control, or clinical/regulatory milestone directly tied to the moving company or "
            "prediction-market question.\n"
            "REJECT (false) routine academic background papers, unrelated company divisions, generic "
            "mentions of the company name, or superficial keyword coincidences.\n"
            "Return strict JSON only."
        )
        user_prompt = (
            "LIVE MARKET / PREDICTION-MARKET CATALYST:\n"
            f"- Type: {catalyst.catalyst_type} ({catalyst.platform})\n"
            f"- Headline: {catalyst.label}\n"
            f"- Metric: {_format_catalyst_metric(catalyst)}\n"
            f"- Company / Ticker: {catalyst.company_name or '-'} ({catalyst.ticker or '-'})\n"
            f"- Key Entities & Domain: {catalyst.entity_aliases[:6]} | {catalyst.domain_keywords[:6]}\n"
            f"- Live Context / Summary: {catalyst.summary}\n\n"
            "BOT DATABASE RESEARCH ITEM:\n"
            f"- Bot Source DB: {item.bot_name} | Age: {age_h:.1f}h | Source: {item.source}\n"
            f"- Title: {item.title}\n"
            f"- Domain: {item.domain}\n"
            f"- Specific Tech: {item.specific_tech}\n"
            f"- Bottleneck: {item.bottleneck_addressed}\n"
            f"- Why It Matters: {item.why_it_matters}\n"
            f"- Thesis: {item.thesis}\n\n"
            "Return JSON with exact keys:\n"
            '  "is_true_catalyst_context": true or false,\n'
            '  "match_type": "direct" | "adjacent" | "none",\n'
            '  "rationale": "1 short sentence explaining why this does or does not illuminate the move"'
        )
        eff_parse_rounds = max(
            1,
            int(max_retries)
            if max_retries is not None
            else int(getattr(llm_client, "max_retries", 1) or 1),
        )
        total_attempts = 0
        last_err = ""
        for _round in range(eff_parse_rounds):
            try:
                parsed = llm_client.generate_json(
                    system_prompt,
                    user_prompt,
                    max_retries=max_retries,
                )
            except TypeError:
                parsed = llm_client.generate_json(system_prompt, user_prompt)
            round_attempts = int(getattr(llm_client, "last_attempts", 1) or 1)
            total_attempts += round_attempts

            if isinstance(parsed, dict):
                raw_flag = parsed.get("is_true_catalyst_context")
                if raw_flag is None:
                    raw_flag = parsed.get("is_true_match")
                if isinstance(raw_flag, bool):
                    return raw_flag, str(parsed.get("rationale") or "").strip(), total_attempts, ""
                if isinstance(raw_flag, str):
                    low = raw_flag.strip().lower()
                    if low in {"true", "yes"}:
                        return True, str(parsed.get("rationale") or "").strip(), total_attempts, ""
                    if low in {"false", "no"}:
                        return False, str(parsed.get("rationale") or "").strip(), total_attempts, ""
                last_err = "LLM returned invalid catalyst verification boolean"
                continue

            # `generate_json` already exhausted its internal retry + failover chain
            last_err = str(getattr(llm_client, "last_error", "") or "LLM verification failed after retries")
            break
        return None, "", total_attempts, last_err or "LLM verification failed after retries"

    synth_cluster = ExternalTrendCluster(
        cluster_id=catalyst.catalyst_id,
        label=catalyst.label,
        signals=[
            ExternalSignal(
                signal_id=catalyst.catalyst_id,
                platform=catalyst.platform,
                source_name=catalyst.platform,
                url=catalyst.url,
                title=catalyst.label,
                summary=catalyst.summary,
                published_at_utc=catalyst.observed_at_utc,
                fetched_at_utc=now_iso,
            )
        ],
        platforms=[catalyst.platform],
        causal_layers=["L3"],
        trend_score=catalyst.catalyst_strength,
        top_terms=(catalyst.entity_aliases + catalyst.domain_keywords)[:8],
    )
    try:
        verdict = llm_client.verify_and_angle_db_match(
            synth_cluster,
            item,
            max_retries=max_retries,
        )
    except TypeError:
        verdict = llm_client.verify_and_angle_db_match(synth_cluster, item)
    attempts = int(verdict.get("attempts") or getattr(llm_client, "last_attempts", 1) or 1)
    err = str(verdict.get("error") or getattr(llm_client, "last_error", "") or "")
    return verdict.get("is_true_match"), str(verdict.get("rationale") or "").strip(), attempts, err


def _verify_catalyst_context_with_llm(
    llm_client: Any,
    catalyst: MarketCatalyst,
    item: BotDBItem,
    age_h: float,
    now_iso: str,
) -> tuple[bool | None, str]:
    """Backwards-compatible wrapper returning `(verdict, rationale)`."""
    verdict, rationale, _attempts, _err = _verify_catalyst_context_with_status(
        llm_client=llm_client,
        catalyst=catalyst,
        item=item,
        age_h=age_h,
        now_iso=now_iso,
    )
    return verdict, rationale


def retrieve_catalyst_db_context(
    catalysts: list[MarketCatalyst],
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: Any | None = None,
    state_store: StateStore | None = None,
    lookback_hours: int = 168,
    ticker_lookback_hours: int | None = None,
    polymarket_lookback_hours: int | None = None,
    min_relevance: float = 7.5,
    min_context_score: float = 42.0,
    max_per_catalyst: int = 2,
    max_total_matches: int = 5,
    cooldown_hours: int = 36,
    verify_max_retries: int | None = None,
    verification_failures_out: list[dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Entity-Catalyst Reverse Retrieval: pair active L3 market/Polymarket shocks directly with
    the highest-conviction fresh DB research illuminating WHY the asset or odds may be moving.

    Fail-closed LLM verification:
    - Stops once `max_llm_checks` is exhausted (never publishes unchecked trailing candidates).
    - Retries transient LLM failures; if verification still fails, holds the candidate out of
      final matches (without caching it as rejected) and appends a failure record to
      `verification_failures_out` for direct Telegram reporting.
    - Deduplicates accepted alerts by both `(catalyst_id, article_key)` and Polymarket
      `(event_slug, article_key)` so sibling sub-markets of one event never re-alert the same
      article across consecutive cycles.
    """
    if not catalysts or not db_items or max_total_matches <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded_urls = exclude_urls or set()
    excluded_keys = {_artifact_key(u) or canonicalize_url(u) for u in excluded_urls if u}

    eff_verify_retries: int | None = verify_max_retries
    if eff_verify_retries is None:
        raw_vr = os.getenv("LLM_VERIFY_MAX_RETRIES", "").strip()
        if raw_vr:
            try:
                eff_verify_retries = max(1, int(raw_vr))
            except ValueError:
                eff_verify_retries = None

    eff_ticker_lookback = (
        int(ticker_lookback_hours)
        if ticker_lookback_hours is not None
        else min(int(lookback_hours), int(os.getenv("CATALYST_TICKER_LOOKBACK_HOURS", "72")))
    )
    eff_poly_lookback = (
        int(polymarket_lookback_hours)
        if polymarket_lookback_hours is not None
        else min(int(lookback_hours), int(os.getenv("CATALYST_POLYMARKET_LOOKBACK_HOURS", "96")))
    )

    max_active_lookback = max(
        (
            eff_ticker_lookback
            if c.catalyst_type == "ticker_anomaly"
            else eff_poly_lookback
        )
        for c in catalysts
    )
    eff_load_lookback = min(int(lookback_hours), max(1, int(max_active_lookback)))

    prior_alerts = (
        state_store.get_catalyst_alert_history(lookback_hours=cooldown_hours, now_utc=now)
        if (state_store is not None and cooldown_hours > 0)
        else {}
    )

    eligible: list[tuple[BotDBItem, float]] = []
    seen_keys: set[str] = set()
    for item in db_items:
        if not item.url or item.relevance_score < float(min_relevance):
            continue
        if _is_automated_ci_release_url(item.url):
            continue
        dk = _artifact_key(item.url) or canonicalize_url(item.url)
        if not dk or item.url in excluded_urls or dk in excluded_keys or dk in seen_keys:
            continue
        is_fresh, _eff_dt, age_h, _reason = resolve_item_freshness_utc(
            published_at=item.published_at,
            created_at=item.created_at,
            url=item.url,
            source_type=item.source_type,
            now_utc=now,
            lookback_hours=eff_load_lookback,
            max_future_skew_hours=DB_FUTURE_TIMESTAMP_SKEW_HOURS,
        )
        if not is_fresh or age_h is None:
            continue
        seen_keys.add(dk)
        eligible.append((item, age_h))

    if not eligible:
        return []

    cat_texts = [_catalyst_embedding_text(c) for c in catalysts]
    item_texts = [it.match_text() for it, _ in eligible]

    sim_mat: np.ndarray
    is_dense = False
    if embedding_engine is not None and getattr(embedding_engine, "enabled", False):
        dense_all, _ = embedding_engine.embed_texts(cat_texts + item_texts)
        if (
            dense_all is not None
            and dense_all.ndim == 2
            and dense_all.shape[0] == len(cat_texts) + len(item_texts)
            and dense_all.shape[1] > 0
        ):
            c_vecs = dense_all[: len(cat_texts)]
            i_vecs = dense_all[len(cat_texts) :]
            sim_mat = np.clip(c_vecs @ i_vecs.T, 0.0, 1.0)
            is_dense = True
        else:
            sp_all, _, _ = compute_tfidf_sparse(cat_texts + item_texts)
            sim_mat = sparse_cosine_similarity_matrix(sp_all[: len(cat_texts)], sp_all[len(cat_texts) :])
    else:
        sp_all, _, _ = compute_tfidf_sparse(cat_texts + item_texts)
        sim_mat = sparse_cosine_similarity_matrix(sp_all[: len(cat_texts)], sp_all[len(cat_texts) :])

    raw_candidates: list[tuple[float, MarketCatalyst, BotDBItem, float, list[str], float]] = []
    sem_only_floor = 0.78 if is_dense else 0.38

    for c_idx, cat in enumerate(catalysts):
        for i_idx, (item, age_h) in enumerate(eligible):
            if cat.catalyst_type == "ticker_anomaly" and age_h > float(eff_ticker_lookback):
                continue
            if cat.catalyst_type == "polymarket_shock" and age_h > float(eff_poly_lookback):
                continue

            matched_ents, primary_hit = _match_catalyst_entities_in_item(cat, item)
            sem_sim = float(sim_mat[c_idx, i_idx])

            if cat.catalyst_type == "ticker_anomaly":
                if not matched_ents:
                    continue
                ent_pts = 32.0 if primary_hit else 20.0
                if len(matched_ents) >= 2:
                    ent_pts = min(38.0, ent_pts + 6.0)
                sem_pts = min(14.0, sem_sim * 18.0)
                recency_hl = 24.0
            else:
                if not matched_ents and sem_sim < sem_only_floor:
                    continue
                ent_pts = (26.0 if primary_hit else 16.0) if matched_ents else 0.0
                sem_pts = min(34.0, sem_sim * 42.0)
                recency_hl = 48.0

            rel_pts = 24.0 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))
            recency_pts = 16.0 * math.exp(-math.log(2.0) * (age_h / recency_hl))
            cat_pts = 10.0 * max(0.0, min(1.0, float(cat.catalyst_strength) / 100.0))
            ctx_score = round(min(100.0, ent_pts + sem_pts + rel_pts + recency_pts + cat_pts), 1)

            if ctx_score < float(min_context_score):
                continue
            raw_candidates.append((ctx_score, cat, item, age_h, matched_ents, sem_sim))

    raw_candidates.sort(key=lambda r: (r[0], r[2].relevance_score, -r[3]), reverse=True)

    results: list[CatalystContextMatch] = []
    persist_records: list[dict[str, Any]] = []
    used_item_keys: set[str] = set()
    used_event_article_keys: set[str] = set()
    per_cat_count: dict[str, int] = {}
    llm_checks = 0
    max_llm_checks = max(4, max_total_matches * 2)
    llm_configured = llm_client is not None and (
        bool(llm_client.provider_chain())
        if hasattr(llm_client, "provider_chain")
        else bool(llm_client.has_available_provider())
    )
    recorded_failures = 0
    now_iso = now.isoformat()

    for ctx_score, cat, item, age_h, matched_ents, sem_sim in raw_candidates:
        if len(results) >= max_total_matches:
            break
        if per_cat_count.get(cat.catalyst_id, 0) >= max_per_catalyst:
            continue
        ik = _artifact_key(item.url) or canonicalize_url(item.url)
        if ik in used_item_keys:
            continue
        alert_dedup_key = f"{cat.catalyst_id}:{ik}"
        rej_dedup_key = f"rej:{alert_dedup_key}"
        event_key = _catalyst_event_key(cat)
        event_article_key = f"{event_key}:{ik}"
        if (
            alert_dedup_key in prior_alerts
            or rej_dedup_key in prior_alerts
            or event_article_key in prior_alerts
            or event_article_key in used_event_article_keys
        ):
            continue

        llm_verified: bool | None = None
        if llm_configured and llm_client is not None:
            if llm_checks >= max_llm_checks:
                log.info(
                    "Catalyst LLM verification budget exhausted (%d/%d); stopping fail-closed.",
                    llm_checks,
                    max_llm_checks,
                )
                break
            if not llm_client.has_available_provider():
                err_reason = (
                    llm_client._unavailable_reason()
                    if hasattr(llm_client, "_unavailable_reason")
                    else "LLM provider unavailable"
                )
                if verification_failures_out is not None and recorded_failures < max_llm_checks:
                    recorded_failures += 1
                    verification_failures_out.append(
                        {
                            "track": "Track 2A-Catalyst",
                            "bot_name": item.bot_name,
                            "db_item_id": item.item_id,
                            "composite_id": item.composite_id,
                            "title": item.title,
                            "url": item.url,
                            "target_label": _format_catalyst_metric(cat, include_question=True),
                            "attempts": 0,
                            "error": err_reason,
                        }
                    )
                continue

            llm_checks += 1
            llm_verified, rationale, attempts, err_msg = _verify_catalyst_context_with_status(
                llm_client=llm_client,
                catalyst=cat,
                item=item,
                age_h=age_h,
                now_iso=now_iso,
                max_retries=eff_verify_retries,
            )
            if llm_verified is False:
                log.info(
                    "LLM rejected catalyst context [%s #%d] vs '%s': %s",
                    item.bot_name,
                    item.item_id,
                    cat.label[:50],
                    rationale,
                )
                persist_records.append(
                    {
                        "dedup_key": rej_dedup_key,
                        "catalyst_id": cat.catalyst_id,
                        "url": item.url,
                    }
                )
                continue
            if llm_verified is None:
                log.warning(
                    "Catalyst LLM verification FAILED after %d attempt(s) for [%s #%d] vs '%s' "
                    "(held fail-closed for Telegram alert): %s",
                    attempts,
                    item.bot_name,
                    item.item_id,
                    cat.label[:50],
                    err_msg,
                )
                if verification_failures_out is not None:
                    recorded_failures += 1
                    verification_failures_out.append(
                        {
                            "track": "Track 2A-Catalyst",
                            "bot_name": item.bot_name,
                            "db_item_id": item.item_id,
                            "composite_id": item.composite_id,
                            "title": item.title,
                            "url": item.url,
                            "target_label": _format_catalyst_metric(cat, include_question=True),
                            "attempts": attempts,
                            "error": err_msg or "LLM verification failed after retries",
                        }
                    )
                continue

        used_item_keys.add(ik)
        used_event_article_keys.add(event_article_key)
        per_cat_count[cat.catalyst_id] = per_cat_count.get(cat.catalyst_id, 0) + 1
        persist_records.append(
            {
                "dedup_key": alert_dedup_key,
                "catalyst_id": cat.catalyst_id,
                "url": item.url,
            }
        )
        if event_article_key != alert_dedup_key:
            persist_records.append(
                {
                    "dedup_key": event_article_key,
                    "catalyst_id": event_key,
                    "url": item.url,
                }
            )
        results.append(
            CatalystContextMatch(
                catalyst_id=cat.catalyst_id,
                catalyst_type=cat.catalyst_type,
                catalyst_label=cat.label,
                catalyst_url=cat.url,
                catalyst_metric=_format_catalyst_metric(cat, include_question=True),
                catalyst_strength=cat.catalyst_strength,
                bot_name=item.bot_name,
                db_item_id=item.item_id,
                composite_id=item.composite_id,
                title=item.title,
                url=item.url,
                source=item.source,
                domain=item.domain,
                published_at=item.published_at or item.created_at,
                published_age_hours=round(age_h, 1),
                db_relevance_score=item.relevance_score,
                specific_tech=item.specific_tech,
                bottleneck_addressed=item.bottleneck_addressed,
                why_it_matters=item.why_it_matters,
                matched_entities=matched_ents[:5],
                semantic_similarity=round(sem_sim, 3),
                context_score=ctx_score,
                llm_verified=llm_verified,
            )
        )

    if state_store is not None and persist_records:
        state_store.record_catalyst_alerts(persist_records, surfaced_at_utc=now_iso)

    return [r.to_dict() for r in results]
