"""Phase 2 Layer L3 Market & Prediction-Market Catalyst Collectors + Reverse Entity Retrieval.

Zero extra pip dependencies (pure `requests` + stdlib + `numpy` — safe for 1 vCPU / 1 GB VPS):
1. Bellwether Ticker Anomaly Detector (`collect_market_ticker_anomalies`):
   - Queries Yahoo Finance public v8 chart JSON (`/v8/finance/chart/{symbol}?range=1mo&interval=1d`).
   - Computes trailing 20-day return z-score and median-normalized relative volume (strictly
     excluding the latest bar from its own baseline) and fires ONLY on genuine statistical shocks
     (|pct_change| >= min_pct_move AND (|return_z| >= min_return_z OR rel_volume >= min_rel_volume)).
   - Rejects stale weekend/holiday bars older than `max_bar_age_hours` (default 36h) so Friday
     moves do not keep re-firing all weekend.
2. Polymarket Tech/AI Odds-Shock Detector (`collect_polymarket_shocks`):
   - Queries Polymarket public Gamma API (`https://gamma-api.polymarket.com/markets`), paginating
     past high-volume sports/crypto markets (up to 300 active contracts).
   - Filters strictly to technology, AI, semiconductors, space, energy, robotics, quantum, and
     biotech contracts (excluding sports, politics, pop culture, and bare crypto price bets).
   - Fires ONLY on genuine 24h odds repricing shocks (|prob_delta_24h| >= 8pp AND volume24hr >= $15k)
     and deduplicates per sub-market slug/id so multi-outcome events never drop sibling outcomes.
3. Entity-Catalyst Reverse Retrieval (`retrieve_catalyst_db_context`):
   - Solves Track 2A's text-to-text blind spot when a stock or prediction market reprices BEFORE
     Hacker News or GitHub publishes a headline.
   - Matches active L3 catalysts directly against recent (<=168h) high-conviction DB records
     using context-aware entity boundaries (blocking robotics "arm", electrical "18A",
     "meta-learning", and satellite "constellation" false positives) + dense/sparse semantic alignment,
     with `StateStore` cooldown persistence so recurring daemon cycles do not spam repeat alerts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests

from src.external_collectors import canonicalize_url
from src.models import (
    BotDBItem,
    CatalystContextMatch,
    CollectorStatus,
    ExternalSignal,
    ExternalTrendCluster,
    MarketCatalyst,
)
from src.security_utils import is_safe_http_url, redact_secrets, validate_ticker_symbol
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
)
from src.state_store import StateStore
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import _artifact_key

log = logging.getLogger(__name__)

# Browser-like UA used on dedicated no-429-retry Yahoo Finance session to avoid instant bot-UA blocks
YAHOO_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Bellwether AI hardware, foundry, memory, lithography, compute, power & quantum tickers
# mapped to `(company_name, entity_aliases, domain_keywords)` for reverse DB retrieval.
TICKER_ENTITY_PROFILES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "NVDA": ("NVIDIA", ("nvidia", "blackwell", "rubin", "cuda", "nvlink", "gb200", "gb300"), ("gpu", "accelerator", "inference", "packaging")),
    "TSM": ("TSMC", ("tsmc", "cowos", "cowos-l", "cowos-s", "tsmc a16", "n2"), ("foundry", "wafer", "interposer", "packaging", "2nm")),
    "ASML": ("ASML", ("asml", "high-na", "euv", "exe:5000", "exe:5200"), ("lithography", "pellicle", "wafer", "scanner")),
    "MU": ("Micron", ("micron", "hbm4", "hbm3e"), ("hbm", "dram", "memory", "bandwidth")),
    "AVGO": ("Broadcom", ("broadcom", "tomahawk", "xpu"), ("asic", "custom silicon", "networking", "co-packaged optics")),
    "AMD": ("AMD", ("amd", "mi350", "mi355", "mi400", "rocm", "epyc"), ("gpu", "accelerator", "inference", "cpu")),
    "INTC": ("Intel", ("intel", "intel 18a", "intel 14a", "panther lake", "clearwater forest"), ("foundry", "backside power", "packaging", "foveros")),
    "ARM": ("Arm Holdings", ("arm holdings", "arm neoverse", "arm cortex", "arm64", "armv9"), ("cpu", "isa", "silicon", "server")),
    "ALAB": ("Astera Labs", ("astera", "astera labs", "scorpio", "aries"), ("retimer", "pcie", "ualink", "interconnect")),
    "MRVL": ("Marvell", ("marvell",), ("asic", "optical", "dsp", "co-packaged optics", "interconnect")),
    "SMCI": ("Supermicro", ("supermicro", "super micro"), ("liquid cooling", "rack", "server")),
    "VRT": ("Vertiv", ("vertiv",), ("liquid cooling", "thermal", "800v", "datacenter power")),
    "AMAT": ("Applied Materials", ("applied materials",), ("deposition", "etch", "wafer", "packaging")),
    "LRCX": ("Lam Research", ("lam research",), ("etch", "deposition", "wafer", "hbm")),
    "KLAC": ("KLA", ("kla",), ("metrology", "inspection", "yield", "wafer")),
    "SNPS": ("Synopsys", ("synopsys",), ("eda", "chiplet", "verification", "tape-out")),
    "CDNS": ("Cadence", ("cadence",), ("eda", "verification", "simulation", "chiplet")),
    "GOOG": ("Google", ("google", "deepmind", "tpu", "gemini", "trillium", "ironwood"), ("tpu", "ai", "quantum", "willow")),
    "MSFT": ("Microsoft", ("microsoft", "azure", "maia", "majorana"), ("cloud", "datacenter", "quantum", "ai")),
    "META": ("Meta", ("meta", "llama", "mtia"), ("open-weight", "ai", "datacenter", "training")),
    "AMZN": ("Amazon", ("amazon", "aws", "trainium", "inferentia", "graviton"), ("cloud", "asic", "datacenter", "inference")),
    "TSLA": ("Tesla", ("tesla", "optimus", "dojo"), ("humanoid", "robotics", "fsd", "battery")),
    "OKLO": ("Oklo", ("oklo",), ("nuclear", "smr", "reactor", "datacenter power")),
    "IONQ": ("IonQ", ("ionq",), ("quantum", "trapped-ion", "qubit")),
}

DEFAULT_MARKET_TICKERS: tuple[str, ...] = tuple(TICKER_ENTITY_PROFILES.keys())

# Context-aware guards mirroring Track 2B so robotics "arm", "meta-learning", etc. never false-match
_ARM_SILICON_CTX_RE = re.compile(
    r"(?:(?<![a-z0-9-])arm(?:'s|-based)?\s+(?:cpu|cpus|core|cores|soc|socs|chip|chips|isa|"
    r"architecture|processor|processors|server|servers|silicon|foundry|license|licensing|ipo)\b"
    r"|\b(?:cpu|soc|isa|neoverse|cortex|graviton|grace)\s+arm(?![a-z0-9-]))",
    re.IGNORECASE,
)
_META_COMPANY_CTX_RE = re.compile(
    r"(?<![a-z0-9-])meta(?:'s)?(?![a-z0-9-])(?!\s+(?:learning|analysis|analyses|heuristic|heuristics|"
    r"model|models|surface|surfaces|material|materials|atom|atoms|data|stable|stability|"
    r"bolic|bolism|static|stasis|cognitive|programming|language|study|studies|review|reviews)\b)",
    re.IGNORECASE,
)

# Tech/AI/Deep-Tech domain filter for Polymarket contracts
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

# Excludes bare crypto price-level bets & sports/entertainment noise that occasionally mention tech words
_POLYMARKET_EXCLUDE_RE = re.compile(
    r"\b(?:"
    r"bitcoin|btc|ethereum|eth|solana|sol|dogecoin|xrp|memecoin|airdrop|fdv|market\s+cap\s+of\s+.*coin"
    r"|nba|nfl|mlb|nhl|ufc|premier\s+league|champions\s+league|world\s+cup|super\s+bowl|oscar|grammy|box\s+office"
    r")\b",
    re.IGNORECASE,
)

_POLY_STOPWORDS = frozenset(
    {
        "will", "what", "when", "where", "which", "before", "after", "above", "below",
        "reach", "release", "launch", "announce", "first", "next", "best", "most",
        "market", "price", "stock", "share", "year", "month", "week", "quarter",
        "2025", "2026", "2027", "2028", "january", "february", "march", "april",
        "june", "july", "august", "september", "october", "november", "december",
        "yes", "no", "true", "false", "over", "under", "more", "than", "from", "with",
        "have", "does", "into", "this", "that", "their", "company", "model",
    }
)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _make_catalyst_id(platform: str, key: str) -> str:
    return hashlib.sha1(f"{platform}:{key}".encode("utf-8")).hexdigest()[:16]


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
            else:
                ok = bool(re.search(rf"(?<![a-z0-9-]){re.escape(alias)}(?![a-z0-9-])", low))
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


def collect_market_ticker_anomalies(
    session: requests.Session,
    tickers: list[str] | None = None,
    min_pct_move: float = 3.5,
    min_return_z: float = 1.8,
    min_rel_volume: float = 1.6,
    max_bar_age_hours: float = 36.0,
    max_items: int = 12,
    min_std_floor: float = 1.0,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect statistically abnormal daily moves on AI/semiconductor/deep-tech bellwethers (Layer L3).

    Uses Yahoo Finance's public v8 chart JSON endpoint with zero extra dependencies.
    Trailing 20-day return std and median volume strictly exclude the latest bar so an
    anomaly never dilutes its own baseline.
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    raw_tickers = list(tickers) if tickers is not None else list(DEFAULT_MARKET_TICKERS)
    valid_tickers: list[str] = []
    seen_sym: set[str] = set()
    for raw_t in raw_tickers:
        sym = validate_ticker_symbol(raw_t)
        if not sym:
            log.warning("Skipping invalid market ticker symbol: %r", str(raw_t)[:32])
            continue
        if sym not in seen_sym:
            seen_sym.add(sym)
            valid_tickers.append(sym)

    if not valid_tickers:
        return [], [], CollectorStatus("market_anomaly", False, "disabled", 0, "No valid tickers configured")

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    errors: list[str] = []
    checked = 0

    for sym in valid_tickers:
        try:
            resp = session.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                params={"range": "1mo", "interval": "1d"},
                timeout=10,
            )
            if resp.status_code in (403, 429):
                msg = redact_secrets(f"HTTP {resp.status_code} rate-limited on {sym}")
                log.warning("Market anomaly collector rate-limited: %s", msg)
                errors.append(msg)
                break
            if resp.status_code != 200:
                errors.append(redact_secrets(f"{sym} HTTP {resp.status_code}"))
                continue

            checked += 1
            raw_json = resp.json()
            chart = raw_json.get("chart") if isinstance(raw_json, dict) else {}
            results = chart.get("result") if isinstance(chart, dict) else None
            if not results or not isinstance(results[0], dict):
                continue

            res0 = results[0]
            timestamps = res0.get("timestamp") or []
            quotes = ((res0.get("indicators") or {}).get("quote") or [{}])[0] or {}
            closes_raw = quotes.get("close") or []
            vols_raw = quotes.get("volume") or []
            vols_padded = list(vols_raw) + [0.0] * max(0, len(timestamps) - len(vols_raw))

            bars: list[tuple[int, float, float]] = []
            for ts_v, c_v, v_v in zip(timestamps, closes_raw, vols_padded):
                if ts_v is None or c_v is None:
                    continue
                try:
                    c_f = float(c_v)
                    v_f = max(0.0, float(v_v or 0.0))
                    ts_i = int(ts_v)
                except (TypeError, ValueError):
                    continue
                if c_f > 0.0:
                    bars.append((ts_i, c_f, v_f))

            if len(bars) < 6:
                continue

            latest_ts, last_close, last_vol = bars[-1]
            prev_close = bars[-2][1]
            bar_dt = datetime.fromtimestamp(latest_ts, tz=timezone.utc)
            bar_age_h = max(0.0, (now - bar_dt).total_seconds() / 3600.0)
            if bar_age_h > float(max_bar_age_hours):
                continue

            pct_change = ((last_close - prev_close) / prev_close) * 100.0
            abs_pct = abs(pct_change)
            if abs_pct < float(min_pct_move):
                continue

            # Trailing daily returns strictly BEFORE the latest bar (no baseline contamination)
            hist_returns: list[float] = []
            for idx_b in range(1, len(bars) - 1):
                p0, p1 = bars[idx_b - 1][1], bars[idx_b][1]
                if p0 > 0.0:
                    hist_returns.append(((p1 - p0) / p0) * 100.0)

            if len(hist_returns) >= 4:
                mean_r = sum(hist_returns) / len(hist_returns)
                var_r = sum((r - mean_r) ** 2 for r in hist_returns) / max(1, len(hist_returns) - 1)
                std_r = max(float(min_std_floor), math.sqrt(var_r))
                return_z = (pct_change - mean_r) / std_r
            else:
                return_z = pct_change / 2.5

            hist_vols = [b[2] for b in bars[:-1] if b[2] > 0.0]
            med_vol = _median(hist_vols) if hist_vols else 0.0
            rel_vol = (last_vol / med_vol) if (med_vol > 0.0 and last_vol > 0.0) else 1.0

            # Strictly require statistical return z-score OR abnormal relative volume confirmation
            # so high-beta names (OKLO, IONQ, SMCI, TSLA) cannot bypass on routine ±6% noise swings.
            is_anomaly = (
                abs(return_z) >= float(min_return_z)
                or rel_vol >= float(min_rel_volume)
            )
            if not is_anomaly:
                continue

            profile = TICKER_ENTITY_PROFILES.get(sym, (sym, (sym.lower(),), ("tech",)))
            company, aliases, domain_kws = profile
            direction = "surges" if pct_change > 0 else "drops"
            sign = "+" if pct_change > 0 else ""

            strength = round(
                min(
                    100.0,
                    25.0
                    + min(35.0, abs_pct * 4.0)
                    + min(25.0, abs(return_z) * 8.0)
                    + min(15.0, max(0.0, rel_vol - 1.0) * 10.0),
                ),
                1,
            )

            day_tag = bar_dt.strftime("%Y%m%d")
            url = f"https://finance.yahoo.com/quote/{sym}?anomaly={day_tag}"
            label = (
                f"${sym} ({company}) {direction} {sign}{pct_change:.1f}% "
                f"(z={return_z:+.1f}σ, {rel_vol:.1f}x vol)"
            )
            summary = (
                f"Market shock on ${sym} ({company}): {sign}{pct_change:.2f}% move "
                f"(20d z={return_z:+.2f}, relative volume {rel_vol:.2f}x). "
                f"Focus: {', '.join(list(aliases[:4]) + list(domain_kws[:4]))}."
            )
            age_h = max(1.0, min(48.0, bar_age_h if bar_age_h > 0.0 else 1.0))

            eng_score = round(20.0 + abs_pct * 8.0 + abs(return_z) * 12.0, 2)
            eng_shares = round(max(0.0, rel_vol - 1.0) * 20.0, 2)

            cat_id = _make_catalyst_id("market_anomaly", f"{sym}:{day_tag}")
            catalysts.append(
                MarketCatalyst(
                    catalyst_id=cat_id,
                    catalyst_type="ticker_anomaly",
                    platform="market_anomaly",
                    label=label,
                    url=url,
                    observed_at_utc=bar_dt.isoformat(),
                    ticker=sym,
                    company_name=company,
                    entity_aliases=list(aliases),
                    domain_keywords=list(domain_kws),
                    pct_change=round(pct_change, 2),
                    return_z_score=round(return_z, 2),
                    rel_volume=round(rel_vol, 2),
                    catalyst_strength=strength,
                    summary=summary,
                )
            )
            signals.append(
                ExternalSignal(
                    signal_id=cat_id,
                    platform="market_anomaly",
                    source_name="Market Anomaly",
                    url=url,
                    title=label[:220],
                    summary=summary[:1000],
                    published_at_utc=bar_dt.isoformat(),
                    fetched_at_utc=now_iso,
                    score=eng_score,
                    comments=0.0,
                    shares=eng_shares,
                    tags=list(dict.fromkeys([sym.lower(), company.lower()] + list(aliases[:3]) + list(domain_kws[:3])))[:8],
                    age_hours=age_h,
                )
            )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Market anomaly exception for %s: %s", sym, safe_exc)
            errors.append(safe_exc)

    paired = sorted(
        zip(catalysts, signals),
        key=lambda pair: pair[0].catalyst_strength,
        reverse=True,
    )[:max_items]
    catalysts = [p[0] for p in paired]
    signals = [p[1] for p in paired]

    status = "ok" if checked > 0 or not errors else "error"
    detail = f"checked={checked}, shocks={len(catalysts)}" if not errors else "; ".join(errors[:2])
    return signals, catalysts, CollectorStatus("market_anomaly", True, status, len(signals), detail)


def _parse_yes_probability(raw_prices: Any) -> float | None:
    """Safely parse Polymarket's `outcomePrices` (JSON-encoded string or list) into Yes probability [0, 1]."""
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


def collect_polymarket_shocks(
    session: requests.Session,
    min_prob_shift: float = 0.08,
    min_volume_24h: float = 15000.0,
    max_items: int = 12,
    max_pages: int = 3,
    now_utc: datetime | None = None,
) -> tuple[list[ExternalSignal], list[MarketCatalyst], CollectorStatus]:
    """Detect real-money 24h odds repricing shocks on AI/tech/semiconductor/deep-tech Polymarket contracts (Layer L3)."""
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()

    markets: list[dict[str, Any]] = []
    page_size = 100
    for page_idx in range(max(1, int(max_pages))):
        try:
            resp = session.get(
                "https://gamma-api.polymarket.com/markets",
                params={
                    "active": "true",
                    "closed": "false",
                    "archived": "false",
                    "order": "volume24hr",
                    "ascending": "false",
                    "limit": page_size,
                    "offset": page_idx * page_size,
                },
                timeout=15,
            )
            if resp.status_code != 200:
                msg = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:140]}")
                log.warning("Polymarket collector failed (page %d): %s", page_idx, msg)
                if not markets:
                    return [], [], CollectorStatus("polymarket", True, "error", 0, msg)
                break

            payload = resp.json()
            page_items = [m for m in payload if isinstance(m, dict)] if isinstance(payload, list) else []
            markets.extend(page_items)
            if len(page_items) < page_size:
                break
            # Stop paginating once volume24hr drops below our liquidity floor
            try:
                last_vol = float(page_items[-1].get("volume24hr") or page_items[-1].get("volume24hrClob") or 0.0)
                if last_vol < float(min_volume_24h):
                    break
            except (TypeError, ValueError):
                pass
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Polymarket collector exception: %s", safe_exc)
            if not markets:
                return [], [], CollectorStatus("polymarket", True, "error", 0, safe_exc)
            break

    signals: list[ExternalSignal] = []
    catalysts: list[MarketCatalyst] = []
    seen_market_keys: set[str] = set()

    for mkt in markets:
        question = str(mkt.get("question") or "").strip()
        if not question:
            continue

        desc = str(mkt.get("description") or "").strip()
        check_text = f"{question} {desc[:240]}"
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
        prob_str = f"{prob_now * 100.0:.0f}%" if prob_now is not None else "n/a"
        vol_k = vol_24h / 1000.0
        entities, keywords = _extract_polymarket_entities(question)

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
        summary = (
            f"Prediction-market repricing: {question} moved {sign}{delta_pp:.1f}pp in 24h "
            f"to {prob_str} on ${vol_24h:,.0f} 24h volume. {desc[:300]}"
        ).strip()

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
                # Matches the 24h `oneDayPriceChange` window so Output 1 velocity isn't inflated 12x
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
    return signals, catalysts, CollectorStatus("polymarket", True, "ok", len(signals), f"shocks={len(catalysts)}")


def _match_catalyst_entities_in_item(
    catalyst: MarketCatalyst,
    item: BotDBItem,
) -> tuple[list[str], bool]:
    """Return `(matched_aliases, primary_hit)` using strict context-aware boundary matching.

    `primary_hit` is True when a matched entity/alias appears in `title` or `specific_tech`.
    """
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
        else:
            pat = rf"(?<![a-z0-9-]){re.escape(a)}(?![a-z0-9-])"
            ok_full = bool(re.search(pat, full_low))
            ok_prim = bool(re.search(pat, primary_low))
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


def _format_catalyst_metric(catalyst: MarketCatalyst) -> str:
    if catalyst.catalyst_type == "ticker_anomaly" and catalyst.pct_change is not None:
        sign = "+" if catalyst.pct_change > 0 else ""
        z_str = f", z={catalyst.return_z_score:+.1f}σ" if catalyst.return_z_score is not None else ""
        v_str = f", {catalyst.rel_volume:.1f}x vol" if catalyst.rel_volume is not None else ""
        return f"${catalyst.ticker} {sign}{catalyst.pct_change:.1f}%{z_str}{v_str}"
    if catalyst.catalyst_type == "polymarket_shock" and catalyst.prob_delta_24h is not None:
        pp = catalyst.prob_delta_24h * 100.0
        sign = "+" if pp > 0 else ""
        p_str = f"{catalyst.prob_now * 100.0:.0f}%, " if catalyst.prob_now is not None else ""
        return f"{p_str}{sign}{pp:.0f}pp/24h"
    return catalyst.catalyst_type


def retrieve_catalyst_db_context(
    catalysts: list[MarketCatalyst],
    db_items: list[BotDBItem],
    exclude_urls: set[str] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    llm_client: Any | None = None,
    state_store: StateStore | None = None,
    lookback_hours: int = 168,
    min_relevance: float = 7.5,
    min_context_score: float = 42.0,
    max_per_catalyst: int = 2,
    max_total_matches: int = 5,
    cooldown_hours: int = 36,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Entity-Catalyst Reverse Retrieval: pair active L3 market/Polymarket shocks directly with
    the highest-conviction recent DB research explaining WHY the asset or odds may be moving."""
    if not catalysts or not db_items or max_total_matches <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    excluded_urls = exclude_urls or set()
    excluded_keys = {_artifact_key(u) or canonicalize_url(u) for u in excluded_urls if u}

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
        dk = _artifact_key(item.url) or canonicalize_url(item.url)
        if not dk or item.url in excluded_urls or dk in excluded_keys or dk in seen_keys:
            continue
        is_fresh, _eff_dt, age_h, _reason = resolve_item_freshness_utc(
            published_at=item.published_at,
            created_at=item.created_at,
            url=item.url,
            source_type=item.source_type,
            now_utc=now,
            lookback_hours=lookback_hours,
        )
        if not is_fresh or age_h is None:
            continue
        seen_keys.add(dk)
        eligible.append((item, age_h))

    if not eligible:
        return []

    cat_texts = [f"{c.label} {' '.join(c.entity_aliases)} {' '.join(c.domain_keywords)}" for c in catalysts]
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
    sem_only_floor = 0.68 if is_dense else 0.30

    for c_idx, cat in enumerate(catalysts):
        for i_idx, (item, age_h) in enumerate(eligible):
            matched_ents, primary_hit = _match_catalyst_entities_in_item(cat, item)
            sem_sim = float(sim_mat[c_idx, i_idx])

            if cat.catalyst_type == "ticker_anomaly":
                if not matched_ents:
                    continue
                ent_pts = 32.0 if primary_hit else 20.0
                if len(matched_ents) >= 2:
                    ent_pts = min(38.0, ent_pts + 6.0)
                sem_pts = min(14.0, sem_sim * 18.0)
            else:
                if not matched_ents and sem_sim < sem_only_floor:
                    continue
                ent_pts = (26.0 if primary_hit else 16.0) if matched_ents else 0.0
                sem_pts = min(34.0, sem_sim * 42.0)

            rel_pts = 24.0 * max(0.0, min(1.0, (float(item.relevance_score) - 7.0) / 3.0))
            recency_pts = 16.0 * math.exp(-math.log(2.0) * (age_h / 48.0))
            cat_pts = 10.0 * max(0.0, min(1.0, float(cat.catalyst_strength) / 100.0))
            ctx_score = round(min(100.0, ent_pts + sem_pts + rel_pts + recency_pts + cat_pts), 1)

            if ctx_score < float(min_context_score):
                continue
            raw_candidates.append((ctx_score, cat, item, age_h, matched_ents, sem_sim))

    raw_candidates.sort(key=lambda r: (r[0], r[2].relevance_score, -r[3]), reverse=True)

    results: list[CatalystContextMatch] = []
    persist_records: list[dict[str, Any]] = []
    used_item_keys: set[str] = set()
    per_cat_count: dict[str, int] = {}
    llm_checks = 0
    max_llm_checks = max(4, max_total_matches * 2)
    use_llm = llm_client is not None and llm_client.has_available_provider()

    for ctx_score, cat, item, age_h, matched_ents, sem_sim in raw_candidates:
        if len(results) >= max_total_matches:
            break
        if per_cat_count.get(cat.catalyst_id, 0) >= max_per_catalyst:
            continue
        ik = _artifact_key(item.url) or canonicalize_url(item.url)
        if ik in used_item_keys:
            continue
        alert_dedup_key = f"{cat.catalyst_id}:{ik}"
        if alert_dedup_key in prior_alerts:
            continue

        llm_verified: bool | None = None
        if use_llm and llm_checks < max_llm_checks:
            llm_checks += 1
            synth_cluster = ExternalTrendCluster(
                cluster_id=cat.catalyst_id,
                label=cat.label,
                signals=[
                    ExternalSignal(
                        signal_id=cat.catalyst_id,
                        platform=cat.platform,
                        source_name=cat.platform,
                        url=cat.url,
                        title=cat.label,
                        summary=cat.summary,
                        published_at_utc=cat.observed_at_utc,
                        fetched_at_utc=now.isoformat(),
                    )
                ],
                platforms=[cat.platform],
                causal_layers=["L3"],
                trend_score=cat.catalyst_strength,
                top_terms=(cat.entity_aliases + cat.domain_keywords)[:8],
            )
            verdict = llm_client.verify_and_angle_db_match(synth_cluster, item)
            llm_verified = verdict.get("is_true_match")
            if llm_verified is False:
                log.info(
                    "LLM rejected catalyst context [%s #%d] vs '%s': %s",
                    item.bot_name,
                    item.item_id,
                    cat.label[:50],
                    str(verdict.get("rationale") or ""),
                )
                continue

        used_item_keys.add(ik)
        per_cat_count[cat.catalyst_id] = per_cat_count.get(cat.catalyst_id, 0) + 1
        persist_records.append(
            {
                "dedup_key": alert_dedup_key,
                "catalyst_id": cat.catalyst_id,
                "url": item.url,
            }
        )
        results.append(
            CatalystContextMatch(
                catalyst_id=cat.catalyst_id,
                catalyst_type=cat.catalyst_type,
                catalyst_label=cat.label,
                catalyst_url=cat.url,
                catalyst_metric=_format_catalyst_metric(cat),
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
        state_store.record_catalyst_alerts(persist_records, surfaced_at_utc=now.isoformat())

    return [r.to_dict() for r in results]
