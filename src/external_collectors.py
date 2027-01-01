"""Strictly external live developer, research, social, media, and market trend collectors.

3-Layer Causal Propagation Architecture (Zero Circular Leakage, $0 Core Stack):
- L1 (Artifact Ignition):
  * Hugging Face Trending Models & Spaces (`/api/models`, `/api/spaces` sorted by `trendingScore`)
  * Hugging Face Daily Papers (`/api/daily_papers`)
  * GitHub Core Infrastructure Releases (`/repos/{owner}/{repo}/releases` — milestone drops, no CI tags)
  * GitHub Velocity (`search/repositories` for newly created breakout repos)
- L2 (Builder & Curated Social):
  * Hacker News (Algolia `search_by_date` general + 12 technical domain queries)
  * Lobste.rs (`/hottest.json`)
  * Bluesky Public AppView Feeds (`public.api.bsky.app`, zero-auth curated AI/tech/science feeds,
    plus optional authenticated PDS search when credentials are configured, both enforcing `BLUESKY_MIN_ENGAGEMENT`)
  * Mastodon Tech Instances (`hachyderm.io`, `sigmoid.social`, `fosstodon.org` `/api/v1/trends/links`)
- L3 (Media, Market & Real-Money Shocks):
  * Techmeme Frontpage Clusters (`techmeme.com/feed.xml` with clustered coverage reaction counts)
  * Dynamic Market-Wide Valuation Shocks (`src/market_catalysts.py` via TradingView's public scanner)
  * Polymarket Tech/AI Odds Shocks (`src/market_catalysts.py` via public Gamma `/events` API)
  * Optional X API v2 (`X_BEARER_TOKEN`) and retired Reddit OAuth (disabled by default)

Design guarantees:
- Never mixes upstream bot SQLite items into external trend discovery.
- Every collector queries time-bounded, velocity-relevant live endpoints.
- Non-200 HTTP errors are logged explicitly and surfaced in `CollectorStatus` (with secrets redacted).
- Validates URL schemes, instance hosts, GitHub slugs, and AT-URIs before issuing requests.
- Filters automated GitHub CI/nightly/RC tags, Bluesky non-tech art/holiday spam, and non-technical HN hiring threads.
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

from src.http_client import build_http_session
from src.models import CollectorStatus, ExternalSignal, MarketCatalyst
from src.security_utils import (
    is_safe_http_url,
    redact_secrets,
    validate_bluesky_feed_uri,
    validate_github_repo_slug,
    validate_mastodon_instance,
    validate_subreddit_name,
)
from src.time_utils import parse_timestamp_utc

log = logging.getLogger(__name__)

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "ref", "source", "fbclid", "gclid", "mc_cid", "mc_eid",
}

_UNSAFE_URL_SCHEMES = frozenset({"javascript", "data", "vbscript", "file", "blob"})
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

# Single-term domain queries for Algolia HN `search_by_date` (Algolia HN query
# does not support boolean OR syntax, so each query is a concise single term).
# Covers AI hardware/packaging/memory/photonics, AI software/kernels, and frontier deep-tech.
DEFAULT_HN_DOMAIN_QUERIES: tuple[str, ...] = (
    "nvidia",
    "tsmc",
    "semiconductor",
    "photonics",
    "hbm",
    "llm",
    "inference",
    "cuda",
    "quantum",
    "robotics",
    "fusion",
    "biotech",
)

# Flagship open-source AI, kernel, compiler, serving, and quantum infrastructure repos
# tracked for milestone releases (prevents `created:>14d` novelty-only bias).
DEFAULT_GITHUB_CORE_REPOS: tuple[str, ...] = (
    "vllm-project/vllm",
    "sgl-project/sglang",
    "ggml-org/llama.cpp",
    "pytorch/pytorch",
    "triton-lang/triton",
    "NVIDIA/TensorRT-LLM",
    "huggingface/transformers",
    "ollama/ollama",
    "Qiskit/qiskit",
    "tinygrad/tinygrad",
    "jax-ml/jax",
    "ROCm/ROCm",
)

# Public Mastodon tech/ML/systems instances exposing `/api/v1/trends/links` with zero auth
DEFAULT_MASTODON_INSTANCES: tuple[str, ...] = (
    "hachyderm.io",
    "sigmoid.social",
    "fosstodon.org",
)

# Default search terms used to auto-discover live Bluesky public feeds on `public.api.bsky.app`
# when `BLUESKY_PUBLIC_FEEDS` is left blank.
DEFAULT_BLUESKY_FEED_QUERIES: tuple[str, ...] = (
    "ai",
    "tech",
    "science",
)

# Strictly excludes recurring non-technical HN job/hiring meta-threads without banning Show HN.
_HN_HIRING_META_RE = re.compile(
    r"^(?:ask\s+hn\s*[:\-–—]?\s*(?:who\s+is\s+hiring|who\s+wants\s+to\s+be\s+hired|freelancer\??)|.+\bis\s+hiring\s*\()",
    re.IGNORECASE,
)

# Excludes automated CI/nightly/commit-counter/RC tags on GitHub Core Releases
_AUTO_RELEASE_TAG_RE = re.compile(
    r"^(?:"
    r"(?:ciflow|viable|trunk|nightly|canary|snapshot|dev|ci|auto|test)(?:[/._-]|$)"
    r"|[br]\d{4,}$"
    r"|(?:nightly|weekly|daily|build|dev)[._-]?\d{6,8}"
    r"|20\d{2}[._-]?\d{2}[._-]?\d{2}(?:[._-]|$)"
    r")"
    r"|(?:^|[._-])(?:rc|alpha|beta|pre)[._-]?\d+(?:$|[._-])"
    r"|\d+(?:rc|alpha|beta)\d+$",
    re.IGNORECASE,
)

# Identifies routine repackaged quant mirrors on HF Trending Models so low-traction mirrors
# don't crowd out original open-weight model drops (high-traction quants still pass). A model card
# also says itself that it is one (`base_model:quantized:...`); who uploaded it plays no part.
_HF_QUANT_MIRROR_RE = re.compile(r"(?:-|_)(?:gguf|awq|exl2|gptq|mlx)(?:$|[-_])", re.IGNORECASE)
_HF_QUANT_MIRROR_TAG = "base_model:quantized:"

_BSKY_MEDIA_ONLY_HOSTS = frozenset({"bsky.app", "bsky.social", "tenor.com", "giphy.com"})

_TECHMEME_INTERNAL_HOSTS = frozenset(
    {"techmeme.com", "mediagazer.com", "memeorandum.com", "wesmart.com"}
)

# Rolling numeric build tags (e.g. llama.cpp `b13077`): allow only when community reactions
# confirm a notable build rather than ingesting every automated commit tag.
_ROLLING_BUILD_TAG_RE = re.compile(r"^[br]\d{4,}$", re.IGNORECASE)
_BSKY_ANTI_AI_FEED_RE = re.compile(
    r"\b(?:anti[\s-]?ai|no[\s-]?ai|ai[\s-]?free|ban[\s-]?ai)\b",
    re.IGNORECASE,
)
_BSKY_NON_TECH_FEED_RE = re.compile(
    r"\b(?:"
    r"fanart|anime|manga|furry|cosplay|illustration|drawing|sketch|cartoon|comic|comics"
    r"|art\s*share|artist|artists|photography|pets?|cats?|dogs?|meme|memes|humor|funny"
    r"|sports?|nba|nfl|mlb|nhl|soccer|football|gaming|pokemon|vtuber|kpop|music|movies?"
    r"|politics|election|holiday|christmas|xmas|nsfw"
    r")\b",
    re.IGNORECASE,
)
_BSKY_HARD_NOISE_POST_RE = re.compile(
    r"(?:#(?:"
    r"fanart|pokemon|anime|manga|wip|art|artist|artists|illustration|cartoon|comic|comics"
    r"|drawing|doodle|sketch|oc|cosplay|furry|nsfw|humor|funny|meme|memes"
    r"|holiday|holidays|christmas|xmas|merrychristmas|happyholidays|gifts|stockings"
    r"|grickledoodle|lwa_jp|littlewitchacademia|artshare|vtuber|kpop|photography|cat|dog"
    r")\b"
    r"|イラスト|ファンアート)",
    re.IGNORECASE,
)
_BSKY_TECH_HOSTS = frozenset(
    {
        "arxiv.org", "biorxiv.org", "medrxiv.org", "chemrxiv.org", "eprint.iacr.org",
        "openreview.net", "github.com", "huggingface.co", "nature.com", "science.org",
        "cell.com", "thelancet.com", "nejm.org", "ieee.org", "acm.org", "usenix.org",
        "semiengineering.com", "servethehome.com", "semianalysis.com", "techmeme.com",
        "openai.com", "anthropic.com", "deepmind.google", "research.meta.ai", "ai.meta.com",
        "pytorch.org", "rust-lang.org", "blog.rust-lang.org", "nvidia.com", "amd.com",
        "intel.com", "tsmc.com", "asml.com", "vllm.ai",
    }
)
# Tightened tech/science signal matcher: supports C++ and cryptography while avoiding
# everyday non-tech English leaks ("dog training", "chocolate chip", "broke my arm",
# "NBA free agent", "album release", "wrapping paper", "airport security", "pink cloud").
_BSKY_TECH_RE = re.compile(
    r"(?:(?<![a-z0-9_])c\+\+(?![a-z0-9_])"
    r"|\b(?:"
    r"ai|ml|llm|llms|gpt|claude|gemini|deepseek|llama|qwen|mistral|openai|anthropic|deepmind"
    r"|machine\s+learning|deep\s+learning|neural|transformer|diffusion|multimodal|mcp"
    r"|ai\s+agents?|coding\s+agents?|autonomous\s+agents?|agentic"
    r"|inference|pre[\s-]?training|post[\s-]?training|model\s+training|fine[\s-]?tuning"
    r"|quantization|fp4|fp8|int4|kv[\s-]?cache|kernel|roofline|cuda|rocm|triton|vllm|sglang|pytorch|jax|onnx"
    r"|semiconductor|silicon|microchips?|chipmakers?|chiplets?|ai\s+chips?|gpu|gpus|tpu|npu|asic|fpga|cpu|foundry|wafer|lithography|euv|cowos|hbm\d?|dram|photonics|optics"
    r"|nvidia|tsmc|asml|amd|intel|broadcom|micron|arm64|armv9|riscv|risc-v"
    r"|arm\s+(?:cpu|cpus|core|cores|soc|chip|chips|isa|architecture|server|silicon|holdings)"
    r"|software|hardware|systems?|compiler|linux|python|rustlang|rust\s+(?:lang|compiler|crate|cargo|\d+\.\d+)"
    r"|open[\s-]?source|open[\s-]?weight|github|arxiv|preprint|research\s+paper|whitepaper|benchmark|algorithm|cryptograph\w*"
    r"|quantum|qubit|robotics?|humanoid|autonomous|lidar|drone|aerospace|satellite|rocket|spacex|fusion|nuclear|reactor|battery|solar|power\s+grid|energy\s+grid"
    r"|biotech|crispr|gene|genomic|mrna|vaccine|cancer|clinical\s+trial|tumor|protein|drug\s+discovery|fda\s+approv|neuroscience|science|physics|chemistry|engineering|tech|technology"
    r"|smart\s+glasses|cybersecurity|infosec|zero[\s-]?day|cve-\d+|vulnerability|database|postgres|sqlite|browser|cloud\s+(?:computing|infra|infrastructure|gpu|gpus)|aws|gcp|azure|datacenter|data\s+center"
    r")\b)",
    re.IGNORECASE,
)
_TECHMEME_SPONSORED_RE = re.compile(
    r"(?:^\[?sponsored\]?\b|\(sponsored\)\s*$)",
    re.IGNORECASE,
)

_MARKDOWN_NOISE_RE = re.compile(r"[#*`>\[\]]+|https?://\S+")
_MAX_XML_BYTES = 2_000_000


class _AnchorExtractor(HTMLParser):
    """Minimal stdlib HTML anchor & plain-text extractor for RSS descriptions (e.g. Techmeme)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.hrefs.append(v.strip())

    def handle_data(self, data: str) -> None:
        if data:
            self.text_parts.append(data)


def canonicalize_url(url: str) -> str:
    raw = _CTRL_CHARS_RE.sub("", (url or "")).strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    if scheme in _UNSAFE_URL_SCHEMES:
        return ""
    netloc = parsed.netloc.lower()
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[-1]
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    return urlunsplit(
        (
            scheme,
            netloc,
            parsed.path.rstrip("/") or "/",
            urlencode(clean_query),
            "",
        )
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_dt_utc(ts: str | int | float | None, fallback: datetime) -> datetime:
    if ts is None or ts == "":
        return fallback
    parsed = parse_timestamp_utc(ts)
    if parsed is not None:
        return parsed
    return fallback


def _make_signal_id(platform: str, canonical_url: str) -> str:
    return hashlib.sha1(f"{platform}:{canonical_url}".encode("utf-8")).hexdigest()[:16]


def _is_bluesky_tech_feed(display_name: str, description: str) -> bool:
    """Reject anti-AI, fanart, anime, humor, and holiday feeds during auto-discovery."""
    txt = f"{display_name} {description}"
    if _BSKY_ANTI_AI_FEED_RE.search(txt) or _BSKY_NON_TECH_FEED_RE.search(txt):
        return False
    return bool(_BSKY_TECH_RE.search(txt))


def _is_bluesky_tech_signal(title: str, summary: str, url: str) -> bool:
    """Keep tech/AI/science Bluesky signals and trusted research hosts; drop art/holiday spam."""
    host = urlsplit((url or "").strip()).netloc.lower().removeprefix("www.")
    if host in _BSKY_TECH_HOSTS:
        return True
    txt = f"{title} {summary}"
    if _BSKY_HARD_NOISE_POST_RE.search(txt):
        return False
    return bool(_BSKY_TECH_RE.search(txt))


def _is_bsky_media_only_host(host: str) -> bool:
    if not host:
        return True
    return host in _BSKY_MEDIA_ONLY_HOSTS or any(
        host.endswith(f".{h}") for h in _BSKY_MEDIA_ONLY_HOSTS
    )


def _extract_bluesky_post_url(post: dict[str, Any]) -> tuple[str, str]:
    """Return `(canonical_url, embed_title)` for a Bluesky post.

    Prefers an embedded external article/paper/repo URL when present so exact artifact
    linking merges Bluesky posts with HN, HF Papers, GitHub, Mastodon, and Techmeme;
    falls back to a safe `https://bsky.app/profile/{handle}/post/{rkey}` web permalink
    (never emitting raw `at://` URIs that fail HTTP link validation).
    """
    embed = post.get("embed") if isinstance(post.get("embed"), dict) else {}
    ext = embed.get("external") if isinstance(embed.get("external"), dict) else None
    if ext is None and isinstance(embed.get("media"), dict):
        media = embed["media"]
        if isinstance(media.get("external"), dict):
            ext = media["external"]

    if ext is not None:
        ext_uri = canonicalize_url(str(ext.get("uri") or ""))
        if ext_uri and is_safe_http_url(ext_uri):
            host = urlsplit(ext_uri).netloc.lower().removeprefix("www.")
            if not _is_bsky_media_only_host(host):
                ext_title = str(ext.get("title") or "").strip()
                return ext_uri, ext_title

    at_uri = str(post.get("uri") or "").strip()
    author = post.get("author") if isinstance(post.get("author"), dict) else {}
    handle = str(author.get("handle") or "").strip()
    if at_uri.startswith("at://"):
        parts = at_uri[5:].split("/")
        if len(parts) >= 3 and parts[1] == "app.bsky.feed.post" and parts[2]:
            actor = handle or parts[0]
            web_url = canonicalize_url(f"https://bsky.app/profile/{actor}/post/{parts[2]}")
            if web_url and is_safe_http_url(web_url):
                return web_url, ""
    return "", ""


def _parse_hn_hits(
    hits: list[dict],
    seen_urls: set[str],
    now: datetime,
    now_iso: str,
    tag_hint: str = "",
) -> list[ExternalSignal]:
    out: list[ExternalSignal] = []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        if not title or _HN_HIRING_META_RE.match(title):
            continue
        raw_url = str(hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}").strip()
        url = canonicalize_url(raw_url)
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        pub_dt = _parse_dt_utc(hit.get("created_at_i") or hit.get("created_at"), now)
        age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
        points = float(hit.get("points") or 0.0)
        comments = float(hit.get("num_comments") or 0.0)
        tags = [tag_hint] if tag_hint else []
        out.append(
            ExternalSignal(
                signal_id=_make_signal_id("hacker_news", url),
                platform="hacker_news",
                source_name="Hacker News",
                url=url,
                title=title,
                summary=str(hit.get("story_text") or "")[:1000],
                published_at_utc=pub_dt.isoformat(),
                fetched_at_utc=now_iso,
                score=points,
                comments=comments,
                tags=tags,
                age_hours=age_h,
            )
        )
    return out


HN_PAGE_SIZE = 100
HN_MAX_PAGES = 5


def collect_hacker_news(
    session: requests.Session,
    lookback_hours: int = 48,
    min_points: int = 20,
    max_items: int = 60,
    domain_queries: list[str] | None = None,
    domain_min_points: int = 5,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch fresh surging HN stories + domain-targeted niche stories via Algolia `search_by_date`."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff_unix = int((now - timedelta(hours=lookback_hours)).timestamp())

    seen_urls: set[str] = set()
    general_signals: list[ExternalSignal] = []
    domain_signals: list[ExternalSignal] = []
    errors: list[str] = []

    # Results come newest first, so a single page would leave out the older part of the window, where the
    # biggest stories have had time to grow. Read every page, then rank by velocity below.
    try:
        for page in range(HN_MAX_PAGES):
            resp = session.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={
                    "tags": "story",
                    "numericFilters": f"created_at_i>{cutoff_unix},points>={min_points}",
                    "hitsPerPage": HN_PAGE_SIZE,
                    "page": page,
                },
                timeout=15,
            )
            if resp.status_code != 200:
                msg = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:160]}")
                log.warning("HN Algolia collector failed: %s", msg)
                errors.append(msg)
                if not general_signals and resp.status_code in (401, 403, 429):
                    return [], CollectorStatus("hacker_news", True, "error", 0, msg)
                break
            hits = resp.json().get("hits", [])
            general_signals.extend(_parse_hn_hits(hits, seen_urls, now, now_iso))
            if len(hits) < HN_PAGE_SIZE:
                break
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc))
        log.warning("HN Algolia collector exception: %s", safe_exc)
        if not general_signals:
            return [], CollectorStatus("hacker_news", True, "error", 0, safe_exc)
        errors.append(safe_exc)

    # Domain-targeted single-term queries capture emerging vertical stories before frontpage saturation
    clean_queries = [q.strip() for q in (domain_queries or []) if q and q.strip()]
    for term in clean_queries:
        try:
            resp = session.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={
                    "query": term,
                    "tags": "story",
                    "numericFilters": f"created_at_i>{cutoff_unix},points>={domain_min_points}",
                    "hitsPerPage": 50,
                },
                timeout=12,
            )
            if resp.status_code != 200:
                log.warning("HN Algolia domain query '%s' returned HTTP %s", term, resp.status_code)
                if resp.status_code in (401, 403, 429):
                    break
                continue
            domain_signals.extend(
                _parse_hn_hits(resp.json().get("hits", []), seen_urls, now, now_iso, tag_hint=term.lower())
            )
        except Exception as exc:
            log.warning("HN Algolia domain query '%s' exception: %s", term, redact_secrets(exc))

    vel_key = lambda s: (s.score + 2.0 * s.comments) / s.age_hours
    general_signals.sort(key=vel_key, reverse=True)
    domain_signals.sort(key=vel_key, reverse=True)

    # Reserve slots for domain-targeted stories so general HN frontpage items cannot crowd them out
    if domain_signals:
        domain_budget = min(len(domain_signals), max(10, max_items // 2))
        general_budget = max(0, max_items - domain_budget)
        signals = domain_signals[:domain_budget] + general_signals[:general_budget]
        if len(signals) < max_items:
            remaining = max_items - len(signals)
            signals.extend(domain_signals[domain_budget : domain_budget + remaining])
    else:
        signals = general_signals[:max_items]

    signals.sort(key=vel_key, reverse=True)
    signals = signals[:max_items]

    status = "ok" if signals or not errors else "error"
    detail = "; ".join(errors[:2]) if errors else (
        f"general={len(general_signals)}, domain={len(domain_signals)}" if clean_queries else ""
    )
    return signals, CollectorStatus("hacker_news", True, status, len(signals), detail)


def collect_github_velocity(
    session: requests.Session,
    lookback_days: int = 14,
    min_stars: int = 25,
    max_items: int = 30,
    github_token: str = "",
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch recently created high-star GitHub repos across AI systems, silicon, and frontier tech."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    created_after = (now - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    headers = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    # Each query stays strictly within GitHub Search API's 5-operator boolean limit
    queries = (
        f"created:>{created_after} stars:>={min_stars} (llm OR inference OR cuda OR triton OR kernel OR agent)",
        f"created:>{created_after} stars:>={min_stars} (semiconductor OR riscv OR robotics OR quantum OR biotech OR photonics)",
        f"created:>{created_after} stars:>={min_stars} (quantization OR compiler OR vllm OR npu OR humanoid OR crispr)",
    )

    signals: list[ExternalSignal] = []
    seen_urls: set[str] = set()
    errors: list[str] = []

    for q in queries:
        try:
            resp = session.get(
                "https://api.github.com/search/repositories",
                params={
                    "q": q,
                    "sort": "stars",
                    "order": "desc",
                    "per_page": min(30, max(10, max_items // len(queries) + 5)),
                },
                headers=headers,
                timeout=15,
            )
            if resp.status_code != 200:
                msg = redact_secrets(
                    f"HTTP {resp.status_code}: {resp.text[:140]}",
                    extra_secrets=(github_token,),
                )
                log.warning("GitHub collector failed for query '%s': %s", q[:40], msg)
                errors.append(msg)
                continue

            for repo in resp.json().get("items", []):
                raw_url = str(repo.get("html_url") or "").strip()
                url = canonicalize_url(raw_url)
                name = str(repo.get("full_name") or "").strip()
                desc = str(repo.get("description") or "").strip()
                if not url or not name or url in seen_urls:
                    continue
                seen_urls.add(url)
                pub_dt = _parse_dt_utc(repo.get("created_at"), now)
                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                stars = float(repo.get("stargazers_count") or 0.0)
                forks = float(repo.get("forks_count") or 0.0)
                issues = float(repo.get("open_issues_count") or 0.0)
                topics = [str(t) for t in (repo.get("topics") or []) if t]
                lang = str(repo.get("language") or "").strip()
                if lang:
                    topics.append(lang)
                signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("github", url),
                        platform="github",
                        source_name="GitHub Velocity",
                        url=url,
                        title=f"{name}: {desc}"[:220] if desc else name,
                        summary=desc[:1000],
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=stars,
                        comments=issues,
                        shares=forks,
                        tags=topics[:8],
                        age_hours=age_h,
                    )
                )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc), extra_secrets=(github_token,))
            log.warning("GitHub collector exception: %s", safe_exc)
            errors.append(safe_exc)

    signals.sort(key=lambda s: (s.score + 2.0 * s.shares) / s.age_hours, reverse=True)
    signals = signals[:max_items]
    status = "ok" if signals or not errors else "error"
    return signals, CollectorStatus("github", True, status, len(signals), "; ".join(errors[:2]))


def collect_github_core_releases(
    session: requests.Session,
    repos: list[str] | None = None,
    lookback_days: int = 7,
    max_items: int = 25,
    github_token: str = "",
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch recent milestone releases from flagship AI/compute/systems/quantum repos (Layer L1).

    Fixes `created:>14d` novelty-only bias by surfacing major releases on established
    infrastructure (vLLM, SGLang, PyTorch, Triton, TensorRT-LLM, etc.) while filtering
    drafts, prereleases, and automated CI/nightly/commit-counter tags.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(days=max(1, int(lookback_days)))

    raw_repos = list(repos) if repos is not None else list(DEFAULT_GITHUB_CORE_REPOS)
    valid_repos: list[str] = []
    seen_slugs: set[str] = set()
    for raw_r in raw_repos:
        slug = validate_github_repo_slug(raw_r)
        if not slug:
            log.warning("Skipping invalid GitHub repo slug: %r", str(raw_r)[:64])
            continue
        low = slug.lower()
        if low not in seen_slugs:
            seen_slugs.add(low)
            valid_repos.append(slug)

    if not valid_repos:
        return [], CollectorStatus("github_releases", False, "disabled", 0, "No valid repos configured")

    headers = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    signals: list[ExternalSignal] = []
    seen_urls: set[str] = set()
    errors: list[str] = []

    for slug in valid_repos:
        try:
            resp = session.get(
                f"https://api.github.com/repos/{slug}/releases",
                params={"per_page": 20},
                headers=headers,
                timeout=12,
            )
            if resp.status_code in (403, 429):
                msg = redact_secrets(
                    f"HTTP {resp.status_code} rate-limited on {slug}",
                    extra_secrets=(github_token,),
                )
                log.warning("GitHub Core Releases rate-limited: %s", msg)
                errors.append(msg)
                break
            if resp.status_code != 200:
                msg = redact_secrets(
                    f"{slug} HTTP {resp.status_code}: {resp.text[:100]}",
                    extra_secrets=(github_token,),
                )
                log.warning("GitHub Core Releases failed for %s: %s", slug, msg)
                errors.append(msg)
                continue

            payload = resp.json()
            releases = payload if isinstance(payload, list) else []
            repo_short = slug.split("/", 1)[1]

            for rel in releases:
                if not isinstance(rel, dict):
                    continue
                if rel.get("draft") or rel.get("prerelease"):
                    continue
                tag = str(rel.get("tag_name") or "").strip()
                if not tag:
                    continue
                reactions_obj = rel.get("reactions") if isinstance(rel.get("reactions"), dict) else {}
                reactions = float(reactions_obj.get("total_count") or 0.0)
                if _AUTO_RELEASE_TAG_RE.search(tag):
                    # Allow rolling build-number tags (e.g. llama.cpp b13077) only when reactions confirm impact
                    if not (_ROLLING_BUILD_TAG_RE.fullmatch(tag) and reactions >= 5.0):
                        continue
                pub_dt = _parse_dt_utc(rel.get("published_at") or rel.get("created_at"), now)
                if pub_dt < cutoff:
                    continue
                raw_url = str(rel.get("html_url") or f"https://github.com/{slug}/releases/tag/{tag}").strip()
                url = canonicalize_url(raw_url)
                if not url or not is_safe_http_url(url) or url in seen_urls:
                    continue
                seen_urls.add(url)

                rel_name = str(rel.get("name") or tag).strip()
                if repo_short.lower() not in rel_name.lower():
                    title = f"{slug} release {rel_name}"
                else:
                    title = f"{slug}: {rel_name}"
                body_raw = str(rel.get("body") or "")
                body_clean = " ".join(_MARKDOWN_NOISE_RE.sub(" ", body_raw).split())[:800]

                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                score = round(10.0 + reactions * 4.0, 2)

                signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("github_releases", url),
                        platform="github_releases",
                        source_name="GitHub Core Releases",
                        url=url,
                        title=title[:220],
                        summary=body_clean,
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=score,
                        comments=0.0,
                        shares=0.0,
                        tags=[repo_short.lower(), "release", tag.lower()][:6],
                        age_hours=age_h,
                    )
                )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc), extra_secrets=(github_token,))
            log.warning("GitHub Core Releases exception for %s: %s", slug, safe_exc)
            errors.append(safe_exc)

    signals.sort(key=lambda s: s.score / s.age_hours, reverse=True)
    signals = signals[:max_items]
    status = "ok" if signals or not errors else "error"
    return signals, CollectorStatus("github_releases", True, status, len(signals), "; ".join(errors[:2]))


_last_release_check: dict[tuple[str, ...], tuple[datetime, list[ExternalSignal], CollectorStatus]] = {}


def _collect_releases_within_rate_limit(
    session: requests.Session,
    repos: list[str],
    github_token: str,
    **options: int,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Check releases on every scan with a token. Without one, reuse the last answer until the next check fits.

    GitHub allows 60 requests an hour without a token and each repository costs one, so 12 repositories
    on 10-minute scans would be cut off before the hour is over."""
    now = datetime.now(timezone.utc)
    last = _last_release_check.get(tuple(repos))
    if github_token or last is None or now - last[0] >= timedelta(hours=len(repos) / 50):
        signals, status = collect_github_core_releases(session, repos, github_token=github_token, **options)
        if status.status == "ok":
            # The trend detector writes into the signals it gets, so keep copies.
            _last_release_check[tuple(repos)] = (now, [replace(s) for s in signals], status)
        return signals, status
    reused = []
    for sig in last[1]:
        age_h = (now - datetime.fromisoformat(sig.published_at_utc)).total_seconds() / 3600.0
        reused.append(replace(sig, fetched_at_utc=now.isoformat(), age_hours=max(1.0, age_h)))
    return reused, last[2]


def collect_hf_trending_models(
    session: requests.Session,
    max_models: int = 30,
    include_spaces: bool = True,
    max_spaces: int = 12,
    min_trending_score: float = 1.0,
    min_likes: int = 5,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch live trending open-weight models (and optionally Spaces) from Hugging Face Hub API (Layer L1).

    Uses the public unauthenticated `/api/models?sort=trendingScore` JSON endpoint with explicit
    `expand[]` fields so open-weight drops & benchmark demos are captured hours before HN pickup.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    signals: list[ExternalSignal] = []
    seen_urls: set[str] = set()
    errors: list[str] = []

    # 1. Trending Models
    try:
        fetch_limit = min(100, max(20, int(max_models) * 2))
        params: list[tuple[str, str]] = [
            ("sort", "trendingScore"),
            ("direction", "-1"),
            ("limit", str(fetch_limit)),
            ("expand[]", "trendingScore"),
            ("expand[]", "likes"),
            ("expand[]", "downloads"),
            ("expand[]", "tags"),
            ("expand[]", "pipeline_tag"),
            ("expand[]", "library_name"),
            ("expand[]", "lastModified"),
            ("expand[]", "createdAt"),
        ]
        resp = session.get("https://huggingface.co/api/models", params=params, timeout=15)
        if resp.status_code != 200:
            msg = redact_secrets(f"models HTTP {resp.status_code}: {resp.text[:140]}")
            log.warning("HF Trending Models collector failed: %s", msg)
            errors.append(msg)
        else:
            payload = resp.json()
            entries = payload if isinstance(payload, list) else []
            model_signals: list[ExternalSignal] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                repo_id = str(entry.get("id") or entry.get("modelId") or "").strip()
                if not repo_id or "/" not in repo_id:
                    continue
                trending_score = float(entry.get("trendingScore") or 0.0)
                likes = float(entry.get("likes") or 0.0)
                downloads = float(entry.get("downloads") or 0.0)
                if trending_score < min_trending_score or likes < min_likes:
                    continue
                # Suppress low-traction repackaged GGUF/quant mirrors while preserving viral quant waves
                is_quant_mirror = bool(_HF_QUANT_MIRROR_RE.search(repo_id)) or any(
                    str(t).lower().startswith(_HF_QUANT_MIRROR_TAG) for t in (entry.get("tags") or [])
                )
                if is_quant_mirror and (
                    trending_score < max(10.0, min_trending_score * 5.0)
                    or likes < max(40.0, min_likes * 4.0)
                ):
                    continue

                url = canonicalize_url(f"https://huggingface.co/{repo_id}")
                if not url or not is_safe_http_url(url) or url in seen_urls:
                    continue
                seen_urls.add(url)

                pipeline_tag = str(entry.get("pipeline_tag") or "").strip()
                library_name = str(entry.get("library_name") or "").strip()
                raw_tags = [
                    str(t).strip()
                    for t in (entry.get("tags") or [])
                    if isinstance(t, str)
                    and t.strip()
                    and not t.startswith(("region:", "arxiv:", "license:", "base_model:", "dataset:", "doi:"))
                    and len(t.strip()) >= 2
                ]
                tags = list(dict.fromkeys([t for t in (pipeline_tag, library_name) if t] + raw_tags))[:8]
                arxiv_tags = [
                    str(t).split(":", 1)[1].strip()
                    for t in (entry.get("tags") or [])
                    if isinstance(t, str) and t.lower().startswith("arxiv:")
                ]

                # Prefer `createdAt` over `lastModified` so README edits on old high-like repos
                # cannot reset `age_hours` to 1.0 and fabricate massive velocity spikes.
                pub_dt = _parse_dt_utc(entry.get("createdAt") or entry.get("lastModified"), now)
                age_h = min(168.0, max(1.0, (now - pub_dt).total_seconds() / 3600.0))

                task_label = f" ({pipeline_tag})" if pipeline_tag else ""
                title = f"HF Model {repo_id}{task_label}"
                # Keep summary concise and free of repeated numeric/template boilerplate that inflates
                # cross-model cosine similarity across unrelated Hugging Face releases.
                summary_parts = [
                    repo_id,
                    pipeline_tag,
                    library_name,
                    f"arxiv:{arxiv_tags[0]}" if arxiv_tags else "",
                    ", ".join(tags[:6]) if tags else "",
                ]
                summary = " | ".join(p for p in summary_parts if p)[:1000]
                score = round(trending_score * 5.0 + min(25.0, math.log1p(max(0.0, likes)) * 3.0), 2)
                shares = round(min(500.0, math.log1p(max(0.0, downloads)) * 10.0), 2)

                model_signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("hf_trending_models", url),
                        platform="hf_trending_models",
                        source_name="Hugging Face Trending Models",
                        url=url,
                        title=title[:220],
                        summary=summary,
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=score,
                        comments=0.0,
                        shares=shares,
                        tags=tags,
                        age_hours=age_h,
                    )
                )
            model_signals.sort(key=lambda s: (s.score + 1.5 * s.shares) / s.age_hours, reverse=True)
            signals.extend(model_signals[:max_models])
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc))
        log.warning("HF Trending Models collector exception: %s", safe_exc)
        errors.append(safe_exc)

    # 2. Optional Trending Spaces (live demos/benchmarks — separate platform key for clean baselines)
    if include_spaces and max_spaces > 0:
        try:
            sp_params: list[tuple[str, str]] = [
                ("sort", "trendingScore"),
                ("direction", "-1"),
                ("limit", str(min(40, max(10, int(max_spaces) * 2)))),
                ("expand[]", "trendingScore"),
                ("expand[]", "likes"),
                ("expand[]", "tags"),
                ("expand[]", "sdk"),
                ("expand[]", "lastModified"),
                ("expand[]", "createdAt"),
            ]
            resp = session.get("https://huggingface.co/api/spaces", params=sp_params, timeout=15)
            if resp.status_code != 200:
                msg = redact_secrets(f"spaces HTTP {resp.status_code}: {resp.text[:120]}")
                log.warning("HF Trending Spaces failed: %s", msg)
                errors.append(msg)
            else:
                payload = resp.json()
                entries = payload if isinstance(payload, list) else []
                space_signals: list[ExternalSignal] = []
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    repo_id = str(entry.get("id") or "").strip()
                    if not repo_id or "/" not in repo_id:
                        continue
                    trending_score = float(entry.get("trendingScore") or 0.0)
                    likes = float(entry.get("likes") or 0.0)
                    if trending_score < max(2.0, min_trending_score) or likes < max(15.0, min_likes):
                        continue
                    url = canonicalize_url(f"https://huggingface.co/spaces/{repo_id}")
                    if not url or not is_safe_http_url(url) or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    sdk = str(entry.get("sdk") or "").strip()
                    tags = [
                        str(t).strip()
                        for t in (entry.get("tags") or [])
                        if isinstance(t, str) and t.strip() and not t.startswith("region:")
                    ][:8]
                    pub_dt = _parse_dt_utc(entry.get("createdAt") or entry.get("lastModified"), now)
                    age_h = min(168.0, max(1.0, (now - pub_dt).total_seconds() / 3600.0))
                    score = round(trending_score * 5.0 + min(25.0, math.log1p(max(0.0, likes)) * 3.0), 2)
                    sp_summary_parts = [repo_id, sdk, ", ".join(tags[:6]) if tags else ""]
                    space_signals.append(
                        ExternalSignal(
                            signal_id=_make_signal_id("hf_trending_spaces", url),
                            platform="hf_trending_spaces",
                            source_name="Hugging Face Trending Spaces",
                            url=url,
                            title=f"HF Space {repo_id}"[:220],
                            summary=" | ".join(p for p in sp_summary_parts if p)[:1000],
                            published_at_utc=pub_dt.isoformat(),
                            fetched_at_utc=now_iso,
                            score=score,
                            comments=0.0,
                            shares=0.0,
                            tags=tags,
                            age_hours=age_h,
                        )
                    )
                space_signals.sort(key=lambda s: s.score / s.age_hours, reverse=True)
                signals.extend(space_signals[:max_spaces])
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("HF Trending Spaces exception: %s", safe_exc)
            errors.append(safe_exc)

    status = "ok" if signals or not errors else "error"
    return signals, CollectorStatus(
        "hf_trending_models", True, status, len(signals), "; ".join(errors[:2])
    )


def collect_hf_daily_papers(
    session: requests.Session,
    max_items: int = 30,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch live trending AI/systems papers from Hugging Face Daily Papers public API."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    try:
        resp = session.get(
            "https://huggingface.co/api/daily_papers",
            params={"limit": min(60, max(10, max_items))},
            timeout=15,
        )
        if resp.status_code != 200:
            msg = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:160]}")
            log.warning("Hugging Face Daily Papers collector failed: %s", msg)
            return [], CollectorStatus("hf_daily_papers", True, "error", 0, msg)

        payload = resp.json()
        entries = payload if isinstance(payload, list) else []
        signals: list[ExternalSignal] = []

        for entry in entries:
            paper = entry.get("paper") if isinstance(entry.get("paper"), dict) else entry
            paper_id = str(paper.get("id") or "").strip()
            title = str(entry.get("title") or paper.get("title") or "").strip()
            if not title or not paper_id:
                continue
            url = canonicalize_url(f"https://huggingface.co/papers/{paper_id}")
            if not url:
                continue
            pub_dt = _parse_dt_utc(entry.get("publishedAt") or paper.get("publishedAt"), now)
            age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
            upvotes = float(paper.get("upvotes") or entry.get("upvotes") or 0.0)
            comments = float(entry.get("numComments") or paper.get("numComments") or 0.0)
            summary = str(entry.get("summary") or paper.get("summary") or "").strip()
            ai_keywords = [str(k) for k in (paper.get("ai_keywords") or []) if k][:8]
            signals.append(
                ExternalSignal(
                    signal_id=_make_signal_id("hf_daily_papers", url),
                    platform="hf_daily_papers",
                    source_name="Hugging Face Daily Papers",
                    url=url,
                    title=title,
                    summary=summary[:1000],
                    published_at_utc=pub_dt.isoformat(),
                    fetched_at_utc=now_iso,
                    score=upvotes,
                    comments=comments,
                    tags=ai_keywords,
                    age_hours=age_h,
                )
            )

        signals.sort(key=lambda s: (s.score + 2.0 * s.comments) / s.age_hours, reverse=True)
        signals = signals[:max_items]
        return signals, CollectorStatus("hf_daily_papers", True, "ok", len(signals))
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc))
        log.warning("Hugging Face Daily Papers collector exception: %s", safe_exc)
        return [], CollectorStatus("hf_daily_papers", True, "error", 0, safe_exc)


def collect_lobsters(
    session: requests.Session,
    lookback_hours: int = 72,
    max_items: int = 30,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch high-signal engineering discussions from Lobste.rs public JSON endpoint."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=lookback_hours)

    try:
        resp = session.get("https://lobste.rs/hottest.json", timeout=15)
        if resp.status_code != 200:
            msg = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:160]}")
            log.warning("Lobste.rs collector failed: %s", msg)
            return [], CollectorStatus("lobsters", True, "error", 0, msg)

        stories = resp.json() if isinstance(resp.json(), list) else []
        signals: list[ExternalSignal] = []

        for st in stories:
            title = str(st.get("title") or "").strip()
            raw_url = str(st.get("url") or st.get("comments_url") or "").strip()
            url = canonicalize_url(raw_url)
            if not title or not url:
                continue
            pub_dt = _parse_dt_utc(st.get("created_at"), now)
            if pub_dt < cutoff:
                continue
            age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
            score = float(st.get("score") or 0.0)
            comments = float(st.get("comment_count") or 0.0)
            tags = [str(t) for t in (st.get("tags") or []) if t]
            signals.append(
                ExternalSignal(
                    signal_id=_make_signal_id("lobsters", url),
                    platform="lobsters",
                    source_name="Lobste.rs",
                    url=url,
                    title=title,
                    summary=str(st.get("description_plain") or st.get("description") or "")[:1000],
                    published_at_utc=pub_dt.isoformat(),
                    fetched_at_utc=now_iso,
                    score=score,
                    comments=comments,
                    tags=tags[:8],
                    age_hours=age_h,
                )
            )

        signals.sort(key=lambda s: (s.score + 2.0 * s.comments) / s.age_hours, reverse=True)
        signals = signals[:max_items]
        return signals, CollectorStatus("lobsters", True, "ok", len(signals))
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc))
        log.warning("Lobste.rs collector exception: %s", safe_exc)
        return [], CollectorStatus("lobsters", True, "error", 0, safe_exc)


def collect_bluesky_public_feeds(
    session: requests.Session,
    feed_uris: list[str] | None = None,
    discovery_queries: list[str] | None = None,
    lookback_hours: int = 48,
    min_engagement: float = 10.0,
    max_items: int = 30,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Zero-auth Bluesky public AppView collector (`public.api.bsky.app`, Layer L2).

    Reads configured `BLUESKY_PUBLIC_FEEDS` AT-URIs or auto-discovers top public AI/tech/science
    feeds via `app.bsky.unspecced.getPopularFeedGenerators`, then fetches posts via
    `app.bsky.feed.getFeed`. Filters out non-tech art/anime/holiday/humor spam and extracts
    embedded external article/paper/repo URLs so exact artifact linking joins Bluesky with HN,
    HF Papers, GitHub, Mastodon, and Techmeme.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=max(1, int(lookback_hours)))

    resolved_feeds: list[tuple[str, str]] = []
    seen_feed_uris: set[str] = set()
    errors: list[str] = []

    if feed_uris:
        for raw_uri in feed_uris:
            uri = validate_bluesky_feed_uri(raw_uri)
            if not uri:
                log.warning("Skipping invalid Bluesky feed AT-URI: %r", str(raw_uri)[:80])
                continue
            if uri not in seen_feed_uris:
                seen_feed_uris.add(uri)
                resolved_feeds.append((uri, "Bluesky Feed"))
    else:
        queries = [
            q.strip()
            for q in (discovery_queries if discovery_queries is not None else list(DEFAULT_BLUESKY_FEED_QUERIES))
            if q and q.strip()
        ]
        for q in queries:
            try:
                resp = session.get(
                    "https://public.api.bsky.app/xrpc/app.bsky.unspecced.getPopularFeedGenerators",
                    params={"query": q, "limit": 5},
                    timeout=12,
                )
                if resp.status_code != 200:
                    msg = redact_secrets(f"feed discovery '{q}' HTTP {resp.status_code}")
                    log.warning("Bluesky public feed discovery failed: %s", msg)
                    errors.append(msg)
                    if resp.status_code in (403, 429):
                        break
                    continue
                picked = 0
                for fg in resp.json().get("feeds", []):
                    if not isinstance(fg, dict):
                        continue
                    uri = validate_bluesky_feed_uri(fg.get("uri"))
                    if not uri or uri in seen_feed_uris:
                        continue
                    if int(fg.get("likeCount") or 0) < 10:
                        continue
                    disp_raw = str(fg.get("displayName") or f"Bluesky ({q})").strip()
                    fg_desc = str(fg.get("description") or "").strip()
                    if not _is_bluesky_tech_feed(disp_raw, fg_desc):
                        continue
                    seen_feed_uris.add(uri)
                    disp = disp_raw[:60]
                    resolved_feeds.append((uri, disp))
                    picked += 1
                    if picked >= 2 or len(resolved_feeds) >= 5:
                        break
            except Exception as exc:
                safe_exc = redact_secrets(repr(exc))
                log.warning("Bluesky feed discovery '%s' exception: %s", q, safe_exc)
                errors.append(safe_exc)
            if len(resolved_feeds) >= 5:
                break

    if not resolved_feeds:
        status = "error" if errors else "ok"
        return [], CollectorStatus("bluesky_public", True, status, 0, "; ".join(errors[:2]) or "No public feeds resolved")

    signals_by_url: dict[str, ExternalSignal] = {}
    seen_post_uris: set[str] = set()
    for feed_uri, feed_label in resolved_feeds:
        try:
            resp = session.get(
                "https://public.api.bsky.app/xrpc/app.bsky.feed.getFeed",
                params={"feed": feed_uri, "limit": 25},
                timeout=12,
            )
            if resp.status_code != 200:
                msg = redact_secrets(f"getFeed HTTP {resp.status_code}")
                log.warning("Bluesky public getFeed (%s) failed: %s", feed_label, msg)
                errors.append(msg)
                if resp.status_code in (403, 429):
                    break
                continue

            for item in resp.json().get("feed", []):
                post = item.get("post") if isinstance(item, dict) else None
                if not isinstance(post, dict):
                    continue
                post_uri = str(post.get("uri") or "").strip()
                if post_uri:
                    if post_uri in seen_post_uris:
                        continue
                    seen_post_uris.add(post_uri)
                record = post.get("record") if isinstance(post.get("record"), dict) else {}
                text = str(record.get("text") or "").strip()
                if not text:
                    continue
                pub_dt = _parse_dt_utc(record.get("createdAt"), now)
                if pub_dt < cutoff:
                    continue
                likes = float(post.get("likeCount") or 0.0)
                replies = float(post.get("replyCount") or 0.0)
                reposts = float(post.get("repostCount") or 0.0) + float(post.get("quoteCount") or 0.0)
                eng_total = likes + 2.0 * replies + 1.5 * reposts
                if eng_total < min_engagement:
                    continue

                url, ext_title = _extract_bluesky_post_url(post)
                if not url:
                    continue
                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                title = ext_title[:180] if ext_title else " ".join(text.split())[:160]
                summary = " ".join(text.split())[:1000]
                if not _is_bluesky_tech_signal(title, summary, url):
                    continue

                sig = ExternalSignal(
                    signal_id=_make_signal_id("bluesky", url),
                    platform="bluesky",
                    source_name=f"Bluesky ({feed_label})",
                    url=url,
                    title=title,
                    summary=summary,
                    published_at_utc=pub_dt.isoformat(),
                    fetched_at_utc=now_iso,
                    score=likes,
                    comments=replies,
                    shares=reposts,
                    age_hours=age_h,
                )
                prev = signals_by_url.get(url)
                if prev is None:
                    signals_by_url[url] = sig
                else:
                    prev_eng = prev.score + 2.0 * prev.comments + 1.5 * prev.shares
                    sig_eng = sig.score + 2.0 * sig.comments + 1.5 * sig.shares
                    prev.score += sig.score
                    prev.comments += sig.comments
                    prev.shares += sig.shares
                    total_eng = prev_eng + sig_eng
                    if total_eng > 0.0:
                        prev.age_hours = round(
                            (prev.age_hours * prev_eng + sig.age_hours * sig_eng) / total_eng,
                            3,
                        )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Bluesky public getFeed (%s) exception: %s", feed_label, safe_exc)
            errors.append(safe_exc)

    signals = list(signals_by_url.values())
    signals.sort(key=lambda s: (s.score + 2.0 * s.comments + 1.5 * s.shares) / s.age_hours, reverse=True)
    signals = signals[:max_items]
    status = "ok" if signals or not errors else "error"
    detail = f"feeds={len(resolved_feeds)}" if not errors else "; ".join(errors[:2])
    return signals, CollectorStatus("bluesky_public", True, status, len(signals), detail)


def collect_bluesky_authenticated(
    session: requests.Session,
    handle: str,
    app_password: str,
    lookback_hours: int = 48,
    min_engagement: float = 10.0,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Optional authenticated Bluesky keyword-search collector (honestly labeled `bluesky`, never X)."""
    if not handle or not app_password:
        return [], CollectorStatus("bluesky", False, "skipped_no_credentials", 0, "BLUESKY_HANDLE/APP_PASSWORD not set")

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=max(1, int(lookback_hours)))
    since_iso = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    access_jwt = ""

    try:
        auth_resp = session.post(
            "https://bsky.social/xrpc/com.atproto.server.createSession",
            json={"identifier": handle, "password": app_password},
            timeout=15,
        )
        if auth_resp.status_code != 200:
            msg = redact_secrets(
                f"Auth HTTP {auth_resp.status_code}: {auth_resp.text[:140]}",
                extra_secrets=(app_password,),
            )
            log.warning("Bluesky auth failed: %s", msg)
            return [], CollectorStatus("bluesky", True, "error", 0, msg)

        access_jwt = str(auth_resp.json().get("accessJwt") or "")
        if not access_jwt:
            return [], CollectorStatus("bluesky", True, "error", 0, "Missing accessJwt in session response")

        queries = ("TSMC CoWoS", "HBM4 NVIDIA", "vLLM SGLang", "silicon photonics", "quantum qubit", "CRISPR")
        signals: list[ExternalSignal] = []
        seen: set[str] = set()
        headers = {"Authorization": f"Bearer {access_jwt}"}

        for q in queries:
            resp = session.get(
                "https://bsky.social/xrpc/app.bsky.feed.searchPosts",
                params={"q": q, "limit": 10, "sort": "top", "since": since_iso},
                headers=headers,
                timeout=12,
            )
            if resp.status_code != 200:
                log.warning("Bluesky search '%s' returned HTTP %s", q, resp.status_code)
                continue
            for post in resp.json().get("posts", []):
                record = post.get("record") or {}
                text = str(record.get("text") or "").strip()
                url, ext_title = _extract_bluesky_post_url(post)
                if not url or not text or url in seen:
                    continue
                pub_dt = _parse_dt_utc(record.get("createdAt"), now)
                if pub_dt < cutoff:
                    continue
                likes = float(post.get("likeCount") or 0.0)
                replies = float(post.get("replyCount") or 0.0)
                reposts = float(post.get("repostCount") or 0.0) + float(post.get("quoteCount") or 0.0)
                eng_total = likes + 2.0 * replies + 1.5 * reposts
                if eng_total < float(min_engagement):
                    continue
                title = (ext_title or " ".join(text.split()))[:160]
                summary = " ".join(text.split())[:1000]
                if not _is_bluesky_tech_signal(title, summary, url):
                    continue
                seen.add(url)
                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("bluesky", url),
                        platform="bluesky",
                        source_name="Bluesky",
                        url=url,
                        title=title,
                        summary=summary,
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=likes,
                        comments=replies,
                        shares=reposts,
                        age_hours=age_h,
                    )
                )

        return signals, CollectorStatus("bluesky", True, "ok", len(signals))
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc), extra_secrets=(app_password, access_jwt))
        log.warning("Bluesky collector exception: %s", safe_exc)
        return [], CollectorStatus("bluesky", True, "error", 0, safe_exc)


def collect_mastodon_trending_links(
    session: requests.Session,
    instances: list[str] | None = None,
    lookback_hours: int = 72,
    min_accounts: int = 3,
    max_items: int = 30,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch trending external links across curated tech/AI Mastodon instances (zero auth, Layer L2).

    Queries `/api/v1/trends/links` on validated public instances (default: `hachyderm.io`,
    `sigmoid.social`, `fosstodon.org`) and deduplicates federated share counts via `max()` across instances.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=max(1, int(lookback_hours)))

    raw_instances = list(instances) if instances is not None else list(DEFAULT_MASTODON_INSTANCES)
    valid_instances: list[str] = []
    seen_inst: set[str] = set()
    for raw_host in raw_instances:
        host = validate_mastodon_instance(raw_host)
        if not host:
            log.warning("Skipping invalid Mastodon instance hostname: %r", str(raw_host)[:64])
            continue
        if host not in seen_inst:
            seen_inst.add(host)
            valid_instances.append(host)

    if not valid_instances:
        return [], CollectorStatus("mastodon", False, "disabled", 0, "No valid Mastodon instances configured")

    by_url: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for inst in valid_instances:
        try:
            resp = session.get(
                f"https://{inst}/api/v1/trends/links",
                params={"limit": 20},
                timeout=12,
            )
            if resp.status_code != 200:
                msg = redact_secrets(f"{inst} HTTP {resp.status_code}")
                log.warning("Mastodon trends/links failed for %s: %s", inst, msg)
                errors.append(msg)
                continue

            payload = resp.json()
            cards = payload if isinstance(payload, list) else []
            for card in cards:
                if not isinstance(card, dict):
                    continue
                url = canonicalize_url(str(card.get("url") or ""))
                title = str(card.get("title") or "").strip()
                if not url or not title or not is_safe_http_url(url):
                    continue

                history = card.get("history") if isinstance(card.get("history"), list) else []
                recent_accounts = 0.0
                recent_uses = 0.0
                latest_day_dt: datetime | None = None
                for h_entry in history[:2]:
                    if not isinstance(h_entry, dict):
                        continue
                    try:
                        recent_accounts += float(h_entry.get("accounts") or 0)
                        recent_uses += float(h_entry.get("uses") or 0)
                    except (TypeError, ValueError):
                        pass
                    day_dt = parse_timestamp_utc(h_entry.get("day"))
                    if day_dt is not None and (latest_day_dt is None or day_dt > latest_day_dt):
                        latest_day_dt = day_dt

                pub_dt = _parse_dt_utc(card.get("published_at"), latest_day_dt or now)
                used_day_bucket = latest_day_dt is not None and (
                    not card.get("published_at") or pub_dt < cutoff
                )
                eff_dt = latest_day_dt if used_day_bucket and latest_day_dt is not None else pub_dt
                if eff_dt < cutoff:
                    continue

                desc = str(card.get("description") or "").strip()
                provider = str(card.get("provider_name") or "").strip()
                rec = by_url.get(url)
                if rec is None:
                    by_url[url] = {
                        "url": url,
                        "title": title,
                        "summary": desc[:1000],
                        "provider": provider,
                        "accounts": recent_accounts,
                        "uses": recent_uses,
                        "instances": {inst},
                        "pub_dt": eff_dt,
                        "used_day_bucket": used_day_bucket,
                    }
                else:
                    # Mastodon instances federate statuses; take max() instead of summing overlapping counts.
                    rec["accounts"] = max(rec["accounts"], recent_accounts)
                    rec["uses"] = max(rec["uses"], recent_uses)
                    rec["instances"].add(inst)
                    if eff_dt > rec["pub_dt"]:
                        rec["pub_dt"] = eff_dt
                        rec["used_day_bucket"] = used_day_bucket
                    if len(desc) > len(rec["summary"]):
                        rec["summary"] = desc[:1000]
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc))
            log.warning("Mastodon collector exception for %s: %s", inst, safe_exc)
            errors.append(safe_exc)

    signals: list[ExternalSignal] = []
    for rec in by_url.values():
        if rec["accounts"] < float(min_accounts):
            continue
        min_age = 12.0 if rec.get("used_day_bucket") else 1.0
        age_h = max(min_age, (now - rec["pub_dt"]).total_seconds() / 3600.0)
        inst_list = sorted(rec["instances"])
        tags = [t.lower() for t in [rec["provider"]] + inst_list if t][:6]
        signals.append(
            ExternalSignal(
                signal_id=_make_signal_id("mastodon", rec["url"]),
                platform="mastodon",
                source_name=f"Mastodon ({', '.join(inst_list)})",
                url=rec["url"],
                title=rec["title"][:220],
                summary=rec["summary"],
                published_at_utc=rec["pub_dt"].isoformat(),
                fetched_at_utc=now_iso,
                score=round(float(rec["accounts"]), 2),
                comments=0.0,
                shares=round(float(rec["uses"]), 2),
                tags=tags,
                age_hours=age_h,
            )
        )

    signals.sort(key=lambda s: (s.score + 1.5 * s.shares) / s.age_hours, reverse=True)
    signals = signals[:max_items]
    status = "ok" if signals or not errors else "error"
    return signals, CollectorStatus("mastodon", True, status, len(signals), "; ".join(errors[:2]))


def collect_techmeme_clusters(
    session: requests.Session,
    lookback_hours: int = 48,
    max_items: int = 30,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Fetch live Techmeme frontpage story clusters via public RSS XML (zero auth, Layer L3).

    Techmeme's clustered link count inside each RSS item description is a reliable $0 proxy
    for real-time tech-media & Tech Twitter consensus velocity. Extracts the lead external
    article URL so exact artifact linking joins Techmeme with HN, Bluesky, and Mastodon.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=max(1, int(lookback_hours)))

    try:
        resp = session.get("https://www.techmeme.com/feed.xml", timeout=15)
        if resp.status_code != 200:
            msg = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:140]}")
            log.warning("Techmeme collector failed: %s", msg)
            return [], CollectorStatus("techmeme", True, "error", 0, msg)

        raw_bytes = resp.content or b""
        if len(raw_bytes) > _MAX_XML_BYTES:
            return [], CollectorStatus("techmeme", True, "error", 0, "RSS payload exceeded 2 MB safety cap")
        if b"<!ENTITY" in raw_bytes or b"<!DOCTYPE" in raw_bytes:
            return [], CollectorStatus("techmeme", True, "error", 0, "Rejected XML with DOCTYPE/ENTITY declaration")

        root = ET.fromstring(raw_bytes)
        signals: list[ExternalSignal] = []
        seen_urls: set[str] = set()

        for item in root.findall(".//item"):
            title = html.unescape(str(item.findtext("title") or "")).strip()
            tm_link = canonicalize_url(str(item.findtext("link") or ""))
            if not title or _TECHMEME_SPONSORED_RE.search(title):
                continue

            pub_dt = _parse_dt_utc(item.findtext("pubDate"), now)
            if pub_dt < cutoff:
                continue

            desc_html = str(item.findtext("description") or "")
            parser = _AnchorExtractor()
            parser.feed(desc_html)

            ext_urls: list[str] = []
            seen_ext: set[str] = set()
            for href in parser.hrefs:
                c_url = canonicalize_url(href)
                if not c_url or not is_safe_http_url(c_url) or c_url in seen_ext:
                    continue
                host = urlsplit(c_url).netloc.lower().removeprefix("www.")
                if host in _TECHMEME_INTERNAL_HOSTS:
                    continue
                seen_ext.add(c_url)
                ext_urls.append(c_url)

            lead_url = ext_urls[0] if ext_urls else tm_link
            if not lead_url or not is_safe_http_url(lead_url) or lead_url in seen_urls:
                continue
            seen_urls.add(lead_url)

            discussion_links = max(0, len(ext_urls) - 1)
            plain_summary = " ".join(" ".join(parser.text_parts).split())[:1000]
            age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
            score = round(float(max(1, len(ext_urls))) * 5.0, 2)

            signals.append(
                ExternalSignal(
                    signal_id=_make_signal_id("techmeme", lead_url),
                    platform="techmeme",
                    source_name="Techmeme",
                    url=lead_url,
                    title=title[:220],
                    summary=plain_summary,
                    published_at_utc=pub_dt.isoformat(),
                    fetched_at_utc=now_iso,
                    score=score,
                    comments=0.0,
                    shares=float(discussion_links),
                    tags=["techmeme", "media_cluster"],
                    age_hours=age_h,
                )
            )

        signals.sort(key=lambda s: (s.score + 1.5 * s.shares) / s.age_hours, reverse=True)
        signals = signals[:max_items]
        return signals, CollectorStatus("techmeme", True, "ok", len(signals))
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc))
        log.warning("Techmeme collector exception: %s", safe_exc)
        return [], CollectorStatus("techmeme", True, "error", 0, safe_exc)


def collect_reddit_oauth(
    session: requests.Session,
    client_id: str,
    client_secret: str,
    subreddits: list[str],
    lookback_hours: int = 48,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Legacy optional Reddit OAuth collector (disabled by default; Reddit retired self-service API)."""
    if not client_id or not client_secret:
        return [], CollectorStatus("reddit", False, "skipped_no_credentials", 0, "REDDIT_CLIENT_ID/SECRET not set")

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    cutoff = now - timedelta(hours=lookback_hours)
    access_token = ""

    try:
        token_resp = session.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            timeout=15,
        )
        if token_resp.status_code != 200:
            msg = redact_secrets(
                f"OAuth HTTP {token_resp.status_code}: {token_resp.text[:140]}",
                extra_secrets=(client_secret,),
            )
            log.warning("Reddit OAuth failed: %s", msg)
            return [], CollectorStatus("reddit", True, "error", 0, msg)

        access_token = str(token_resp.json().get("access_token") or "")
        headers = {"Authorization": f"Bearer {access_token}"}
        signals: list[ExternalSignal] = []

        for raw_sub in subreddits:
            sub = validate_subreddit_name(raw_sub)
            if not sub:
                log.warning("Skipping invalid subreddit name: %r", str(raw_sub)[:40])
                continue
            resp = session.get(
                f"https://oauth.reddit.com/r/{sub}/hot",
                params={"limit": 15},
                headers=headers,
                timeout=12,
            )
            if resp.status_code != 200:
                log.warning("Reddit OAuth r/%s returned HTTP %s", sub, resp.status_code)
                continue
            for child in resp.json().get("data", {}).get("children", []):
                post = child.get("data") or {}
                title = str(post.get("title") or "").strip()
                raw_url = str(post.get("url") or f"https://www.reddit.com{post.get('permalink', '')}").strip()
                url = canonicalize_url(raw_url)
                if not title or not url:
                    continue
                pub_dt = _parse_dt_utc(post.get("created_utc"), now)
                if pub_dt < cutoff:
                    continue
                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("reddit", url),
                        platform="reddit",
                        source_name=f"r/{sub}",
                        url=url,
                        title=title,
                        summary=str(post.get("selftext") or "")[:1000],
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=float(post.get("score") or 0.0),
                        comments=float(post.get("num_comments") or 0.0),
                        age_hours=age_h,
                    )
                )
        return signals, CollectorStatus("reddit", True, "ok", len(signals))
    except Exception as exc:
        safe_exc = redact_secrets(repr(exc), extra_secrets=(client_secret, access_token))
        log.warning("Reddit OAuth collector exception: %s", safe_exc)
        return [], CollectorStatus("reddit", True, "error", 0, safe_exc)


def collect_x_api_v2(
    session: requests.Session,
    bearer_token: str,
    queries: list[str],
    lookback_hours: int = 48,
) -> tuple[list[ExternalSignal], CollectorStatus]:
    """Optional official X API v2 Recent Search collector (disabled when X_BEARER_TOKEN is blank)."""
    if not bearer_token:
        return [], CollectorStatus("x_twitter", False, "skipped_no_credentials", 0, "X_BEARER_TOKEN not set")

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    start_time = (now - timedelta(hours=min(168, lookback_hours))).strftime("%Y-%m-%dT%H:%M:%SZ")
    headers = {"Authorization": f"Bearer {bearer_token}"}
    signals: list[ExternalSignal] = []
    seen: set[str] = set()
    errors: list[str] = []

    for q in queries:
        if not q.strip():
            continue
        try:
            resp = session.get(
                "https://api.x.com/2/tweets/search/recent",
                params={
                    "query": f"({q.strip()}) -is:retweet lang:en",
                    "max_results": 20,
                    "start_time": start_time,
                    "tweet.fields": "created_at,public_metrics",
                },
                headers=headers,
                timeout=15,
            )
            if resp.status_code != 200:
                msg = redact_secrets(
                    f"HTTP {resp.status_code}: {resp.text[:140]}",
                    extra_secrets=(bearer_token,),
                )
                log.warning("X API v2 query '%s' failed: %s", q[:40], msg)
                errors.append(msg)
                continue
            for tw in resp.json().get("data", []):
                tid = str(tw.get("id") or "").strip()
                text = str(tw.get("text") or "").strip()
                if not tid or not text or tid in seen:
                    continue
                seen.add(tid)
                url = f"https://x.com/i/web/status/{tid}"
                metrics = tw.get("public_metrics") or {}
                pub_dt = _parse_dt_utc(tw.get("created_at"), now)
                age_h = max(1.0, (now - pub_dt).total_seconds() / 3600.0)
                signals.append(
                    ExternalSignal(
                        signal_id=_make_signal_id("x_twitter", url),
                        platform="x_twitter",
                        source_name="X (API v2)",
                        url=url,
                        title=text[:160],
                        summary=text[:1000],
                        published_at_utc=pub_dt.isoformat(),
                        fetched_at_utc=now_iso,
                        score=float(metrics.get("like_count") or 0.0),
                        comments=float(metrics.get("reply_count") or 0.0),
                        shares=float(metrics.get("retweet_count") or 0.0) + float(metrics.get("quote_count") or 0.0),
                        age_hours=age_h,
                    )
                )
        except Exception as exc:
            safe_exc = redact_secrets(repr(exc), extra_secrets=(bearer_token,))
            log.warning("X API v2 exception: %s", safe_exc)
            errors.append(safe_exc)

    status = "ok" if signals or not errors else "error"
    return signals, CollectorStatus("x_twitter", True, status, len(signals), "; ".join(errors[:2]))


def collect_all_external_signals(
    lookback_hours: int = 48,
    session: requests.Session | None = None,
    catalysts_out: list[MarketCatalyst] | None = None,
) -> tuple[list[ExternalSignal], list[CollectorStatus]]:
    """Run all enabled external trend collectors (L1/L2/L3) and return deduplicated signals + status.

    When `catalysts_out` is provided, appends structured L3 `MarketCatalyst` objects collected
    during the same HTTP pass so Track 2A reverse entity retrieval needs zero extra API calls.
    """
    http = session or build_http_session()
    all_signals: list[ExternalSignal] = []
    statuses: list[CollectorStatus] = []

    github_token = os.getenv("GITHUB_TOKEN", "").strip()

    # --- Layer L1: Artifact Ignition (HF Trending Models/Spaces, HF Papers, GitHub Velocity & Core Releases) ---
    if _env_bool("ENABLE_HF_TRENDING_MODELS_COLLECTOR", True):
        sigs, st = collect_hf_trending_models(
            session=http,
            max_models=int(os.getenv("HF_TRENDING_MODELS_MAX_ITEMS", "30")),
            include_spaces=_env_bool("ENABLE_HF_TRENDING_SPACES", True),
            max_spaces=int(os.getenv("HF_TRENDING_SPACES_MAX_ITEMS", "12")),
            min_trending_score=float(os.getenv("HF_MIN_TRENDING_SCORE", "1.0")),
            min_likes=int(os.getenv("HF_MIN_MODEL_LIKES", "5")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("hf_trending_models", False, "disabled"))

    if _env_bool("ENABLE_HF_PAPERS_COLLECTOR", True):
        sigs, st = collect_hf_daily_papers(
            session=http,
            max_items=int(os.getenv("HF_PAPERS_MAX_ITEMS", "30")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("hf_daily_papers", False, "disabled"))

    if _env_bool("ENABLE_GITHUB_COLLECTOR", True):
        sigs, st = collect_github_velocity(
            session=http,
            lookback_days=int(os.getenv("GITHUB_LOOKBACK_DAYS", "14")),
            min_stars=int(os.getenv("GITHUB_MIN_STARS", "25")),
            max_items=int(os.getenv("GITHUB_MAX_ITEMS", "30")),
            github_token=github_token,
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("github", False, "disabled"))

    if _env_bool("ENABLE_GITHUB_RELEASES_COLLECTOR", True):
        raw_core_repos = os.getenv("GITHUB_CORE_REPOS")
        core_repos = (
            [r.strip() for r in raw_core_repos.split(",") if r.strip()]
            if raw_core_repos is not None
            else list(DEFAULT_GITHUB_CORE_REPOS)
        )
        sigs, st = _collect_releases_within_rate_limit(
            http,
            core_repos,
            github_token,
            lookback_days=int(os.getenv("GITHUB_RELEASES_LOOKBACK_DAYS", "7")),
            max_items=int(os.getenv("GITHUB_RELEASES_MAX_ITEMS", "25")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("github_releases", False, "disabled"))

    # --- Layer L2: Builder & Curated Social (HN, Lobste.rs, Bluesky Public/Auth, Mastodon) ---
    if _env_bool("ENABLE_HN_COLLECTOR", True):
        raw_hn_domain = os.getenv("HN_DOMAIN_QUERIES")
        if raw_hn_domain is None:
            hn_domain_queries = list(DEFAULT_HN_DOMAIN_QUERIES)
        else:
            hn_domain_queries = [q.strip() for q in raw_hn_domain.split(",") if q.strip()]
        sigs, st = collect_hacker_news(
            session=http,
            lookback_hours=lookback_hours,
            min_points=int(os.getenv("HN_MIN_POINTS", "20")),
            max_items=int(os.getenv("HN_MAX_ITEMS", "60")),
            domain_queries=hn_domain_queries,
            domain_min_points=int(os.getenv("HN_DOMAIN_MIN_POINTS", "5")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("hacker_news", False, "disabled"))

    if _env_bool("ENABLE_LOBSTERS_COLLECTOR", True):
        sigs, st = collect_lobsters(
            session=http,
            lookback_hours=max(lookback_hours, 72),
            max_items=int(os.getenv("LOBSTERS_MAX_ITEMS", "30")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("lobsters", False, "disabled"))

    bsky_min_eng = float(os.getenv("BLUESKY_MIN_ENGAGEMENT", "10.0"))
    if _env_bool("ENABLE_BLUESKY_PUBLIC_COLLECTOR", True):
        raw_bsky_feeds = os.getenv("BLUESKY_PUBLIC_FEEDS", "").strip()
        bsky_feeds = [u.strip() for u in raw_bsky_feeds.split(",") if u.strip()] if raw_bsky_feeds else None
        raw_bsky_q = os.getenv("BLUESKY_FEED_QUERIES")
        bsky_queries = (
            [q.strip() for q in raw_bsky_q.split(",") if q.strip()]
            if raw_bsky_q is not None
            else list(DEFAULT_BLUESKY_FEED_QUERIES)
        )
        sigs, st = collect_bluesky_public_feeds(
            session=http,
            feed_uris=bsky_feeds,
            discovery_queries=bsky_queries,
            lookback_hours=lookback_hours,
            min_engagement=bsky_min_eng,
            max_items=int(os.getenv("BLUESKY_MAX_ITEMS", "30")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("bluesky_public", False, "disabled"))

    bsky_handle = os.getenv("BLUESKY_HANDLE", "").strip()
    bsky_pwd = os.getenv("BLUESKY_APP_PASSWORD", "").strip()
    if bsky_handle and bsky_pwd:
        bsky_sigs, bsky_st = collect_bluesky_authenticated(
            session=http,
            handle=bsky_handle,
            app_password=bsky_pwd,
            lookback_hours=lookback_hours,
            min_engagement=bsky_min_eng,
        )
        all_signals.extend(bsky_sigs)
        statuses.append(bsky_st)

    if _env_bool("ENABLE_MASTODON_COLLECTOR", True):
        raw_masto = os.getenv("MASTODON_INSTANCES")
        masto_instances = (
            [h.strip() for h in raw_masto.split(",") if h.strip()]
            if raw_masto is not None
            else list(DEFAULT_MASTODON_INSTANCES)
        )
        sigs, st = collect_mastodon_trending_links(
            session=http,
            instances=masto_instances,
            lookback_hours=max(lookback_hours, 72),
            min_accounts=int(os.getenv("MASTODON_MIN_ACCOUNTS", "3")),
            max_items=int(os.getenv("MASTODON_MAX_ITEMS", "30")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("mastodon", False, "disabled"))

    # --- Layer L3: Media, Market & Real-Money Shocks (Techmeme, TradingView anomalies, Polymarket) ---
    if _env_bool("ENABLE_TECHMEME_COLLECTOR", True):
        sigs, st = collect_techmeme_clusters(
            session=http,
            lookback_hours=lookback_hours,
            max_items=int(os.getenv("TECHMEME_MAX_ITEMS", "30")),
        )
        all_signals.extend(sigs)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("techmeme", False, "disabled"))

    # Lazy import avoids circular dependency with `src/market_catalysts.py`
    from src.market_catalysts import (
        DEFAULT_MARKET_TICKERS,
        YAHOO_BROWSER_HEADERS,
        YAHOO_BROWSER_USER_AGENT,
        collect_market_ticker_anomalies,
        collect_polymarket_shocks,
    )

    if _env_bool("ENABLE_MARKET_ANOMALY_COLLECTOR", True):
        raw_tickers = os.getenv("MARKET_TICKERS")
        ticker_list = (
            [t.strip() for t in raw_tickers.split(",") if t.strip()]
            if raw_tickers is not None
            else list(DEFAULT_MARKET_TICKERS)
        )
        if session is not None:
            market_http = session
        else:
            market_http = build_http_session(
                total_retries=1,
                backoff_factor=0.5,
                user_agent=YAHOO_BROWSER_USER_AGENT,
                retry_on_429=False,
            )
            market_http.headers.update(YAHOO_BROWSER_HEADERS)
        sigs, cats, st = collect_market_ticker_anomalies(
            session=market_http,
            tickers=ticker_list,
            min_pct_move=float(os.getenv("MARKET_MIN_PCT_MOVE", "3.5")),
            min_return_z=float(os.getenv("MARKET_MIN_RETURN_Z", "1.8")),
            min_rel_volume=float(os.getenv("MARKET_MIN_REL_VOLUME", "1.6")),
            max_bar_age_hours=float(os.getenv("MARKET_MAX_BAR_AGE_HOURS", "36.0")),
            max_items=int(os.getenv("MARKET_MAX_ITEMS", "12")),
        )
        all_signals.extend(sigs)
        if catalysts_out is not None:
            catalysts_out.extend(cats)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("market_anomaly", False, "disabled"))

    if _env_bool("ENABLE_POLYMARKET_COLLECTOR", True):
        sigs, cats, st = collect_polymarket_shocks(
            session=http,
            min_prob_shift=float(os.getenv("POLYMARKET_MIN_PROB_SHIFT", "0.08")),
            min_volume_24h=float(os.getenv("POLYMARKET_MIN_VOLUME_24H", "15000")),
            max_items=int(os.getenv("POLYMARKET_MAX_ITEMS", "12")),
        )
        all_signals.extend(sigs)
        if catalysts_out is not None:
            catalysts_out.extend(cats)
        statuses.append(st)
    else:
        statuses.append(CollectorStatus("polymarket", False, "disabled"))

    # Reddit self-service API retired: opt-in only via ENABLE_REDDIT_COLLECTOR=true
    if _env_bool("ENABLE_REDDIT_COLLECTOR", False):
        subs = [
            s.strip()
            for s in os.getenv(
                "REDDIT_SUBREDDITS",
                "semiconductors,hardware,LocalLLaMA,MachineLearning,biotech,robotics,QuantumComputing",
            ).split(",")
            if s.strip()
        ]
        reddit_sigs, reddit_st = collect_reddit_oauth(
            session=http,
            client_id=os.getenv("REDDIT_CLIENT_ID", "").strip(),
            client_secret=os.getenv("REDDIT_CLIENT_SECRET", "").strip(),
            subreddits=subs,
            lookback_hours=lookback_hours,
        )
        all_signals.extend(reddit_sigs)
        statuses.append(reddit_st)
    else:
        statuses.append(CollectorStatus("reddit", False, "disabled", 0, "Retired by default"))

    x_token = os.getenv("X_BEARER_TOKEN", "").strip()
    if x_token:
        x_queries = [q.strip() for q in os.getenv("X_SEARCH_QUERIES", "").split(",") if q.strip()]
        x_sigs, x_st = collect_x_api_v2(
            session=http,
            bearer_token=x_token,
            queries=x_queries,
            lookback_hours=lookback_hours,
        )
        all_signals.extend(x_sigs)
        statuses.append(x_st)
    else:
        statuses.append(CollectorStatus("x_twitter", False, "skipped_no_credentials", 0, "X_BEARER_TOKEN not set"))

    # Deduplicate exact (platform, url) pairs
    deduped: list[ExternalSignal] = []
    seen_ids: set[str] = set()
    for sig in all_signals:
        if sig.signal_id not in seen_ids:
            seen_ids.add(sig.signal_id)
            deduped.append(sig)

    return deduped, statuses
