"""Robust UTC timestamp parsing and fail-closed freshness guards for upstream bot DBs.

Upstream RSS/web/arXiv bots store timestamps in heterogeneous formats:
- ISO-8601 (`2026-12-03T18:25:52Z`, `+00:00`, fractional seconds)
- RFC 2822 / RSS `pubDate` (`Mon, 14 Oct 2024 12:00:00 GMT`, `+0000`, `EST`)
- Scraped web strings (`October 14, 2024`, `14 Oct 2024`, `2024/10/14`)
- Numeric Unix timestamps (seconds or milliseconds)

Additionally, web scrapers or re-indexed feeds sometimes stamp `published_at` with
a recent date even when the article URL itself encodes an older publication date
(e.g., `/2024/03/old-article`, `arxiv.org/abs/2305.12345`, `nature.com/articles/s41586-024-...`,
`digitimes.com/news/a20261202...`, or `techmeme.com/261202/p13`).
"""

from __future__ import annotations

import calendar
import email.utils
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

PLACEHOLDER_TIMESTAMPS = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "-", "tbd"}
)

MAX_TIMESTAMP_STR_LEN = 128
FUTURE_TIMESTAMP_SKEW_HOURS = 2.0

_TZ_OFFSETS_MINUTES: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "EST": -300,
    "EDT": -240,
    "CST": -360,
    "CDT": -300,
    "MST": -420,
    "MDT": -360,
    "PST": -480,
    "PDT": -420,
    "CET": 60,
    "CEST": 120,
    "BST": 60,
    "IST": 330,
    "SGT": 480,
    "HKT": 480,
    "JST": 540,
}

_NUMERIC_TS_RE = re.compile(r"^\d{10}(?:\.\d+)?$|^\d{13}$")
_ORDINAL_DAY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
_TRAILING_TZ_RE = re.compile(
    r"\s+(" + "|".join(_TZ_OFFSETS_MINUTES.keys()) + r")$",
    re.IGNORECASE,
)

_URL_YMD_RE = re.compile(
    r"/(20\d{2})/(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])(?:/|$|[._-])"
)
_URL_YM_RE = re.compile(r"/(20\d{2})/(0[1-9]|1[0-2])(?:/|$)")
_ARXIV_ID_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf|html)/(\d{2})(0[1-9]|1[0-2])\.\d{4,5}",
    re.IGNORECASE,
)
_NATURE_DOI_RE = re.compile(
    r"nature\.com/articles/[sd]\d+-0(\d{2})-\d+",
    re.IGNORECASE,
)
_DIGITIMES_DATE_RE = re.compile(
    r"digitimes\.com/news/[a-z](20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])[a-z0-9]+",
    re.IGNORECASE,
)
_TECHMEME_DATE_RE = re.compile(
    r"techmeme\.com/(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])/p\d+",
    re.IGNORECASE,
)

_COMMON_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d %b %Y",
    "%d %B %Y",
    "%d %b, %Y",
    "%d %B, %Y",
    "%m/%d/%Y",
    "%Y-%m",
    "%b %Y",
    "%B %Y",
)


def is_placeholder_timestamp(raw: str | None) -> bool:
    """Return True when a timestamp field is blank or a known missing-value sentinel."""
    if raw is None:
        return True
    return str(raw).strip().lower() in PLACEHOLDER_TIMESTAMPS


def _finalize_utc(dt: datetime, tz_minutes: int = 0) -> datetime | None:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(minutes=tz_minutes)))
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.year < 1995 or utc_dt.year > 2100:
        return None
    return utc_dt


def parse_timestamp_utc(raw: str | int | float | None) -> datetime | None:
    """Parse heterogeneous ISO-8601, RFC 2822 (RSS), scraped web, or Unix timestamps to UTC."""
    if raw is None:
        return None

    if isinstance(raw, (int, float)):
        val = float(raw)
        if val > 1e12:
            val /= 1000.0
        try:
            return _finalize_utc(datetime.fromtimestamp(val, tz=timezone.utc))
        except (ValueError, OverflowError, OSError):
            return None

    text = str(raw).strip()
    if len(text) > MAX_TIMESTAMP_STR_LEN or is_placeholder_timestamp(text):
        return None

    # 1. Numeric Unix epoch string (seconds or milliseconds)
    if _NUMERIC_TS_RE.match(text):
        val = float(text)
        if val > 1e12:
            val /= 1000.0
        try:
            return _finalize_utc(datetime.fromtimestamp(val, tz=timezone.utc))
        except (ValueError, OverflowError, OSError):
            return None

    # 2. ISO-8601 (supports trailing Z/z, offsets, fractional seconds, space separator)
    iso_cand = text
    if iso_cand.endswith(("Z", "z")):
        iso_cand = iso_cand[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso_cand)
        return _finalize_utc(dt)
    except ValueError:
        pass

    # 3. RFC 2822 / RFC 822 RSS dates (e.g. "Mon, 14 Oct 2024 12:00:00 GMT" or "+0000" or "EST")
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt is not None:
            tz_min = 0
            if dt.tzinfo is None:
                m_tz = _TRAILING_TZ_RE.search(text)
                if m_tz:
                    tz_min = _TZ_OFFSETS_MINUTES.get(m_tz.group(1).upper(), 0)
            return _finalize_utc(dt, tz_minutes=tz_min)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass

    # 4. Scraped human/web date strings (normalize ordinals and trailing timezone abbr)
    tz_min = 0
    cleaned = _ORDINAL_DAY_RE.sub(r"\1", text)
    m_tz = _TRAILING_TZ_RE.search(cleaned)
    if m_tz:
        tz_min = _TZ_OFFSETS_MINUTES.get(m_tz.group(1).upper(), 0)
        cleaned = cleaned[: m_tz.start()].strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")

    for fmt in _COMMON_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return _finalize_utc(dt, tz_minutes=tz_min)
        except ValueError:
            continue

    return None


def _extract_url_date_upper_bound_with_precision(url: str) -> tuple[datetime | None, str]:
    """Return `(upper_bound_utc, precision)` (`day` | `month` | `year`) inferred from a URL."""
    raw = (url or "").strip()
    if not raw or len(raw) > 2048:
        return None, ""

    m_arxiv = _ARXIV_ID_RE.search(raw)
    if m_arxiv:
        year = 2000 + int(m_arxiv.group(1))
        month = int(m_arxiv.group(2))
        if 1995 <= year <= 2100:
            last_day = calendar.monthrange(year, month)[1]
            return datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc), "month"

    m_nature = _NATURE_DOI_RE.search(raw)
    if m_nature:
        year = 2000 + int(m_nature.group(1))
        if 1995 <= year <= 2100:
            return datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc), "year"

    m_digitimes = _DIGITIMES_DATE_RE.search(raw)
    if m_digitimes:
        year, month, day = (
            int(m_digitimes.group(1)),
            int(m_digitimes.group(2)),
            int(m_digitimes.group(3)),
        )
        try:
            return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc), "day"
        except ValueError:
            return None, ""

    m_techmeme = _TECHMEME_DATE_RE.search(raw)
    if m_techmeme:
        year, month, day = (
            2000 + int(m_techmeme.group(1)),
            int(m_techmeme.group(2)),
            int(m_techmeme.group(3)),
        )
        try:
            return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc), "day"
        except ValueError:
            return None, ""

    path = urlsplit(raw).path or ""
    m_ymd = _URL_YMD_RE.search(path)
    if m_ymd:
        year, month, day = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        try:
            return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc), "day"
        except ValueError:
            return None, ""

    m_ym = _URL_YM_RE.search(path)
    if m_ym:
        year, month = int(m_ym.group(1)), int(m_ym.group(2))
        if 1995 <= year <= 2100:
            last_day = calendar.monthrange(year, month)[1]
            return datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc), "month"

    return None, ""


def extract_url_date_upper_bound_utc(url: str) -> datetime | None:
    """Return an upper-bound UTC publication timestamp inferred from canonical date paths,
    arXiv IDs, Nature DOIs, DIGITIMES IDs, or Techmeme URLs."""
    dt, _ = _extract_url_date_upper_bound_with_precision(url)
    return dt


def resolve_item_freshness_utc(
    published_at: str,
    created_at: str = "",
    url: str = "",
    source_type: str = "",
    now_utc: datetime | None = None,
    lookback_hours: int = 72,
    max_future_skew_hours: float = FUTURE_TIMESTAMP_SKEW_HOURS,
) -> tuple[bool, datetime | None, float | None, str]:
    """Strict fail-closed freshness check for Track 2B (default 72h window).

    Guarantees:
    - Parses RFC 2822, ISO-8601, scraped web dates, and Unix epochs.
    - Rejects items whose `published_at` is older than `lookback_hours` EVEN IF
      `created_at` is recent (prevents backfilled/newly-scraped old articles).
    - Rejects future-dated timestamps beyond `max_future_skew_hours` (default 2h)
      so conference announcements or misdated pages (e.g. "March 2027") never
      clamp to `0.0h` old and pass the freshness gate indefinitely.
    - Ages an accepted future stamp (a local time zone read as UTC) from the time the bot stored the item.
    - Fails CLOSED when `published_at` is non-empty and unparseable, or when both
      `published_at` and `created_at` are missing/unparseable.
    - Fails CLOSED for a scraped web page without `published_at`: the bots leave it blank when a page they
      see for the first time shows no date, so `created_at` says nothing about its age.
    - Rejects old scraped web pages or re-dated feed items when the URL itself encodes
      a stale exact-day date (allowing a 12h timezone cushion) or stale month/year ID.
    """
    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max(1, int(lookback_hours)))
    future_cutoff = now + timedelta(hours=max(0.0, float(max_future_skew_hours)))

    pub_placeholder = is_placeholder_timestamp(published_at)
    pub_dt = None if pub_placeholder else parse_timestamp_utc(published_at)
    created_dt = parse_timestamp_utc(created_at)
    is_scraped = (source_type or "").strip().lower() == "scraped_web"

    # Non-empty published_at that could not be parsed: fail closed so stale formats never slip through
    if not pub_placeholder and pub_dt is None:
        return False, None, None, "unparseable_published_at"

    if pub_dt is not None:
        if pub_dt > future_cutoff:
            age_h = (now - pub_dt).total_seconds() / 3600.0
            return False, pub_dt, round(age_h, 2), "future_published_at"
        if pub_dt < cutoff:
            age_h = (now - pub_dt).total_seconds() / 3600.0
            return False, pub_dt, round(age_h, 2), "published_older_than_window"
        effective_dt = min(pub_dt, created_dt) if created_dt and pub_dt > now else pub_dt
    else:
        # published_at was blank/placeholder: allow fallback ONLY to a valid fresh created_at
        if created_dt is None or is_scraped:
            return False, None, None, "missing_timestamp"
        if created_dt > future_cutoff:
            age_h = (now - created_dt).total_seconds() / 3600.0
            return False, created_dt, round(age_h, 2), "future_created_at"
        if created_dt < cutoff:
            age_h = (now - created_dt).total_seconds() / 3600.0
            return False, created_dt, round(age_h, 2), "created_older_than_window"
        effective_dt = created_dt

    # Guard against scraped webpages or re-dated feeds whose canonical URL encodes a stale date
    url_upper_dt, url_precision = _extract_url_date_upper_bound_with_precision(url)
    if url_upper_dt is not None:
        if (
            (is_scraped and url_upper_dt < cutoff)
            or (url_precision == "day" and url_upper_dt < cutoff - timedelta(hours=12))
            or (url_upper_dt < cutoff - timedelta(days=30))
        ):
            age_h = (now - url_upper_dt).total_seconds() / 3600.0
            return False, url_upper_dt, round(age_h, 2), "url_date_stale"

    age_hours = max(0.0, (now - effective_dt).total_seconds() / 3600.0)
    if age_hours > float(lookback_hours):
        return False, effective_dt, round(age_hours, 2), "older_than_window"

    return True, effective_dt, round(age_hours, 2), "ok"
