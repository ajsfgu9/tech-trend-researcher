"""Centralized security utilities: secret redaction, URL/path validation, safe rendering, and atomic I/O."""

from __future__ import annotations

import html
import ipaddress
import logging
import os
import re
import tempfile
from typing import Any, Iterable
from urllib.parse import urlsplit

_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "GITHUB_TOKEN",
    "BLUESKY_APP_PASSWORD",
    "REDDIT_CLIENT_SECRET",
    "X_BEARER_TOKEN",
    "FINNHUB_API_KEY",
)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Telegram Bot API token embedded in URL path
    (re.compile(r"(https?://api\.telegram\.org/bot)[^/\s\"']+(/)" , re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r"(/bot)\d{5,}:[A-Za-z0-9_-]{16,}"), r"\1[REDACTED]"),
    # Sensitive query-string parameters
    (
        re.compile(
            r"([?&](?:key|api_key|apikey|token|access_token|secret|password)=)[^&\s\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    # HTTP Authorization headers (Bearer / Basic)
    (re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE), r"\1 [REDACTED]"),
    # Common provider API key formats
    (re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
)

_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SUBREDDIT_RE = re.compile(r"^[A-Za-z0-9_]{2,24}$")
_CASHTAG_RE = re.compile(r"^\$[A-Z0-9][A-Z0-9._-]{0,9}$")
_TICKER_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.-]{0,9}$")
_DOMAIN_HOST_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)
_GITHUB_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_BLUESKY_FEED_URI_RE = re.compile(
    r"^at://did:[a-z0-9:._-]{4,128}/app\.bsky\.feed\.generator/[A-Za-z0-9._-]{1,128}$"
)
_BLOCKED_INSTANCE_SUFFIXES = (".local", ".internal", ".localhost", ".lan", ".home", ".arpa")


def redact_secrets(text: Any, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub configured credentials, tokens, and secret URL patterns from text before logging/saving."""
    out = str(text or "")
    if not out:
        return ""

    exact_values: list[str] = []
    for val in extra_secrets:
        s = str(val or "").strip()
        if len(s) >= 6:
            exact_values.append(s)
    for env_name in _SENSITIVE_ENV_VARS:
        s = os.getenv(env_name, "").strip()
        if len(s) >= 6:
            exact_values.append(s)

    # Replace longest secret strings first to avoid partial-match artifacts
    for secret in sorted(set(exact_values), key=len, reverse=True):
        if secret in out:
            out = out.replace(secret, "[REDACTED]")

    for pattern, repl in _REDACTION_PATTERNS:
        out = pattern.sub(repl, out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts credentials from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_secrets(rendered)
            record.msg = redacted
            record.args = None
            if record.exc_text:
                record.exc_text = redact_secrets(record.exc_text)
        except Exception:
            pass
        return True


class SecretRedactingFormatter(logging.Formatter):
    """Wraps an existing logging.Formatter to redact secrets in both messages and tracebacks."""

    def __init__(self, inner: logging.Formatter | None = None) -> None:
        super().__init__()
        self._inner = inner or logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(self._inner.format(record))


def install_log_redaction() -> None:
    """Attach secret-redacting filter and formatter wrapper to the root logger and its handlers."""
    root = logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in root.filters):
        root.addFilter(SecretRedactingFilter())
    for handler in root.handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())
        if not isinstance(handler.formatter, SecretRedactingFormatter):
            handler.setFormatter(SecretRedactingFormatter(handler.formatter))


def is_safe_http_url(url: str) -> bool:
    """Return True strictly for well-formed http/https URLs without control chars, whitespace, or userinfo."""
    raw = str(url or "")
    if not raw or raw != raw.strip():
        return False
    if _CTRL_CHARS_RE.search(raw) or any(ch.isspace() for ch in raw):
        return False
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False
    return True


def sanitize_url_for_markdown(url: str) -> str:
    """Validate an http/https URL and percent-encode characters that could break Markdown links."""
    raw = str(url or "").strip()
    if not is_safe_http_url(raw):
        return ""
    return (
        raw.replace("(", "%28")
        .replace(")", "%29")
        .replace("<", "%3C")
        .replace(">", "%3E")
    )


# A tag has no attributes or at least one `name=value`, so `T <Tc and H> Hc` is not mistaken for one.
# Runs in linear time: feed summaries are third-party text and must not be able to stall a cycle.
_HTML_MARKUP_RE = re.compile(
    r"<!--[^<>]*-->|</?[a-z][a-z0-9:-]*(?:\s*/?|\s[^<>=]*=[^<>]*)>", re.IGNORECASE
)


def sanitize_single_line(text: Any, max_len: int | None = None) -> str:
    """Strip control characters and collapse whitespace to a clean single line."""
    cleaned = " ".join(_CTRL_CHARS_RE.sub(" ", str(text or "")).split())
    if max_len is not None and len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


def strip_html(text: Any) -> str:
    """Drop HTML tags and comments and decode entities, but keep prose like `<0.1% at >99%`."""
    return html.unescape(_HTML_MARKUP_RE.sub(" ", str(text or "")))


def escape_markdown_cell(text: Any, max_len: int | None = None) -> str:
    """Sanitize untrusted text for safe inclusion inside a Markdown table cell or link label."""
    cleaned = sanitize_single_line(text, max_len=max_len)
    return (
        cleaned.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("`", "'")
    )


def validate_gemini_model_id(raw_model: str | None, default: str) -> str:
    """Validate a Gemini model identifier so it cannot inject path/query segments into API URLs."""
    candidate = str(raw_model or "").strip().removeprefix("models/")
    if not candidate:
        return default
    if ".." in candidate or not _GEMINI_MODEL_RE.fullmatch(candidate):
        logging.getLogger(__name__).warning(
            "Rejected unsafe Gemini model identifier %r; falling back to default %r.",
            candidate[:64],
            default,
        )
        return default
    return candidate


def validate_subreddit_name(raw_name: str | None) -> str | None:
    """Validate a subreddit name strictly against `[A-Za-z0-9_]{2,24}` to block URL path injection."""
    cleaned = str(raw_name or "").strip().removeprefix("r/").removeprefix("/r/").strip()
    if not cleaned or not _SUBREDDIT_RE.fullmatch(cleaned):
        return None
    return cleaned


def validate_ticker_symbol(raw_symbol: str | None) -> str | None:
    """Validate an equity ticker symbol strictly against `[A-Z0-9][A-Z0-9.-]{0,9}`."""
    cleaned = str(raw_symbol or "").strip().upper().lstrip("$")
    if not cleaned or ".." in cleaned or not _TICKER_SYMBOL_RE.fullmatch(cleaned):
        return None
    return cleaned


def validate_mastodon_instance(raw_host: str | None) -> str | None:
    """Validate a Mastodon instance hostname strictly against safe public domain names (SSRF guard)."""
    cleaned = str(raw_host or "").strip().lower()
    if not cleaned:
        return None
    if cleaned.startswith(("https://", "http://")):
        cleaned = cleaned.split("://", 1)[1]
    cleaned = cleaned.rstrip("/")
    if "/" in cleaned or "@" in cleaned or ":" in cleaned or "?" in cleaned or "#" in cleaned:
        return None
    if len(cleaned) > 253 or not _DOMAIN_HOST_RE.fullmatch(cleaned):
        return None
    if cleaned == "localhost" or any(cleaned.endswith(suf) for suf in _BLOCKED_INSTANCE_SUFFIXES):
        return None
    try:
        ipaddress.ip_address(cleaned)
        return None
    except ValueError:
        pass
    return cleaned


def validate_github_repo_slug(raw_repo: str | None) -> str | None:
    """Validate a GitHub `owner/repo` slug strictly to block path traversal or query injection."""
    cleaned = str(raw_repo or "").strip().strip("/")
    if not cleaned or ".." in cleaned or not _GITHUB_REPO_SLUG_RE.fullmatch(cleaned):
        return None
    owner, repo = cleaned.split("/", 1)
    if owner in {".", ".."} or repo in {".", ".."}:
        return None
    return cleaned


def validate_bluesky_feed_uri(raw_uri: str | None) -> str | None:
    """Validate a Bluesky feed generator AT-URI (`at://did:.../app.bsky.feed.generator/...`)."""
    cleaned = str(raw_uri or "").strip()
    if not cleaned or not _BLUESKY_FEED_URI_RE.fullmatch(cleaned):
        return None
    return cleaned


def is_valid_cashtag(tag: str) -> bool:
    """Validate an X/Twitter cashtag format (`$NVDA`, `$TSM`, etc.)."""
    return bool(_CASHTAG_RE.fullmatch(str(tag or "").strip().upper()))


def parse_strict_bool(value: Any, default: bool = False) -> bool:
    """Parse JSON boolean values safely (avoids Python's `bool('false') == True` pitfall)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no", ""}:
            return False
    return default


def parse_optional_bool(value: Any) -> bool | None:
    """Like `parse_strict_bool`, but `None` when the value is no clear true/false answer."""
    if isinstance(value, str) and not value.strip():
        return None
    parsed = parse_strict_bool(value, default=True)
    return parsed if parsed == parse_strict_bool(value, default=False) else None


def restrict_file_permissions(path: str, mode: int = 0o600) -> None:
    """Apply restrictive POSIX permissions (owner-only by default) on a best-effort basis."""
    if os.name != "posix":
        return
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def atomic_write_text(path: str, content: str, mode: int = 0o600) -> None:
    """Atomically write UTF-8 text via a same-directory temp file with restrictive permissions."""
    abs_target = os.path.abspath(path)
    parent = os.path.dirname(abs_target)
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=".tmp_",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            restrict_file_permissions(tmp_path, mode)
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, abs_target)
        restrict_file_permissions(abs_target, mode)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def check_dotenv_permissions(dotenv_path: str = ".env") -> str | None:
    """Return a warning message if `.env` exists on POSIX and is group- or world-accessible."""
    if os.name != "posix" or not os.path.isfile(dotenv_path):
        return None
    try:
        st_mode = os.stat(dotenv_path).st_mode
    except OSError:
        return None
    if st_mode & 0o077:
        return (
            f"Security warning: '{dotenv_path}' has permissions {oct(st_mode & 0o777)} "
            f"(group/world accessible). Run `chmod 600 {dotenv_path}` to restrict access."
        )
    return None
