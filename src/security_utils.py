"""Centralized security utilities: secret redaction, URL/path validation, safe rendering, and atomic I/O."""

from __future__ import annotations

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
)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Telegram Bot API token embedded in URL path
    (re.compile(r"(https?://api\.telegram\.org/bot)[^/\s\"']+(/)", re.IGNORECASE), r"\1[REDACTED]\2"),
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


def sanitize_single_line(text: Any, max_len: int | None = None) -> str:
    """Strip control characters and collapse whitespace to a clean single line."""
    cleaned = " ".join(_CTRL_CHARS_RE.sub(" ", str(text or "")).split())
    if max_len is not None and len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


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
