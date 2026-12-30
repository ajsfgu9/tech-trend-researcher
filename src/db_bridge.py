"""Read-only multi-database bridge and watermark watcher for the 3 upstream intelligence bots.

Supports:
1. ai-hardware-bot (`hardware_domain`, `ai_revolution_thesis`)
2. frontier-deeptech-bot (`hardware_domain`, `ai_revolution_thesis`)
3. ai-software-stack-quantum-bot (`stack_layer`, `ai_stack_thesis`)

Reads each WAL-mode database in place on its `:ro` Docker mount, also when another container UID
owns it. Only a database whose `-wal` cannot be used in place is copied to a private temporary
snapshot (`0700` dir, `0600` files). Uses RFC-encoded `file://` URIs so special characters
(`?`, `#`, `%`) in paths never bypass SQLite's `?mode=ro` flag.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from src.models import BotDBItem, SourceDBConfig
from src.security_utils import restrict_file_permissions
from src.state_store import StateStore
from src.time_utils import is_placeholder_timestamp, parse_timestamp_utc

log = logging.getLogger(__name__)
_T = TypeVar("_T")

DEFAULT_SOURCE_DB_SPECS = (
    "ai_hardware=/data/ai_hardware_bot/agi_hardware_trends.db,"
    "frontier_deeptech=/data/frontier_deeptech_bot/frontier_deeptech_trends.db,"
    "ai_software_stack=/data/ai_software_stack_quantum_bot/ai_stack_trends.db"
)

_ALLOWED_WATERMARK_TS_COLS = frozenset({"created_at", "published_at", "id"})
DEFAULT_MAX_ROWS_PER_BOT = 2000
# Allow up to 48h future offset at global DB load so naive local UTC+8/+9 timestamps from Asian
# tech feeds are never dropped across Track 2A/Catalyst/2C, while real future conference dates
# (e.g. "March 2027") are still filtered out. Track 2B enforces its own strict 2h freshness guard.
DB_FUTURE_TIMESTAMP_SKEW_HOURS = 48.0
# The bots write heartbeat.txt after every fetch, and their own healthcheck calls 15 silent minutes unhealthy.
DEFAULT_BOT_STALE_MINUTES = 30.0
BOT_HEARTBEAT_FILENAME = "heartbeat.txt"
# `bot_state` row in which a bot reports its fetches, backlog and LLM state (written by its feed_runtime.py).
BOT_FEED_STATUS_KEY = "feed_status"

# Everything the pipeline uses. Leaves out large columns such as `raw_llm_json`.
_ITEM_COLUMNS = (
    "id",
    "url",
    "title",
    "source",
    "source_type",
    "published_at",
    "category",
    "hardware_domain",
    "stack_layer",
    "bottleneck_addressed",
    "specific_tech",
    "relevance_score",
    "why_it_matters",
    "ai_revolution_thesis",
    "ai_stack_thesis",
    "raw_summary",
    "summary",
    "created_at",
)
# Rows are read newest first. This many expired ones in a row mean that only older ones follow.
_EXPIRED_ROWS_BEFORE_STOP = 200
# Files that hold rows the `.db` file does not contain yet.
_JOURNAL_SUFFIXES = ("-wal", "-journal")


def parse_source_db_specs(
    specs_raw: str | None = None,
    legacy_single_path: str | None = None,
) -> list[SourceDBConfig]:
    """Parse SOURCE_DB_SPECS (`name=/path/file.db,...`) with backwards-compatible fallback."""
    raw = (specs_raw or "").strip()
    if not raw and legacy_single_path:
        return [SourceDBConfig(name="ai_hardware", db_path=legacy_single_path.strip())]
    if not raw:
        raw = DEFAULT_SOURCE_DB_SPECS

    configs: list[SourceDBConfig] = []
    seen_names: set[str] = set()
    for entry in raw.split(","):
        segment = entry.strip()
        if not segment:
            continue
        if "=" in segment:
            name, path = segment.split("=", 1)
            name = name.strip()
            path = path.strip()
        else:
            path = segment
            name = os.path.splitext(os.path.basename(path))[0] or "bot_db"

        if not path or name in seen_names:
            continue
        seen_names.add(name)
        configs.append(SourceDBConfig(name=name, db_path=path))
    return configs


def resolve_db_path(db_path: str, auto_detect_single_db: bool = True) -> str | None:
    """Resolve an existing SQLite file path, with optional single-.db auto-detection in the mount dir."""
    if not db_path:
        return None
    if os.path.isfile(db_path):
        return db_path

    parent = os.path.dirname(os.path.abspath(db_path))
    if not os.path.isdir(parent):
        return None

    candidates = sorted(
        os.path.join(parent, fname)
        for fname in os.listdir(parent)
        if fname.endswith(".db") and os.path.isfile(os.path.join(parent, fname))
    )
    if not candidates:
        return None

    if auto_detect_single_db and len(candidates) == 1:
        log.info(
            "Configured DB '%s' not found; auto-detected sole SQLite DB in directory: '%s'.",
            db_path,
            candidates[0],
        )
        return candidates[0]

    log.warning(
        "Configured DB '%s' not found. Available .db files in %s: %s",
        db_path,
        parent,
        ", ".join(os.path.basename(c) for c in candidates),
    )
    return None


class DatabaseChangedDuringRead(sqlite3.OperationalError):
    """The bot wrote to a file that was being read without locks, so the result cannot be trusted."""


def _file_state(path: str) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def _wal_generation(abs_path: str) -> bytes | None:
    """The WAL header, whose salts change when SQLite starts over in the same file."""
    try:
        with open(f"{abs_path}-wal", "rb") as fh:
            return fh.read(32)
    except FileNotFoundError:
        return None


def _connect_in_place(abs_path: str, immutable: bool = False) -> sqlite3.Connection:
    uri = f"{Path(abs_path).as_uri()}?mode=ro" + ("&immutable=1" if immutable else "")
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        # Touch sqlite_master to confirm WAL/SHM access actually works
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _open_snapshot(abs_path: str, tmpdir: str) -> sqlite3.Connection:
    """Copy the database with its journal files and open the copy, unless a checkpoint moved rows meanwhile."""
    restrict_file_permissions(tmpdir, 0o700)
    snap_db = os.path.join(tmpdir, "snapshot.db")
    before = _file_state(abs_path), _wal_generation(abs_path)
    shutil.copyfile(abs_path, snap_db)
    restrict_file_permissions(snap_db, 0o600)
    for suffix in _JOURNAL_SUFFIXES:
        with contextlib.suppress(FileNotFoundError):
            shutil.copyfile(f"{abs_path}{suffix}", f"{snap_db}{suffix}")
            restrict_file_permissions(f"{snap_db}{suffix}", 0o600)
    if (_file_state(abs_path), _wal_generation(abs_path)) != before:
        raise DatabaseChangedDuringRead(f"{abs_path} was checkpointed while it was being copied")

    conn = sqlite3.connect(snap_db, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        # Trigger WAL recovery on the private copy before setting query_only
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        conn.execute("PRAGMA query_only = ON;")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


@contextlib.contextmanager
def open_readonly_sqlite(db_path: str, retries: int = 3) -> Iterator[sqlite3.Connection]:
    """Open a SQLite database strictly read-only, without copying it whenever possible.

    1. In place with `?mode=ro`. This works on a `:ro` mount while the bot runs and after it was
       killed, because its `-wal` and `-shm` files exist then.
    2. After a clean shutdown those files are gone and the `.db` file is complete: read it in place as
       immutable. Raises `DatabaseChangedDuringRead` on exit if the bot wrote to it meanwhile.
    3. Otherwise (a `-wal` without a usable `-shm`) copy both files into a private `0700` directory.
    """
    abs_path = os.path.abspath(db_path)
    if not os.path.isfile(abs_path):
        raise sqlite3.OperationalError(f"SQLite DB path is not a regular file: {abs_path}")

    conn: sqlite3.Connection | None = None
    immutable_state: tuple[int, int, int] | None = None
    tmpdir = ""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            conn = _connect_in_place(abs_path)
            break
        except sqlite3.OperationalError as exc:
            log.debug("Direct RO SQLite open failed for %s (%s).", abs_path, exc)
            last_err = exc
        if not any(os.path.exists(f"{abs_path}{suffix}") for suffix in _JOURNAL_SUFFIXES):
            immutable_state = _file_state(abs_path)
            conn = _connect_in_place(abs_path, immutable=True)
            break
        tmpdir = tempfile.mkdtemp(prefix="ttr_db_snap_")
        try:
            conn = _open_snapshot(abs_path, tmpdir)
            break
        except (sqlite3.DatabaseError, OSError) as exc:
            last_err = exc
            shutil.rmtree(tmpdir, ignore_errors=True)
            tmpdir = ""
        if attempt < retries:
            time.sleep(0.2 * attempt)
    if conn is None:
        raise sqlite3.OperationalError(
            f"Failed to read SQLite DB at {abs_path} after {retries} attempts: {last_err}"
        )

    try:
        yield conn
        if immutable_state is not None and (
            _file_state(abs_path) != immutable_state or os.path.exists(f"{abs_path}-wal")
        ):
            raise DatabaseChangedDuringRead(f"{abs_path} changed while it was being read")
    finally:
        conn.close()
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _read_bot_db(db_path: str, reader: Callable[[sqlite3.Connection], _T], attempts: int = 3) -> _T:
    """Run `reader` on a read-only connection, again if the bot started writing underneath it."""
    for attempt in range(1, attempts + 1):
        try:
            with open_readonly_sqlite(db_path) as conn:
                return reader(conn)
        except DatabaseChangedDuringRead:
            if attempt == attempts:
                raise
            time.sleep(0.2 * attempt)
    raise AssertionError("unreachable")


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {str(r["name"]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _format_age(hours: float) -> str:
    return f"{hours * 60:.0f}m" if hours < 1 else (f"{hours:.0f}h" if hours < 48 else f"{hours / 24:.0f}d")


def _last_written(db_path: str) -> float:
    """Unix time of the last write to a database, 0 if it is gone."""
    states = [_file_state(db_path), _file_state(f"{db_path}-wal")]
    return max((st[2] for st in states if st), default=0) / 1e9


def _newer_sibling_db(db_path: str) -> str:
    """Name of another `.db` in the same volume that was written over an hour later, if there is one."""
    folder, own = os.path.split(os.path.abspath(db_path))
    others = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".db") and f != own]
    newest = max(others, key=_last_written, default="")
    return os.path.basename(newest) if newest and _last_written(newest) > _last_written(db_path) + 3600 else ""


def _parse_feed_status(raw: Any) -> dict[str, Any]:
    """The bot's own report, reduced to what is well formed: a bad report must not cost its items."""
    try:
        status = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(status, dict):
        return {}
    pending, down, failing = (status.get(k) for k in ("pending", "llm_down_since", "failing_sources"))
    return {
        "pending_items": pending if isinstance(pending, int) else 0,
        "llm_down_since": down if isinstance(down, str) else "",
        "failing_sources": [x for x in failing if isinstance(x, str)][:20] if isinstance(failing, list) else [],
    }


def _read_feed_health(conn: sqlite3.Connection, now: datetime) -> dict[str, Any]:
    """What the bot itself knows about its feed: its newest item, its backlog and whether its LLM answers."""
    health: dict[str, Any] = {}
    if "created_at" in _column_names(conn, "items"):
        newest = conn.execute("SELECT created_at FROM items ORDER BY id DESC LIMIT 1").fetchone()
        newest_dt = parse_timestamp_utc(newest["created_at"]) if newest else None
        if newest_dt is not None:
            health["newest_item_age_hours"] = round(max(0.0, (now - newest_dt).total_seconds() / 3600.0), 1)
    if "bot_state" in _table_names(conn):
        row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (BOT_FEED_STATUS_KEY,)).fetchone()
        health.update(_parse_feed_status(row["value"]) if row else {})
    return health


def _judge_feed(health: dict[str, Any], db_path: str, now: datetime, stale_minutes: float) -> str:
    """`ok`, or why a readable database still brings nothing new. Fills `health["detail"]`."""
    notes: list[str] = []
    status = "ok"
    written = _last_written(db_path)
    heartbeat = _last_written(os.path.join(os.path.dirname(os.path.abspath(db_path)), BOT_HEARTBEAT_FILENAME))
    unwritten_h = max(0.0, now.timestamp() - written) / 3600.0
    silent_h = max(0.0, now.timestamp() - max(written, heartbeat)) / 3600.0
    sibling = _newer_sibling_db(db_path) if stale_minutes > 0 else ""
    llm_down = parse_timestamp_utc(health.get("llm_down_since"))
    if sibling:
        status = f"stale:{_format_age(unwritten_h)}"
        notes.append(f"{sibling} in the same volume is newer: check SOURCE_DB_SPECS and the bot's DB_PATH")
    elif stale_minutes > 0 and silent_h * 60.0 > stale_minutes:
        status = f"stale:{_format_age(silent_h)}"
        notes.append(f"bot silent for {_format_age(silent_h)}")
    elif llm_down is not None:
        down = _format_age(max(0.0, (now - llm_down).total_seconds() / 3600.0))
        status = f"llm_down:{down}"
        notes.append(f"bot's LLM has not answered for {down}")
    if "newest_item_age_hours" in health:
        notes.append(f"newest item {_format_age(health['newest_item_age_hours'])} old")
    if health.get("pending_items"):
        notes.append(f"{health['pending_items']} waiting for the LLM")
    if health.get("failing_sources"):
        notes.append(f"failing sources: {', '.join(health['failing_sources'])}")
    if health.get("truncated_to_hours") is not None:
        notes.append(f"row limit reached, only the last {_format_age(health['truncated_to_hours'])} loaded")
    health["detail"] = "; ".join(notes)
    return status


def _load_items(
    conn: sqlite3.Connection,
    config: SourceDBConfig,
    now: datetime,
    lookback_hours: int,
    min_relevance: float,
    max_rows: int,
    health: dict[str, Any],
) -> list[BotDBItem]:
    cutoff = now - timedelta(hours=lookback_hours)
    future_cutoff = now + timedelta(hours=DB_FUTURE_TIMESTAMP_SKEW_HOURS)
    # A stamp from the future can be up to this much later than the row, so such a row expires later.
    expired_before = cutoff - timedelta(hours=DB_FUTURE_TIMESTAMP_SKEW_HOURS)

    available = _column_names(conn, "items")
    columns = ", ".join(c for c in _ITEM_COLUMNS if c in available)
    where = "WHERE relevance_score >= ?" if min_relevance > 0 and "relevance_score" in available else ""
    rows = conn.execute(
        f"SELECT {columns} FROM items {where} ORDER BY id DESC",
        (float(min_relevance),) if where else (),
    )

    items: list[BotDBItem] = []
    expired_in_a_row = 0
    for row in rows:
        d = dict(row)
        raw_pub = str(d.get("published_at") or "").strip()
        raw_created = str(d.get("created_at") or "").strip()
        pub_dt = parse_timestamp_utc(raw_pub)
        created_dt = parse_timestamp_utc(raw_created)

        if created_dt is not None and created_dt < expired_before:
            expired_in_a_row += 1
            if expired_in_a_row >= _EXPIRED_ROWS_BEFORE_STOP:
                break
        else:
            expired_in_a_row = 0

        # Enforce lookback accurately across RFC 2822 RSS dates, ISO-8601, and scraped strings.
        if pub_dt is not None:
            if pub_dt < cutoff or pub_dt > future_cutoff:
                continue
        elif created_dt is not None:
            if created_dt < cutoff:
                continue
        elif not is_placeholder_timestamp(raw_pub):
            # Unparseable published_at with no valid created_at: do not leak stale rows
            continue

        rel = float(d.get("relevance_score") or 0.0)
        if rel < min_relevance:
            continue

        if len(items) >= max_rows:
            oldest = parse_timestamp_utc(items[-1].created_at)
            if oldest is not None:
                health["truncated_to_hours"] = round((now - oldest).total_seconds() / 3600.0, 1)
            log.warning(
                "Bot DB [%s] has more than %d items in the last %dh; older ones are left out (MAX_DB_ROWS_PER_BOT).",
                config.name,
                max_rows,
                lookback_hours,
            )
            break

        item_id = int(d.get("id") or 0)
        domain = str(
            d.get("hardware_domain")
            or d.get("stack_layer")
            or d.get("category")
            or ""
        ).strip()
        thesis = str(
            d.get("ai_revolution_thesis")
            or d.get("ai_stack_thesis")
            or ""
        ).strip()

        items.append(
            BotDBItem(
                bot_name=config.name,
                item_id=item_id,
                composite_id=f"{config.name}:{item_id}",
                url=str(d.get("url") or "").strip(),
                title=str(d.get("title") or "").strip(),
                source=str(d.get("source") or config.name).strip(),
                source_type=str(d.get("source_type") or "").strip(),
                published_at=raw_pub,
                domain=domain,
                bottleneck_addressed=str(d.get("bottleneck_addressed") or "").strip(),
                specific_tech=str(d.get("specific_tech") or "").strip(),
                relevance_score=rel,
                why_it_matters=str(d.get("why_it_matters") or "").strip(),
                thesis=thesis,
                raw_summary=str(d.get("raw_summary") or d.get("summary") or "").strip(),
                created_at=raw_created,
            )
        )
    return items


def load_bot_db_items(
    config: SourceDBConfig,
    lookback_hours: int = 336,
    min_relevance: float = 0.0,
    auto_detect_single_db: bool = True,
    max_rows: int = DEFAULT_MAX_ROWS_PER_BOT,
    stale_minutes: float = DEFAULT_BOT_STALE_MINUTES,
    health_out: dict[str, Any] | None = None,
) -> tuple[list[BotDBItem], str]:
    """Load and schema-normalize classified items from one upstream bot SQLite database.

    The status is `ok`, `missing`, `no_items_table`, `error:<type>`, or for a readable database whose
    bot delivers nothing new `stale:<age>` / `llm_down:<age>`. `health_out` receives the details."""
    health = health_out if health_out is not None else {}
    resolved = resolve_db_path(config.db_path, auto_detect_single_db=auto_detect_single_db)
    if not resolved:
        log.warning("Bot DB [%s] not found at %s; skipping.", config.name, config.db_path)
        return [], "missing"

    now = datetime.now(timezone.utc)

    def read(conn: sqlite3.Connection) -> list[BotDBItem] | None:
        health.clear()
        if "items" not in _table_names(conn):
            return None
        health.update(_read_feed_health(conn, now))
        return _load_items(conn, config, now, lookback_hours, min_relevance, max(1, int(max_rows)), health)

    try:
        items = _read_bot_db(resolved, read)
        if items is None:
            log.warning("Bot DB [%s] at %s has no 'items' table.", config.name, resolved)
            return [], "no_items_table"
        status = _judge_feed(health, resolved, now, stale_minutes)
    except Exception as exc:
        log.error("Failed reading bot DB [%s] at %s: %s", config.name, resolved, exc)
        return [], f"error:{type(exc).__name__}"
    if status != "ok":
        log.warning("Bot DB [%s] is %s (%s).", config.name, status, health["detail"])
    return items, status


def load_all_bot_databases(
    configs: list[SourceDBConfig],
    lookback_hours: int = 336,
    min_relevance: float = 0.0,
    auto_detect_single_db: bool = True,
    max_rows_per_bot: int = DEFAULT_MAX_ROWS_PER_BOT,
    stale_minutes: float = DEFAULT_BOT_STALE_MINUTES,
) -> tuple[list[BotDBItem], dict[str, dict[str, Any]]]:
    """Load items from all configured bot DBs and return items + per-DB health summary."""
    all_items: list[BotDBItem] = []
    db_health: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        health: dict[str, Any] = {}
        items, status = load_bot_db_items(
            config=cfg,
            lookback_hours=lookback_hours,
            min_relevance=min_relevance,
            auto_detect_single_db=auto_detect_single_db,
            max_rows=max_rows_per_bot,
            stale_minutes=stale_minutes,
            health_out=health,
        )
        all_items.extend(items)
        db_health[cfg.name] = {
            **health,
            "status": status,
            "loaded_items": len(items),
            "configured_path": cfg.db_path,
        }

    return all_items, db_health


class MultiDBStateWatcher:
    """Watches all configured upstream bot SQLite databases for new/updated rows.

    Uses lightweight `os.stat()` pre-checks on `.db` and `.db-wal` so idle polls
    incur zero SQLite I/O.
    """

    STATE_KEY = "multi_db_watermark"

    def __init__(
        self,
        db_configs: list[SourceDBConfig],
        state_store: StateStore,
        auto_detect_single_db: bool = True,
    ) -> None:
        self.db_configs = db_configs
        self.state_store = state_store
        self.auto_detect_single_db = auto_detect_single_db
        self._last_stat_fingerprint: str | None = None
        self._last_watermark: str | None = None
        self._last_parts: dict[str, str] = {}
        self._inspection_failed = False

    def _compute_stat_fingerprint(self) -> str:
        parts: list[str] = []
        for cfg in self.db_configs:
            resolved = resolve_db_path(cfg.db_path, auto_detect_single_db=self.auto_detect_single_db)
            if not resolved:
                parts.append(f"{cfg.name}:missing")
                continue
            parts.append(f"{cfg.name}:{_file_state(resolved)}:{_file_state(f'{resolved}-wal')}")
        return "|".join(parts)

    @staticmethod
    def _items_watermark(conn: sqlite3.Connection) -> str | None:
        if "items" not in _table_names(conn):
            return None
        cols = _column_names(conn, "items")
        ts_col = (
            "created_at"
            if "created_at" in cols
            else ("published_at" if "published_at" in cols else "id")
        )
        if ts_col not in _ALLOWED_WATERMARK_TS_COLS:
            ts_col = "id"
        row = conn.execute(
            f"SELECT COALESCE(MAX(id), 0), COUNT(*), COALESCE(MAX({ts_col}), '') FROM items"
        ).fetchone()
        return f"{int(row[0] or 0)}:{int(row[1] or 0)}:{row[2] or ''}"

    def compute_current_watermark(self) -> str | None:
        parts: list[str] = []
        any_found = False
        self._inspection_failed = False

        for cfg in self.db_configs:
            resolved = resolve_db_path(cfg.db_path, auto_detect_single_db=self.auto_detect_single_db)
            if not resolved:
                parts.append(f"{cfg.name}:missing")
                continue
            try:
                mark = _read_bot_db(resolved, self._items_watermark)
            except Exception as exc:
                log.warning("Could not inspect DB [%s] watermark: %s", cfg.name, exc)
                # Neither a failed read nor the recovery after it is news from the bot. Look again next time.
                self._inspection_failed = True
                parts.append(self._last_parts.get(cfg.name, f"{cfg.name}:err"))
                continue
            if mark is None:
                parts.append(f"{cfg.name}:notable")
                continue
            self._last_parts[cfg.name] = f"{cfg.name}:{mark}"
            parts.append(self._last_parts[cfg.name])
            any_found = True

        return "|".join(parts) if any_found else None

    def detect_change(self, force_inspect: bool = False) -> tuple[bool, str | None]:
        """Whether the bots stored rows since the last `mark_processed`. Records nothing."""
        stat_fp = self._compute_stat_fingerprint()
        if force_inspect or self._inspection_failed or stat_fp != self._last_stat_fingerprint:
            self._last_watermark = self.compute_current_watermark()
            self._last_stat_fingerprint = stat_fp
        current = self._last_watermark
        return current is not None and current != self.state_store.get_state(self.STATE_KEY), current

    def mark_processed(self, watermark: str | None) -> None:
        """Remember the rows a successful run has seen."""
        if watermark is not None:
            self.state_store.set_state(self.STATE_KEY, watermark)

    def check_and_mark_changed(self, force_inspect: bool = False) -> tuple[bool, str | None]:
        changed, current = self.detect_change(force_inspect=force_inspect)
        if changed:
            self.mark_processed(current)
        return changed, current
