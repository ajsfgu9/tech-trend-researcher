"""Reading the live bot databases: in place, without lost or torn rows, and with an honest health report."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import src.autonomous_daemon as daemon
import src.db_bridge as bridge
from src.db_bridge import (
    DatabaseChangedDuringRead,
    MultiDBStateWatcher,
    load_all_bot_databases,
    load_bot_db_items,
    open_readonly_sqlite,
)
from src.models import SourceDBConfig
from src.researcher import _render_dashboard_markdown
from src.state_store import StateStore
from src.time_utils import resolve_item_freshness_utc

NOW = datetime.now(timezone.utc)


def _ago(**kw: float) -> str:
    return (NOW - timedelta(**kw)).isoformat()


def _create(path: Path) -> sqlite3.Connection:
    """A bot database whose writer stays connected, like the running bot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT, title TEXT, source_type TEXT, "
        "published_at TEXT, relevance_score REAL, raw_llm_json TEXT, created_at TEXT)"
    )
    conn.execute("CREATE TABLE bot_state (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    return conn


def _add(conn: sqlite3.Connection, n: int = 1, score: float = 9.0, at: str | None = None) -> None:
    at = at or _ago(hours=1)
    conn.executemany(
        "INSERT INTO items (url, title, source_type, published_at, relevance_score, created_at) "
        "VALUES (?, 'Title', 'rss', ?, ?, ?)",
        [(f"https://example.com/{score}/{at}/{i}", at, score, at) for i in range(n)],
    )
    conn.commit()


def _set_state(conn: sqlite3.Connection, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO bot_state VALUES ('feed_status', ?)", (value,))
    conn.commit()


def _age_file(path: Path, hours: float) -> None:
    ts = (NOW - timedelta(hours=hours)).timestamp()
    os.utime(path, (ts, ts))


@pytest.fixture
def db(tmp_path):
    with closing(_create(tmp_path / "bot" / "bot.db")) as conn:
        yield conn, tmp_path / "bot" / "bot.db"


@pytest.fixture
def read_only_mount(monkeypatch):
    """`mode=ro` needs `-wal` and `-shm`, and cannot create them on a `:ro` mount."""
    real = bridge._connect_in_place

    def connect(abs_path: str, immutable: bool = False) -> sqlite3.Connection:
        if not immutable and not os.path.exists(f"{abs_path}-shm"):
            raise sqlite3.OperationalError("unable to open database file")
        return real(abs_path, immutable)

    monkeypatch.setattr(bridge, "_connect_in_place", connect)


# ------------------------------------------------------------------ opening


def test_running_bot_is_read_in_place_without_a_copy(db, monkeypatch):
    conn, path = db
    _add(conn, 3)
    monkeypatch.setattr(bridge, "_open_snapshot", lambda *a: pytest.fail("copied the whole database"))
    items, status = load_bot_db_items(SourceDBConfig("hw", str(path)))
    assert (len(items), status) == (3, "ok")


def test_cleanly_stopped_bot_is_read_in_place(tmp_path, read_only_mount, monkeypatch):
    with closing(_create(tmp_path / "bot.db")) as conn:
        _add(conn, 2)
    assert not (tmp_path / "bot.db-wal").exists()
    monkeypatch.setattr(bridge, "_open_snapshot", lambda *a: pytest.fail("copied the whole database"))
    items, _ = load_bot_db_items(SourceDBConfig("hw", str(tmp_path / "bot.db")))
    assert len(items) == 2


def test_bot_that_starts_during_an_unlocked_read_makes_it_repeat(tmp_path, read_only_mount):
    path = tmp_path / "bot.db"
    with closing(_create(path)) as conn:
        _add(conn)
    writers = []

    def count(conn: sqlite3.Connection) -> int:
        n = conn.execute("SELECT count(*) FROM items").fetchone()[0]
        if not writers:
            writers.append(sqlite3.connect(path))
            _add(writers[0], at=_ago(minutes=1))
        return n

    assert bridge._read_bot_db(str(path), count) == 2
    writers[0].close()

    with pytest.raises(DatabaseChangedDuringRead), open_readonly_sqlite(str(path)):
        path.write_bytes(path.read_bytes() + b"\0" * 4096)


def test_checkpoint_between_the_two_copies_is_not_taken_for_a_snapshot(db, read_only_mount, monkeypatch):
    conn, path = db
    _add(conn, 50)
    hidden = Path(f"{path}-shm")
    monkeypatch.setattr(bridge.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        bridge, "_connect_in_place", lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("no shm"))
    )
    real_copy, copies = shutil.copyfile, []

    def copy(src: str, dst: str) -> None:
        real_copy(src, dst)
        copies.append(src)
        if len(copies) == 1:  # the bot moves its rows from the WAL into the file that was just copied
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            _add(conn, at=_ago(minutes=1))

    monkeypatch.setattr(bridge.shutil, "copyfile", copy)
    with open_readonly_sqlite(str(path)) as snap:
        assert snap.execute("SELECT count(*) FROM items").fetchone()[0] == 51
        assert snap.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert copies.count(str(path)) == 2 and hidden.exists()


def test_error_in_the_callers_query_arrives_unchanged(db):
    _, path = db
    bodies = 0
    with pytest.raises(sqlite3.OperationalError, match="no such table: nope"):
        with open_readonly_sqlite(str(path)) as conn:
            bodies += 1
            conn.execute("SELECT * FROM nope")
    assert bodies == 1


def test_file_that_is_no_database_is_an_error_for_that_bot_only(db, tmp_path):
    conn, path = db
    _add(conn)
    (tmp_path / "junk.db").write_bytes(b"not a database" * 500)
    items, health = load_all_bot_databases(
        [SourceDBConfig("junk", str(tmp_path / "junk.db")), SourceDBConfig("hw", str(path))]
    )
    assert len(items) == 1 and health["hw"]["status"] == "ok"
    assert health["junk"]["status"].startswith("error:")


# ------------------------------------------------------------------ loading


def test_row_limit_counts_usable_items_only_and_says_when_it_cuts(db):
    conn, path = db
    cfg = SourceDBConfig("hw", str(path))
    _add(conn, 5, at=_ago(days=3))
    _add(conn, 40, score=2.0)
    health: dict = {}
    items, _ = load_bot_db_items(cfg, min_relevance=7.0, max_rows=5, health_out=health)
    assert len(items) == 5 and "truncated_to_hours" not in health

    _add(conn, 1)
    items, status = load_bot_db_items(cfg, min_relevance=7.0, max_rows=5, health_out=health)
    assert (len(items), status) == (5, "ok")
    assert health["truncated_to_hours"] == 72.0 and "row limit reached, only the last 3d" in health["detail"]


def test_loader_stops_at_the_end_of_the_window(db, monkeypatch):
    conn, path = db
    _add(conn, 3000, at=_ago(days=60))
    _add(conn, 1, at=_ago(days=60))  # a late row of the old block, then the window
    _add(conn, 4)
    parsed = []
    real = bridge.parse_timestamp_utc
    monkeypatch.setattr(bridge, "parse_timestamp_utc", lambda raw: parsed.append(raw) or real(raw))
    items, _ = load_bot_db_items(SourceDBConfig("hw", str(path)))
    assert len(items) == 4
    assert len(parsed) < 1000


# ------------------------------------------------------------------ health


def _status(path: Path) -> tuple[str, str, int]:
    items, health = load_all_bot_databases([SourceDBConfig("hw", str(path))])
    return health["hw"]["status"], health["hw"]["detail"], len(items)


def test_silent_bot_is_stale_but_its_items_still_count(db):
    conn, path = db
    _add(conn)
    assert _status(path) == ("ok", "newest item 1h old", 1)

    heartbeat = path.with_name("heartbeat.txt")
    heartbeat.touch()
    for f in (path, Path(f"{path}-wal")):
        _age_file(f, 5)
    assert _status(path)[0] == "ok"

    _age_file(heartbeat, 3)
    status, detail, n = _status(path)
    assert (status, n) == ("stale:3h", 1) and detail.startswith("bot silent for 3h")


def test_bot_that_writes_to_another_file_is_noticed_despite_its_heartbeat(db):
    conn, path = db
    _add(conn)
    path.with_name("heartbeat.txt").touch()
    for f in (path, Path(f"{path}-wal")):
        _age_file(f, 50)
    path.with_name("bot2.db").touch()
    status, detail, _ = _status(path)
    assert status == "stale:2d" and "bot2.db in the same volume is newer" in detail


def test_bots_own_report_is_shown_and_a_broken_one_costs_nothing(db):
    conn, path = db
    _add(conn)
    _set_state(conn, json.dumps({"pending": 42, "llm_down_since": _ago(hours=2), "failing_sources": ["Feed A"]}))
    status, detail, _ = _status(path)
    assert status == "llm_down:2h"
    assert "42 waiting for the LLM" in detail and "failing sources: Feed A" in detail

    for broken in ("", "not json", "[1]", '{"pending": "x", "llm_down_since": 5, "failing_sources": 3}'):
        _set_state(conn, broken)
        assert _status(path) == ("ok", "newest item 1h old", 1)


def test_dashboard_shows_why_a_feed_is_not_ok():
    info = {"status": "stale:3h", "loaded_items": 7, "configured_path": "/data/x.db", "detail": "bot silent | 3h"}
    payload = {
        "generated_at_utc": "now",
        "trigger_reason": "test",
        "llm_chain": "none",
        "output_1_external_trends": [],
        "output_2_database_viral_matches": {"has_viral_db_matches": "NO", "similarity_backend": "", "summary": ""},
        "source_health": {"bot_databases": {"hw": info}},
    }
    row = next(line for line in _render_dashboard_markdown(payload).splitlines() if line.startswith("| Bot DB"))
    assert row == "| Bot DB | `hw` | `stale:3h` | 7 | bot silent \\| 3h · `/data/x.db` |"


# ------------------------------------------------------------------ change detection


def _watcher(tmp_path: Path, path: Path) -> MultiDBStateWatcher:
    return MultiDBStateWatcher([SourceDBConfig("hw", str(path))], StateStore(str(tmp_path / "state.db")))


def test_failed_inspection_is_neither_news_nor_final(db, tmp_path, monkeypatch):
    conn, path = db
    _add(conn)
    watcher = _watcher(tmp_path, path)
    assert watcher.check_and_mark_changed()[0] is True

    _add(conn, at=_ago(minutes=1))
    with monkeypatch.context() as m:
        m.setattr(bridge, "_read_bot_db", lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
        assert watcher.check_and_mark_changed()[0] is False
    assert watcher.check_and_mark_changed()[0] is True  # although the files did not change again


def _run_daemon(monkeypatch, watcher, on_run, on_poll=lambda t: None, minutes=60, **kw) -> list[tuple[float, str]]:
    clock = [0.0]
    runs: list[tuple[float, str]] = []

    class Event:
        def is_set(self) -> bool:
            return clock[0] >= minutes * 60

        def wait(self, timeout: float) -> bool:
            clock[0] += timeout
            on_poll(clock[0])
            return False

    def pipeline(reason: str) -> None:
        runs.append((clock[0] / 60, reason.split(":")[0]))
        on_run(len(runs))

    monkeypatch.setattr(daemon.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(daemon.threading, "Event", Event)
    monkeypatch.setattr(daemon.signal, "signal", lambda *a: None)
    daemon.run_autonomous_daemon(pipeline, watcher, schedule_interval_minutes=10, heartbeat_path="", **kw)
    return runs


def test_rows_that_arrive_all_the_time_share_a_run(db, tmp_path, monkeypatch):
    conn, path = db
    watcher = _watcher(tmp_path, path)
    runs = _run_daemon(
        monkeypatch, watcher, lambda n: None, lambda t: _add(conn, at=_ago(seconds=-t)), db_change_min_gap_minutes=5
    )
    assert [r[1] for r in runs] == ["startup"] + ["db_change"] * 12
    assert min(b[0] - a[0] for a, b in zip(runs, runs[1:])) >= 5


def test_rows_of_a_failed_run_are_offered_again(db, tmp_path, monkeypatch):
    conn, path = db
    _add(conn)
    watcher = _watcher(tmp_path, path)

    def fail_first(n: int) -> None:
        if n == 1:
            raise RuntimeError("LLM and Telegram down")

    runs = _run_daemon(monkeypatch, watcher, fail_first, minutes=12)
    assert runs == [(0.0, "startup"), (5.0, "db_change")]


# ------------------------------------------------------------------ dates


@pytest.mark.parametrize("source_type,fresh", [("scraped_web", False), ("rss", True)])
def test_undated_scraped_page_is_not_taken_for_a_fresh_one(source_type, fresh):
    ok, _, _, reason = resolve_item_freshness_utc("", _ago(hours=1), "https://example.com/blog/a", source_type, NOW)
    assert ok is fresh and reason == ("ok" if fresh else "missing_timestamp")
