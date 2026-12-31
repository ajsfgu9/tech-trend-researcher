"""Fault-tolerant dual-trigger autonomous daemon with graceful shutdown."""

from __future__ import annotations

import logging
import signal
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from src.db_bridge import MultiDBStateWatcher
from src.security_utils import atomic_write_text

log = logging.getLogger(__name__)


def touch_heartbeat(heartbeat_path: str) -> None:
    if not heartbeat_path:
        return
    try:
        atomic_write_text(
            heartbeat_path,
            datetime.now(timezone.utc).isoformat() + "\n",
            mode=0o600,
        )
    except Exception as exc:
        log.warning("Could not write heartbeat file %s: %s", heartbeat_path, exc)


def run_autonomous_daemon(
    pipeline_callback: Callable[[str], None],
    watcher: MultiDBStateWatcher,
    schedule_interval_minutes: int = 30,
    db_watch_poll_seconds: int = 15,
    db_watch_enabled: bool = True,
    heartbeat_path: str = "/app/data/heartbeat.txt",
    max_cycles: int | None = None,
) -> None:
    """Run pipeline on multi-DB changes and fixed time intervals without crashing on transient errors.

    Clamps each sleep interval to the remaining time until `schedule_interval_minutes` so a
    large `db_watch_poll_seconds` never stretches the scheduled cadence, and supports disabling
    DB-change triggers cleanly via `db_watch_enabled=False`.
    """
    interval_sec = max(10.0, float(schedule_interval_minutes) * 60.0)
    # Without the DB watch, wake up often enough to keep the heartbeat fresh for the 45-minute health check.
    poll_sec = max(1.0, float(db_watch_poll_seconds)) if db_watch_enabled else 600.0
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        log.info("Received signal %s; shutting down daemon gracefully.", signum)
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    def _safe_run(reason: str) -> bool:
        try:
            pipeline_callback(reason)
            return True
        except Exception:
            log.exception("Pipeline run (%s) failed; daemon remains alive for next cycle.", reason)
            return False

    log.info(
        "Starting autonomous dual-trigger daemon (time_interval=%dm, db_watch=%s, db_poll=%ds, dbs=%d)",
        schedule_interval_minutes,
        "on" if db_watch_enabled else "off",
        db_watch_poll_seconds,
        len(watcher.db_configs),
    )

    if db_watch_enabled:
        watcher.check_and_mark_changed(force_inspect=True)
    _safe_run("startup")
    touch_heartbeat(heartbeat_path)
    last_scheduled_ts = time.monotonic()

    cycles = 0
    while not stop_event.is_set() and (max_cycles is None or cycles < max_cycles):
        elapsed = time.monotonic() - last_scheduled_ts
        remaining = max(1.0, interval_sec - elapsed)
        if stop_event.wait(timeout=min(poll_sec, remaining)):
            break
        cycles += 1
        now_mono = time.monotonic()

        if db_watch_enabled:
            changed, sig = watcher.check_and_mark_changed()
            if changed:
                log.info("Upstream DB change detected (%s); triggering pipeline.", sig)
                _safe_run(f"db_change:{sig}")
                last_scheduled_ts = time.monotonic()
                touch_heartbeat(heartbeat_path)
                continue

        if (now_mono - last_scheduled_ts) >= interval_sec:
            log.info("Scheduled timer fired (interval=%dm).", schedule_interval_minutes)
            _safe_run("scheduled_timer")
            last_scheduled_ts = time.monotonic()

        touch_heartbeat(heartbeat_path)

    log.info("Autonomous daemon stopped cleanly.")
