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
    heartbeat_path: str = "/app/data/heartbeat.txt",
    max_cycles: int | None = None,
    db_change_min_gap_minutes: float = 5.0,
) -> None:
    """Run pipeline on multi-DB changes and fixed time intervals without crashing on transient errors.

    Three bots store rows every few minutes, so rows that arrive within `db_change_min_gap_minutes` of the
    last run wait and share the next one. Otherwise every scan would start as soon as the previous one ends."""
    interval_sec = max(10.0, float(schedule_interval_minutes) * 60.0)
    poll_sec = max(1.0, float(db_watch_poll_seconds))
    change_gap_sec = max(0.0, float(db_change_min_gap_minutes) * 60.0)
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
        "Starting autonomous dual-trigger daemon (time_interval=%dm, db_poll=%ds, db_change_gap=%gm, dbs=%d)",
        schedule_interval_minutes,
        db_watch_poll_seconds,
        db_change_min_gap_minutes,
        len(watcher.db_configs),
    )

    def _run_and_mark(reason: str, watermark: str | None) -> None:
        # Rows count as seen only once a run got through them.
        if _safe_run(reason):
            watcher.mark_processed(watermark)

    _, sig = watcher.detect_change(force_inspect=True)
    _run_and_mark("startup", sig)
    touch_heartbeat(heartbeat_path)
    last_run_ts = time.monotonic()

    cycles = 0
    while not stop_event.is_set() and (max_cycles is None or cycles < max_cycles):
        if stop_event.wait(timeout=poll_sec):
            break
        cycles += 1
        since_last_run = time.monotonic() - last_run_ts

        changed, sig = watcher.detect_change()
        if changed and since_last_run >= min(change_gap_sec, interval_sec):
            log.info("Upstream DB change detected (%s); triggering pipeline.", sig)
            _run_and_mark(f"db_change:{sig}", sig)
            last_run_ts = time.monotonic()
        elif since_last_run >= interval_sec:
            log.info("Scheduled timer fired (interval=%dm).", schedule_interval_minutes)
            _run_and_mark("scheduled_timer", sig)
            last_run_ts = time.monotonic()

        touch_heartbeat(heartbeat_path)

    log.info("Autonomous daemon stopped cleanly.")
