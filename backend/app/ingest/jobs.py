"""Background job with pollable progress.

A download of ~2,000 symbols takes many minutes, so the request that starts it
returns at once and the screen polls `progress`. Two rules carried over from the
old backend, both learned the hard way:

* "running" is published SYNCHRONOUSLY, before the task exists. The UI polls the
  instant the button is pressed; a first poll that still showed the previous run's
  "finished" state re-enabled the button and made the click look ignored.
* Only one run at a time. A second would double the load on a rate-limited broker
  API for nothing (it would find every bar already stored).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

MAX_FAILURES = 20        # 519 failure strings in a payload polled every second is noise


class JobProgress:
    """Mutable counters plus a bounded failure list; `as_dict` is the polled payload."""

    def __init__(self, unit: str = "symbols"):
        self.unit = unit
        self.running = False
        self.phase = "idle"
        self.total = 0
        self.completed = 0
        self.inserted = 0
        self.failed = 0
        self.current: str | None = None
        self.failures: list[str] = []
        self.error: str | None = None
        self.started_at: str | None = None
        self.finished_at: str | None = None

    def reset(self, phase: str) -> None:
        self.running, self.phase = True, phase
        self.total = self.completed = self.inserted = self.failed = 0
        self.current, self.failures, self.error = None, [], None
        self.started_at, self.finished_at = datetime.now().isoformat(timespec="seconds"), None

    def fail(self, label: str, reason: str) -> None:
        self.failed += 1
        if len(self.failures) < MAX_FAILURES:
            self.failures.append(f"{label}: {reason}")

    def finish(self, phase: str, error: str | None = None) -> None:
        self.running, self.phase, self.error, self.current = False, phase, error, None
        self.finished_at = datetime.now().isoformat(timespec="seconds")

    def as_dict(self) -> dict[str, Any]:
        return {"running": self.running, "phase": self.phase, f"total{self.unit.capitalize()}": self.total,
                f"completed{self.unit.capitalize()}": self.completed, "inserted": self.inserted,
                f"failed{self.unit.capitalize()}": self.failed, "current": self.current,
                "failures": list(self.failures), "error": self.error,
                "startedAt": self.started_at, "finishedAt": self.finished_at}


class Job:
    def __init__(self, name: str, unit: str = "symbols"):
        self.name = name
        self.progress = JobProgress(unit)
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self.progress.running

    def start(self, work: Callable[[JobProgress], Awaitable[None]], phase: str = "Starting...") -> bool:
        """False when a run is already in progress."""
        if self.progress.running:
            return False
        self.progress.reset(phase)          # published before the task is even scheduled

        async def runner() -> None:
            try:
                await work(self.progress)
                if self.progress.running:                    # the work did not set a final state
                    self.progress.finish("done")
            except asyncio.CancelledError:
                self.progress.finish("cancelled", "Stopped: the server is shutting down.")
                raise
            except Exception as error:  # noqa: BLE001 - surfaced in the polled payload; nothing else can carry it
                log.exception("%s failed", self.name)
                self.progress.finish("failed", str(error) or type(error).__name__)

        self._task = asyncio.get_running_loop().create_task(runner(), name=self.name)
        return True

    async def stop(self) -> None:
        task = self._task
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
