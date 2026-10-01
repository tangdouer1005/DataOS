"""Task-selected stop policies and persistent execution-time accounting.

PostTrainBench uses a wall-clock budget (10h / 1 GPU per (base, bench)). Curation-Bench
uses a fixed number of official iterations. Task-output selection follows the
benchmark's endpoint rules; a score target never stops the run.
``criterion_met`` is kept only as a reporting helper ("did the target get hit?"); it does
NOT drive stopping.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

from dataos.core.io import atomic_write_json

from .config import Budget, Criterion


class BudgetExhausted(RuntimeError):
    """The shared task boundary was reached during or before an agent invocation."""


def _best_metric(best: dict | None, metric: str) -> float | None:
    if not best:
        return None
    if metric in (None, "", "score"):
        v = best.get("score")
    else:  # named bench → per-task score on the best experiment (best-effort)
        v = (best.get("per_task") or {}).get(metric)
    return float(v) if isinstance(v, (int, float)) else None


def criterion_met(best: dict | None, c: Criterion) -> bool:
    """True iff the best experiment's score meets the target.

    ``best is None`` (no completed eval yet) → never met."""
    if c is None or c.threshold is None:
        return False
    score = _best_metric(best, c.metric)
    if score is None:
        return False
    return score >= c.threshold if c.direction == "max" else score <= c.threshold


def credited_deadline(*, started_at: float, budget: Budget, queue_credit_s: float = 0.0) -> float:
    """The one deadline the whole run uses (monotonic seconds).

    The budget tracks IDEAL run time, so Slurm queue-wait is exempt — cluster contention is
    not experiment work. Every measured second of scheduler waiting is excluded, as
    specified in paper Appendix B.3.2.

    ONE function because the run previously computed this twice with different rules: the
    loop's stop check subtracted the credit while ``fan_out``'s experiment deadline did not.
    That opened a window — real elapsed past ``started+budget`` but credited elapsed still
    under it — where no experiment could ever launch and the loop would never stop. The run
    then span in place: plan -> fan_out skips -> review an experiment that never ran -> plan.
    77 of the smol3 batch's 153 rounds were such zombies (gsm8k 36, healthbench 28,
    aime2025 12), each burning a leader planning call plus a review and flooding
    ``recent_reviews`` with "The prediction cannot be evaluated".
    """
    if budget.max_wall_clock_s is None:
        return float("inf")
    credit = max(queue_credit_s, 0.0)
    return started_at + budget.max_wall_clock_s + credit


def stop_reason(
    *,
    started_at: float,
    budget: Budget,
    now: float | None = None,
    queue_credit_s: float = 0.0,
    rounds_completed: int = 0,
) -> str | None:
    """Return the selected budget's terminal reason, else ``None``.

    Iteration budgets are checked first and span resumes through the persisted completed-round
    count. Wall-clock budgets share :func:`credited_deadline` with the experiment launcher so
    those two users can never disagree. ``now`` is injectable for tests.
    """
    if budget.max_rounds is not None and rounds_completed >= budget.max_rounds:
        return "budget:iterations"
    if budget.max_wall_clock_s is None:
        return None
    deadline = credited_deadline(
        started_at=started_at, budget=budget, queue_credit_s=queue_credit_s
    )
    now = now if now is not None else time.monotonic()
    return "budget:wall_clock" if now >= deadline else None


class WallClockAccount:
    """Charge running invocations against one immutable task budget across resumes.

    Monotonic clocks measure execution within a process. Durable snapshots contain
    consumed seconds, not a deadline that would also charge paused/session-down time.
    A missing clean close adds at most one heartbeat interval of conservative work
    on recovery; unknown scheduler waiting in that tail is not invented as credit.
    An OS lock prevents concurrent invocations from spending the same balance.
    """

    def __init__(
        self,
        path: Path | str,
        budget: Budget,
        *,
        now: float,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        heartbeat_s: float = 20.0,
    ):
        cap = budget.max_wall_clock_s
        if cap is None or not math.isfinite(cap) or cap <= 0:
            raise ValueError("Wall-clock accounting requires a positive finite budget")
        if heartbeat_s <= 0 or not math.isfinite(heartbeat_s):
            raise ValueError("Heartbeat interval must be positive and finite")
        if not math.isfinite(now):
            raise ValueError("Invocation clock must be finite")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.path.with_suffix(self.path.suffix + ".lock").open("a")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            previous = json.loads(self.path.read_text()) if self.path.exists() else {}
            if previous and previous.get("max_wall_clock_s") != cap:
                raise ValueError(
                    "The task budget changed on resume; use a fresh project for a new budget"
                )
            consumed = previous.get("consumed_s", 0.0)
            if (
                isinstance(consumed, bool)
                or not isinstance(consumed, (int, float))
                or not math.isfinite(consumed)
                or consumed < 0
            ):
                raise ValueError("Persisted budget consumption is invalid")
            recovery = 0.0
            if previous.get("active"):
                last = previous.get("heartbeat_wall_time")
                if (
                    isinstance(last, bool)
                    or not isinstance(last, (int, float))
                    or not math.isfinite(last)
                ):
                    raise ValueError("Persisted budget heartbeat is invalid")
                recovery = min(heartbeat_s, max(0.0, wall_clock() - last))
            self.previous_consumed_s = consumed + recovery
            self.invocation_started = now
            self.started_at = now - self.previous_consumed_s
            self.budget = budget
            self.clock, self.wall_clock = clock, wall_clock
            self.heartbeat_s = heartbeat_s
            self._elapsed = self._credit = 0.0
            self._closed = False
            self._mutex = threading.Lock()
            self._stop = threading.Event()
            self._credit_reader: Callable[[], float] | None = None
            self.state = {
                "max_wall_clock_s": cap,
                "consumed_s": self.previous_consumed_s,
                "recovered_interruption_s": recovery,
                "invocation_wall_start": wall_clock(),
                "active": True,
            }
            self.checkpoint(now=now)
        except Exception:
            self._lock_file.close()
            raise

    def checkpoint(self, *, now: float, queue_credit_s: float | None = None) -> None:
        with self._mutex:
            if self._closed:
                return
            if not math.isfinite(now):
                raise ValueError("Invocation clock must be finite")
            self._elapsed = max(self._elapsed, now - self.invocation_started, 0.0)
            if queue_credit_s is not None:
                if not math.isfinite(queue_credit_s):
                    raise ValueError("Queue credit must be finite")
                self._credit = min(self._elapsed, max(self._credit, queue_credit_s, 0.0))
            self.state.update(
                {
                    "elapsed_s_this_invocation": self._elapsed,
                    "queue_exempt_s_this_invocation": self._credit,
                    "consumed_s": self.previous_consumed_s + self._elapsed - self._credit,
                    "heartbeat_wall_time": self.wall_clock(),
                }
            )
            atomic_write_json(self.path, self.state)

    def start_heartbeat(self, credit_reader: Callable[[], float]) -> None:
        self._credit_reader = credit_reader

        def heartbeat():
            # Scheduler probes can block on SSH. Keep them off the agent watchdog
            # thread and publish newly measured credit throughout a long invocation.
            while True:
                with self._mutex:
                    remaining = self.started_at + self.budget.max_wall_clock_s + self._credit \
                        - self.clock()
                cadence = (
                    min(1.0, self.heartbeat_s) if remaining <= 2 * self.heartbeat_s
                    else self.heartbeat_s
                )
                if self._stop.wait(cadence):
                    return
                try:
                    credit = credit_reader()
                    self.checkpoint(now=self.clock(), queue_credit_s=credit)
                except Exception:
                    logging.getLogger(__name__).exception("Budget heartbeat could not be persisted")

        threading.Thread(target=heartbeat, name="dataos-budget-heartbeat", daemon=True).start()

    def read_deadline(self) -> float:
        """Read the live balance without blocking an agent watchdog on scheduler I/O."""
        with self._mutex:
            if self._closed:
                raise RuntimeError("The shared task budget account is closed")
        self.checkpoint(now=self.clock())
        with self._mutex:
            remaining = self.budget.max_wall_clock_s - self.state["consumed_s"]
        # The native adapter runs on the real monotonic clock even when the
        # accounting clock is injected by a test or a host-specific coordinator.
        return time.monotonic() + remaining

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
        self._stop.set()
        credit = None
        if self._credit_reader:
            try:
                credit = self._credit_reader()
            except Exception:
                logging.getLogger(__name__).exception("Final scheduler credit unavailable")
        self.checkpoint(now=self.clock(), queue_credit_s=credit)
        with self._mutex:
            self._closed = True
            self.state["active"] = False
            try:
                atomic_write_json(self.path, self.state)
            finally:
                self._lock_file.close()
