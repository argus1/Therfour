"""Monthly EC2 running-time ledger for the shared runtime host.

Pure interval arithmetic over EC2 state-change events (as delivered by the
``therfour-host-state-ledger`` EventBridge rule). It is an external controller
input: it never touches the host. Every ambiguity fails closed (raises
``LedgerError``) so a start is refused when usage cannot be established.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

MONTHLY_ALLOWANCE_SECONDS = 20 * 3600
SESSION_LIMIT_SECONDS = 2 * 3600
# Matches the lower bound of the controls-stack session limit.
MIN_SESSION_SECONDS = 600
CLOCK_SKEW = timedelta(seconds=120)

RUNNING = "running"
# Billable running time ends when the instance leaves `running`.
ENDED = frozenset({"stopping", "stopped", "shutting-down", "terminated"})
IGNORED = frozenset({"pending"})  # not billed as running time


class LedgerError(Exception):
    """Usage cannot be established; callers must refuse to start the host."""


@dataclass(frozen=True)
class StateEvent:
    time: datetime
    state: str


@dataclass(frozen=True)
class UsageReport:
    month_start: datetime
    used_seconds: float
    carry_in_seconds: float
    running_now: bool
    last_state: str | None

    @property
    def total_seconds(self) -> float:
        return self.used_seconds + self.carry_in_seconds


@dataclass(frozen=True)
class StartDecision:
    allowed: bool
    reason: str
    remaining_seconds: float
    stop_after_seconds: int


def _parse_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise LedgerError(f"event time is not a string: {value!r}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise LedgerError(f"unparseable event time: {value!r}") from exc
    if parsed.tzinfo is None:
        raise LedgerError(f"event time has no timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def month_start(now: datetime) -> datetime:
    now = now.astimezone(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def parse_events(records: Iterable[dict[str, Any]], instance_id: str) -> list[StateEvent]:
    """Parse EventBridge EC2 state-change events for exactly one instance."""
    events: list[StateEvent] = []
    for record in records:
        try:
            detail = record["detail"]
            state = detail["state"]
            record_instance = detail["instance-id"]
            time_value = record["time"]
        except (KeyError, TypeError) as exc:
            raise LedgerError(f"malformed state event: {record!r}") from exc
        if record_instance != instance_id:
            continue
        if state not in ENDED and state != RUNNING and state not in IGNORED:
            raise LedgerError(f"unknown instance state {state!r}")
        events.append(StateEvent(_parse_time(time_value), state))
    return sorted(events, key=lambda event: event.time)


def compute_usage(
    events: list[StateEvent],
    *,
    now: datetime,
    live_state: str,
    carry_in_seconds: float = 0.0,
) -> UsageReport:
    """Sum running time in the current UTC month. Open intervals count up to ``now``.

    Events must cover from before the month start so a running interval that
    crosses the boundary is paired. ``live_state`` (from EC2) must agree with
    the event stream; any disagreement means events were lost.
    """
    now = now.astimezone(timezone.utc)
    start = month_start(now)
    if carry_in_seconds < 0:
        raise LedgerError("carry-in must not be negative")

    used = 0.0
    run_started: datetime | None = None
    last_state: str | None = None
    for event in events:
        if event.time > now + CLOCK_SKEW:
            raise LedgerError(f"event {event.state} is dated in the future")
        if event.state in IGNORED:
            continue
        if event.state == RUNNING:
            if run_started is None:
                run_started = event.time
            last_state = RUNNING
            continue
        # An end state.
        if run_started is None:
            if last_state is None and event.time >= start:
                raise LedgerError(
                    f"{event.state} at {event.time.isoformat()} has no earlier running event; "
                    "usage before it is unknown"
                )
            last_state = event.state  # e.g. `stopped` right after `stopping`
            continue
        used += _overlap(run_started, event.time, start, now)
        run_started = None
        last_state = event.state

    running_now = run_started is not None
    if running_now:
        used += _overlap(run_started, now, start, now)

    if live_state == "running" and not running_now:
        raise LedgerError("EC2 reports running but the event log has no open running interval")
    if live_state in ({"stopped", "stopping", "shutting-down", "terminated", "pending"}) and running_now:
        raise LedgerError(f"EC2 reports {live_state} but the event log shows a running interval")
    if live_state not in ({RUNNING, "pending"} | ENDED):
        raise LedgerError(f"unknown live instance state {live_state!r}")

    return UsageReport(start, used, carry_in_seconds, running_now, last_state)


def _overlap(begin: datetime, end: datetime, window_start: datetime, window_end: datetime) -> float:
    if end < begin:
        raise LedgerError("state events are out of order")
    lo, hi = max(begin, window_start), min(end, window_end)
    return max((hi - lo).total_seconds(), 0.0)


def evaluate_start(
    report: UsageReport,
    *,
    allowance_seconds: float = MONTHLY_ALLOWANCE_SECONDS,
    session_limit_seconds: float = SESSION_LIMIT_SECONDS,
    min_session_seconds: float = MIN_SESSION_SECONDS,
) -> StartDecision:
    """Allow a start only with a usable session; stop at min(session, remaining)."""
    remaining = allowance_seconds - report.total_seconds
    if report.running_now:
        return StartDecision(False, "host is already running", max(remaining, 0.0), 0)
    if remaining < min_session_seconds:
        return StartDecision(
            False,
            f"monthly allowance exhausted ({report.total_seconds / 3600:.2f}h used of "
            f"{allowance_seconds / 3600:.0f}h)",
            max(remaining, 0.0),
            0,
        )
    stop_after = int(min(session_limit_seconds, remaining))
    return StartDecision(True, "within monthly allowance", remaining, stop_after)
