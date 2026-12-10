from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from app.services import usage_ledger as ledger

_SPEC = importlib.util.spec_from_file_location(
    "runtime_ledger", Path(__file__).resolve().parents[1] / "scripts" / "runtime_ledger.py"
)
cli = importlib.util.module_from_spec(_SPEC)
sys.modules["runtime_ledger"] = cli
_SPEC.loader.exec_module(cli)

INSTANCE = "i-0ba0f00b374c999de"
NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
HOUR = 3600


def at(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def ev(state: str, hours_ago: float, instance: str = INSTANCE) -> dict:
    return {"time": at(hours_ago), "detail": {"state": state, "instance-id": instance}}


def usage(records, live_state="stopped", carry=0.0, now=NOW):
    events = ledger.parse_events(records, INSTANCE)
    return ledger.compute_usage(events, now=now, live_state=live_state, carry_in_seconds=carry)


def test_sums_closed_intervals_and_ignores_pending_and_duplicates():
    report = usage([
        ev("pending", 50), ev("running", 49.9), ev("running", 49.8),
        ev("stopping", 48.9), ev("stopped", 48.8),
        ev("pending", 10), ev("running", 9), ev("stopping", 7), ev("stopped", 6.9),
    ])

    assert report.used_seconds == pytest.approx(HOUR * 3.0)
    assert not report.running_now


def test_open_interval_counts_up_to_now():
    report = usage([ev("running", 2.5)], live_state="running")

    assert report.running_now
    assert report.used_seconds == pytest.approx(2.5 * HOUR)


def test_interval_crossing_month_boundary_is_clipped():
    now = datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc)
    records = [
        {"time": "2026-05-31T23:00:00Z", "detail": {"state": "running", "instance-id": INSTANCE}},
        {"time": "2026-06-01T01:00:00Z", "detail": {"state": "stopped", "instance-id": INSTANCE}},
    ]

    assert usage(records, now=now).used_seconds == pytest.approx(HOUR)


def test_carry_in_counts_toward_total():
    report = usage([], carry=2 * HOUR)

    assert report.total_seconds == 2 * HOUR


def test_other_instances_are_ignored():
    assert usage([ev("running", 3, instance="i-0123456789abcdef0")]).used_seconds == 0


def test_stop_before_month_with_no_start_is_ignored_but_in_month_fails_closed():
    assert usage([{"time": "2026-05-30T01:00:00Z",
                   "detail": {"state": "stopped", "instance-id": INSTANCE}}]).used_seconds == 0
    with pytest.raises(ledger.LedgerError, match="no earlier running"):
        usage([ev("stopped", 5)])


@pytest.mark.parametrize("records, live", [
    ([ev("running", 3), ev("stopped", 2)], "running"),    # missed a running event
    ([ev("running", 3)], "stopped"),                      # missed the stop event
    ([], "running"),                                       # running, nothing logged
    ([], "weird"),                                         # unknown live state
])
def test_live_state_disagreement_fails_closed(records, live):
    with pytest.raises(ledger.LedgerError):
        usage(records, live_state=live)


@pytest.mark.parametrize("record", [
    {"time": at(1), "detail": {"state": "hibernating", "instance-id": INSTANCE}},
    {"time": "not-a-time", "detail": {"state": "running", "instance-id": INSTANCE}},
    {"time": "2026-06-15T01:00:00", "detail": {"state": "running", "instance-id": INSTANCE}},
    {"detail": {"state": "running", "instance-id": INSTANCE}},
    {"time": at(1)},
])
def test_malformed_events_fail_closed(record):
    with pytest.raises(ledger.LedgerError):
        usage([record])


def test_future_dated_event_fails_closed():
    with pytest.raises(ledger.LedgerError, match="future"):
        usage([ev("running", -5)], live_state="running")


def test_evaluate_start_limits():
    fresh = usage([])
    decision = ledger.evaluate_start(fresh)
    assert decision.allowed and decision.stop_after_seconds == 7200

    heavy = ledger.UsageReport(NOW, 19.5 * HOUR, 0, False, "stopped")
    capped = ledger.evaluate_start(heavy)
    assert capped.allowed and capped.stop_after_seconds == int(0.5 * HOUR)

    spent = ledger.UsageReport(NOW, 19.95 * HOUR, 0, False, "stopped")
    assert not ledger.evaluate_start(spent).allowed

    over = ledger.UsageReport(NOW, 21 * HOUR, 0, False, "stopped")
    assert not ledger.evaluate_start(over).allowed

    running = ledger.UsageReport(NOW, HOUR, 0, True, "running")
    assert not ledger.evaluate_start(running).allowed


class FakeAws:
    def __init__(self, records=(), live="stopped", log_error=None):
        self.records, self.live, self.log_error = list(records), live, log_error
        self.schedules: list[dict] = []

    def log_messages(self, log_group, start_ms, end_ms):
        if self.log_error:
            raise self.log_error
        return [r if isinstance(r, str) else json.dumps(r) for r in self.records]

    def instance_state(self, instance_id):
        return self.live

    def create_stop_schedule(self, **kwargs):
        self.schedules.append(kwargs)


ROLE = "arn:aws:iam::579920977469:role/therfour-stop-scheduler"


def run(command, aws, *extra, capsys=None):
    return cli.main([command, "--instance-id", INSTANCE, *extra], aws=aws, clock=lambda: NOW)


def test_cli_status_and_check_start_allow(capsys):
    aws = FakeAws([ev("running", 5), ev("stopped", 4)])

    assert run("status", aws) == 0
    assert run("check-start", aws) == 0

    out = capsys.readouterr().out
    assert '"used_hours": 1.0' in out and '"stop_after_seconds": 7200' in out
    assert aws.schedules == []


def test_cli_check_start_refuses_when_allowance_spent():
    aws = FakeAws([ev("running", 30), ev("stopped", 30 - 19.95)])

    assert run("check-start", aws) == 1
    assert run("status", aws) == 0


def test_cli_arm_stop_creates_one_shot_stop_at_earlier_limit():
    aws = FakeAws([ev("running", 30), ev("stopped", 30 - 19.5)])

    assert run("arm-stop", aws, "--role-arn", ROLE) == 0

    schedule = aws.schedules[0]
    assert schedule["when"] == NOW + timedelta(seconds=1800)
    assert schedule["instance_id"] == INSTANCE and schedule["role_arn"] == ROLE
    assert schedule["name"].startswith("therfour-session-stop-")


def test_cli_arm_stop_not_created_when_refused_or_invalid(capsys):
    spent = FakeAws([ev("running", 30), ev("stopped", 30 - 19.95)])
    assert run("arm-stop", spent, "--role-arn", ROLE) == 1
    assert run("arm-stop", FakeAws(), "--role-arn", "not-an-arn") == 2
    assert run("arm-stop", FakeAws()) == 2
    assert spent.schedules == []


@pytest.mark.parametrize("aws", [
    FakeAws(log_error=RuntimeError("AccessDenied")),
    FakeAws(["{not json"]),
    FakeAws([ev("running", 3)], live="stopped"),
    FakeAws(live="running"),
])
def test_cli_fails_closed_when_usage_cannot_be_established(aws):
    assert run("check-start", aws) == 2
    assert run("arm-stop", aws, "--role-arn", ROLE) == 2
    assert not getattr(aws, "schedules")


@pytest.mark.parametrize("extra", [["--allowance-hours", "21"], ["--allowance-hours", "0"],
                                   ["--carry-in-hours", "-1"], ["--session-limit-seconds", "7201"]])
def test_cli_rejects_values_that_loosen_limits(extra):
    assert run("check-start", FakeAws(), *extra) == 2


def test_cli_rejects_bad_instance_id():
    assert cli.main(["check-start", "--instance-id", "x; rm"], aws=FakeAws(), clock=lambda: NOW) == 2
