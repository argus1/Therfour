"""External monthly running-time ledger CLI for the shared runtime host.

  runtime_ledger.py status       --instance-id i-... --log-group /aws/events/therfour-host-state
  runtime_ledger.py check-start  ...   exit 0 only when a start is allowed; prints the stop deadline
  runtime_ledger.py arm-stop     ... --role-arn ARN   create the one-shot stop schedule

Run it before every start. Any failure to establish usage exits non-zero (fail
closed). It never starts or stops the host itself; `arm-stop` only creates a
one-shot EventBridge Scheduler stop for the earlier of the session limit and the
remaining 20-hour monthly allowance. Region is fixed to us-east-2.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import usage_ledger as ledger  # noqa: E402

REGION = "us-east-2"
SCHEDULE_GROUP = "therfour-shared-runtime"
LOOKBACK = timedelta(days=3)  # pairs a running interval that crosses the month boundary
MAX_PAGES = 200
_INSTANCE = re.compile(r"^i-[0-9a-f]{8,17}$")
_ROLE = re.compile(r"^arn:aws:iam::\d{12}:role/[\w+=,.@/-]+$")


class BotoAws:
    def __init__(self, profile: str | None) -> None:
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ledger.LedgerError("boto3 is required (pip install -r requirements-polly.txt)") from exc
        session = boto3.Session(profile_name=profile, region_name=REGION)
        self._logs = session.client("logs")
        self._ec2 = session.client("ec2")
        self._scheduler = session.client("scheduler")

    def log_messages(self, log_group: str, start_ms: int, end_ms: int) -> list[str]:
        messages: list[str] = []
        token: str | None = None
        for _ in range(MAX_PAGES):
            kwargs: dict[str, Any] = {"logGroupName": log_group, "startTime": start_ms, "endTime": end_ms}
            if token:
                kwargs["nextToken"] = token
            page = self._logs.filter_log_events(**kwargs)
            messages += [event["message"] for event in page.get("events", [])]
            token = page.get("nextToken")
            if not token:
                return messages
        raise ledger.LedgerError("event log exceeds the page limit; usage cannot be established")

    def instance_state(self, instance_id: str) -> str:
        reservations = self._ec2.describe_instances(InstanceIds=[instance_id])["Reservations"]
        instances = [i for r in reservations for i in r["Instances"]]
        if len(instances) != 1:
            raise ledger.LedgerError("expected exactly one matching instance")
        return instances[0]["State"]["Name"]

    def create_stop_schedule(self, *, name: str, when: datetime, instance_id: str, role_arn: str) -> None:
        self._scheduler.create_schedule(
            Name=name,
            GroupName=SCHEDULE_GROUP,
            ScheduleExpression=f"at({when.strftime('%Y-%m-%dT%H:%M:%S')})",
            ScheduleExpressionTimezone="UTC",
            FlexibleTimeWindow={"Mode": "OFF"},
            ActionAfterCompletion="DELETE",
            Target={
                "Arn": "arn:aws:scheduler:::aws-sdk:ec2:stopInstances",
                "RoleArn": role_arn,
                "Input": json.dumps({"InstanceIds": [instance_id]}),
            },
        )


def _load_report(args: argparse.Namespace, aws: Any, now: datetime) -> ledger.UsageReport:
    start = ledger.month_start(now) - LOOKBACK
    raw = aws.log_messages(args.log_group, int(start.timestamp() * 1000), int(now.timestamp() * 1000))
    records = []
    for message in raw:
        try:
            records.append(json.loads(message))
        except ValueError as exc:
            raise ledger.LedgerError("state log contains a non-JSON record") from exc
    events = ledger.parse_events(records, args.instance_id)
    return ledger.compute_usage(
        events,
        now=now,
        live_state=aws.instance_state(args.instance_id),
        carry_in_seconds=args.carry_in_hours * 3600,
    )


def main(
    argv: list[str] | None = None,
    *,
    aws: Any | None = None,
    clock: Callable[[], datetime] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "check-start", "arm-stop"])
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--log-group", default="/aws/events/therfour-host-state")
    parser.add_argument("--profile")
    parser.add_argument("--allowance-hours", type=float, default=20.0)
    parser.add_argument("--session-limit-seconds", type=int, default=ledger.SESSION_LIMIT_SECONDS)
    parser.add_argument("--carry-in-hours", type=float, default=0.0,
                        help="running hours this month before the event log existed (inception month only)")
    parser.add_argument("--role-arn", help="StopSchedulerRole ARN (arm-stop)")
    args = parser.parse_args(argv)

    try:
        if not _INSTANCE.match(args.instance_id):
            raise ledger.LedgerError("invalid instance id")
        if not 0 < args.allowance_hours <= 20 or args.carry_in_hours < 0:
            raise ledger.LedgerError("allowance must be in (0, 20] hours and carry-in non-negative")
        if not 600 <= args.session_limit_seconds <= ledger.SESSION_LIMIT_SECONDS:
            raise ledger.LedgerError("session limit must be 600-7200 seconds")
        if args.command == "arm-stop" and not (args.role_arn and _ROLE.match(args.role_arn)):
            raise ledger.LedgerError("arm-stop requires a valid --role-arn")

        now = (clock or (lambda: datetime.now(timezone.utc)))()
        aws = aws or BotoAws(args.profile)
        report = _load_report(args, aws, now)
        decision = ledger.evaluate_start(
            report,
            allowance_seconds=args.allowance_hours * 3600,
            session_limit_seconds=args.session_limit_seconds,
        )
        summary = {
            "month_start": report.month_start.isoformat(),
            "used_hours": round(report.total_seconds / 3600, 4),
            "remaining_hours": round(decision.remaining_seconds / 3600, 4),
            "running_now": report.running_now,
            "start_allowed": decision.allowed,
            "reason": decision.reason,
            "stop_after_seconds": decision.stop_after_seconds,
        }
        print(json.dumps(summary, indent=2))
        if args.command == "status":
            return 0
        if not decision.allowed:
            return 1
        if args.command == "arm-stop":
            when = now + timedelta(seconds=decision.stop_after_seconds)
            aws.create_stop_schedule(
                name=f"therfour-session-stop-{now.strftime('%Y%m%dT%H%M%S')}",
                when=when,
                instance_id=args.instance_id,
                role_arn=args.role_arn,
            )
            print(f"armed stop at {when.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        return 0
    except ledger.LedgerError as exc:
        print(f"refused (usage not established): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - any AWS/IO failure must also fail closed
        print(f"refused (ledger error): {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
