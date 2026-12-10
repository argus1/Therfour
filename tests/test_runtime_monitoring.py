"""Static checks for the monitoring/ledger source assets (nothing is deployed)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "infra" / name).read_text())


def test_agent_config_covers_required_signals_in_one_namespace():
    config = json.loads((ROOT / "config/cloudwatch-agent.json").read_text())
    metrics = config["metrics"]

    assert metrics["namespace"] == "Therfour/SharedRuntime"
    assert {"cpu", "mem", "disk", "net", "nvidia_gpu"} <= set(metrics["metrics_collected"])
    assert ["InstanceId", "path"] in metrics["aggregation_dimensions"]
    assert "logs" not in config  # no log/transcript shipping from the host
    assert metrics["metrics_collected"]["disk"]["resources"] == ["/", "/srv/therfour-models"]


def test_monitoring_alarms_match_documented_thresholds_and_are_region_pinned():
    template = load("shared-runtime-monitoring.yaml")
    params = template["Parameters"]
    alarms = {n: r for n, r in template["Resources"].items() if r["Type"] == "AWS::CloudWatch::Alarm"}

    assert params["DiskWarnPercent"]["Default"] == 80
    assert params["DiskCriticalPercent"]["Default"] == 90
    assert {"RootDiskWarnAlarm", "RootDiskCriticalAlarm", "ModelDiskWarnAlarm",
            "ModelDiskCriticalAlarm", "MemoryAlarm", "CpuAlarm", "GpuMemoryAlarm"} == set(alarms)
    assert all(a["Properties"]["AlarmActions"] == [{"Ref": "AlertTopicArn"}] for a in alarms.values())
    assert template["Rules"]["ApprovedRegionOnly"]["Assertions"]
    assert "us-east-2" in params["AlertTopicArn"]["AllowedPattern"]
    assert "AWS::EC2::Instance" not in {r["Type"] for r in template["Resources"].values()}


def test_host_role_may_only_publish_to_the_runtime_namespace():
    role = load("shared-runtime-host-access.yaml")["Resources"]["HostRole"]
    policy = next(p for p in role["Properties"]["Policies"] if p["PolicyName"] == "PublishRuntimeMetricsOnly")
    (statement,) = policy["PolicyDocument"]["Statement"]

    assert statement["Action"] == "cloudwatch:PutMetricData"
    assert statement["Condition"] == {"StringEquals": {"cloudwatch:namespace": "Therfour/SharedRuntime"}}


def test_controls_template_records_host_state_for_the_ledger():
    resources = load("shared-runtime-controls.yaml")["Resources"]
    rule = resources["HostStateLedgerRule"]["Properties"]
    states = set(rule["EventPattern"]["detail"]["state"])

    assert {"running", "stopped", "stopping", "terminated", "shutting-down", "pending"} == states
    assert rule["EventPattern"]["detail"]["instance-id"] == [{"Ref": "InstanceId"}]
    assert resources["HostStateLogGroup"]["Properties"]["RetentionInDays"] >= 60
    assert resources["HostStateLogGroup"]["Properties"]["LogGroupName"].startswith("/aws/events/")
