"""CPU/offline template semantics and Bash guards; all CLI identities are synthetic."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/shared_runtime_infra.sh"
TEMPLATE = ROOT / "infra/shared-runtime.yaml"
ACCOUNT = "1" * 12  # Synthetic fixture, not a stored deployment/root identity.
ROLE = f"arn:aws:iam::{ACCOUNT}:role/reviewed/deployer"
CF_ROLE = f"arn:aws:iam::{ACCOUNT}:role/reviewed/cloudformation"


class CfnLoader(yaml.SafeLoader):
    pass


def intrinsic(loader, tag, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node)
    else:
        value = loader.construct_mapping(node)
    return {tag if tag == "Ref" else f"Fn::{tag}": value}


CfnLoader.add_multi_constructor("!", intrinsic)


@pytest.fixture
def template():
    return yaml.load(TEMPLATE.read_text(), Loader=CfnLoader)


def test_private_single_host_baseline(template):
    resources = template["Resources"]
    kinds = [r["Type"] for r in resources.values()]
    assert kinds.count("AWS::EC2::Instance") == 1
    assert set(kinds) == {"AWS::EC2::SecurityGroup", "AWS::IAM::Role", "AWS::IAM::InstanceProfile",
                          "AWS::EC2::Volume", "AWS::EC2::Instance", "AWS::EC2::VolumeAttachment"}
    params = template["Parameters"]
    assert params["InstanceType"]["Default"] == "g4dn.xlarge"
    assert params["InstanceType"]["AllowedValues"] == ["g4dn.xlarge", "g6e.2xlarge"]
    assert params["RootVolumeGiB"]["Default"] + params["CacheVolumeGiB"]["Default"] == 100
    assert "Default" not in params["AmiId"]
    host = resources["RuntimeHost"]["Properties"]
    assert "KeyName" not in host
    assert host["NetworkInterfaces"][0]["AssociatePublicIpAddress"] is False
    assert host["MetadataOptions"] == {"HttpTokens": "required", "HttpEndpoint": "enabled",
                                       "HttpPutResponseHopLimit": 1}
    assert host["InstanceInitiatedShutdownBehavior"] == "stop"
    sg = resources["RuntimeSecurityGroup"]["Properties"]
    assert sg["SecurityGroupIngress"] == []
    assert len(sg["SecurityGroupEgress"]) == 1
    assert sg["SecurityGroupEgress"][0]["FromPort"] == sg["SecurityGroupEgress"][0]["ToPort"] == 443


def test_storage_and_required_gates(template):
    resources = template["Resources"]
    root = resources["RuntimeHost"]["Properties"]["BlockDeviceMappings"][0]["Ebs"]
    assert root["Encrypted"] is root["DeleteOnTermination"] is True
    assert root["VolumeType"] == "gp3"
    cache = resources["ModelCache"]
    assert cache["DeletionPolicy"] == cache["UpdateReplacePolicy"] == "Retain"
    assert cache["Properties"]["Encrypted"] is True
    assert cache["Properties"]["VolumeType"] == "gp3"
    for name in ("OwnerApprovalReference", "BudgetRetentionApprovalReference",
                 "ExternalControlsEvidence", "NetworkApprovalReference", "ConsolidatedOwnerDecision"):
        assert "Default" not in template["Parameters"][name]


def test_exact_secret_and_minimal_ssm_iam(template):
    role = template["Resources"]["RuntimeRole"]["Properties"]
    assert "ManagedPolicyArns" not in role
    statements = role["Policies"][0]["PolicyDocument"]["Statement"]
    parameter = next(s for s in statements if s.get("Action") == "ssm:GetParameter")
    assert parameter["Resource"]["Fn::Sub"].endswith("parameter${SecureParameterPrefix}/runtime-env")
    assert "*" not in parameter["Resource"]["Fn::Sub"]
    decrypt = statements[-1]["Fn::If"][1]
    assert decrypt["Action"] == "kms:Decrypt"
    assert "kms:EncryptionContext:PARAMETER_ARN" in decrypt["Condition"]["StringEquals"]
    assert "kms:ViaService" in decrypt["Condition"]["StringEquals"]
    for forbidden in ("ssm:GetParametersByPath", "ec2:StartInstances", "s3:*", "ssm:SendCommand"):
        assert forbidden not in json.dumps(statements)


def bootstrap(template):
    return template["Resources"]["RuntimeHost"]["Properties"]["UserData"]["Fn::Base64"]["Fn::Sub"]


def injector(template):
    return bootstrap(template).split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def test_bootstrap_no_workloads_or_driver_changes(template, tmp_path):
    source = bootstrap(template)
    shell = tmp_path / "bootstrap.sh"
    shell.write_text(source)
    subprocess.run(["bash", "-n", str(shell)], check=True, capture_output=True)
    assert 'test "$(uname -m)" = x86_64' in source
    assert "docker.io='${DockerPackageVersion}'" in source
    assert "${ExpectedDockerVersion}" in source
    assert "wipefs --noheadings" in source and 'test "$fs" = ext4' in source
    for forbidden in ("apt-get upgrade", "nvidia-ctk runtime configure", "systemctl restart",
                      "docker pull", "docker compose", "pip install", "shutdown -h", "set -x"):
        assert forbidden not in source
    assert "therfour-runtime" in source and "therfour-bench" in source
    assert "usermod" not in source
    compile(injector(template), "protected-injector", "exec")


@pytest.mark.parametrize("failure", [None, "plaintext", "fetch", "replace"])
def test_protected_injection_without_logging(template, tmp_path, failure):
    directory = tmp_path / "protected"
    directory.mkdir(mode=0o700)
    target = directory / "runtime.env"
    target.write_text("PREVIOUS=kept\n")
    target.chmod(0o600)
    secret = "SYNTHETIC_TOKEN=do-not-log-this-fixture\n"
    helper = injector(template).replace("/etc/therfour", str(directory)).replace("os.geteuid()", "0")
    response = {"Parameter": {"Type": "String" if failure == "plaintext" else "SecureString", "Value": secret}}
    patch = "def fake_fetch(*args, **kwargs):\n"
    patch += ("    raise RuntimeError('do-not-log-this-fixture')\n" if failure == "fetch" else
              f"    return type('Response', (), {{'stdout': {json.dumps(response)!r}}})()\n")
    patch += "subprocess.run = fake_fetch\n"
    if failure == "replace":
        patch += "def fail_replace(*args):\n    raise OSError('fixture')\nos.replace = fail_replace\n"
    helper = helper.replace("path = None", patch + "path = None")
    result = subprocess.run([sys.executable, "-c", helper], capture_output=True, text=True, timeout=10)
    assert "do-not-log-this-fixture" not in result.stdout + result.stderr
    assert result.returncode == (1 if failure else 0)
    assert target.read_text() == ("PREVIOUS=kept\n" if failure else secret)
    assert target.stat().st_mode & 0o777 == 0o600
    assert list(directory.iterdir()) == [target]


@pytest.fixture
def workflow(tmp_path):
    """Actual Bash+jq with isolated fake AWS/cfn-lint; no AWS SDK or network."""
    if shutil.which("jq") is None:
        pytest.skip("jq required for workflow tests")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    state, calls = tmp_path / "state.json", tmp_path / "aws-calls.jsonl"
    fake = bindir / "aws"
    fake.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''
        import json, os, sys
        from pathlib import Path
        args = sys.argv[1:]
        state = json.loads(Path(os.environ['FAKE_STATE']).read_text())
        log = Path(os.environ['FAKE_CALLS'])
        with log.open('a') as out: out.write(json.dumps(args) + '\\n')
        def emit(value):
            print(json.dumps(value))
            sys.exit(0)
        if 'get-caller-identity' in args: emit({'Arn': state['caller']})
        if 'get-role' in args: emit({'Role': {'Arn': state['role']}})
        if 'describe-regions' in args:
            if state.get('region_failure'): sys.exit(3)
            emit({'Regions': [{'RegionName': r, 'OptInStatus': 'opt-in-not-required'}
                              for r in ['us-east-2', 'us-west-2']]})
        if 'describe-instances' in args:
            region = args[args.index('--region') + 1]
            if state.get('inventory_failure'): sys.exit(3)
            if state.get('malformed'): emit({'Reservations': [{'Instances': [{}]}]})
            count = sum('describe-instances' in json.loads(x) for x in log.read_text().splitlines())
            present = state.get('gpu') and region == state.get('gpu_region', 'us-east-2')
            if state.get('race') and count >= 3: present = True
            host = {'InstanceType': state.get('type', 'g6e.2xlarge'),
                    'State': {'Name': state.get('status', 'stopped')}}
            emit({'Reservations': [{'Instances': [host]}] if present else []})
        if 'describe-subnets' in args:
            emit({'Subnets': [{'VpcId': state.get('vpc', 'vpc-fixture'),
                              'AvailabilityZone': 'us-east-2c', 'State': 'available',
                              'MapPublicIpOnLaunch': state.get('public_subnet', False)}]})
        if 'describe-images' in args:
            emit({'Images': [{'Architecture': state.get('architecture', 'x86_64'),
                             'State': 'available', 'RootDeviceType': 'ebs',
                             'RootDeviceName': '/dev/sda1', 'VirtualizationType': 'hvm'}]})
        if 'describe-stacks' in args:
            emit({'Stacks': [{'RoleARN': state['cf_role'], 'Tags': state.get('tags', [])}]})
        if 'create-stack' in args or 'delete-stack' in args or 'wait' in args: emit({'MockOnly': True})
        sys.exit('UNEXPECTED AWS COMMAND')
    '''))
    fake.chmod(0o755)
    lint = bindir / "cfn-lint"
    lint.write_text('#!/bin/bash\nexit "${FAKE_LINT_EXIT:-0}"\n')
    lint.chmod(0o755)
    settings = {
        "region": "us-east-2", "stack_name": "fixture-shared-runtime",
        "deployment_role_arn": ROLE, "cloudformation_role_arn": CF_ROLE,
        "owner_decision": "replace-after-retirement",
        "parameters": {
            "ApprovedRegion": "us-east-2", "ConsolidatedOwnerDecision": "replace-after-retirement",
            "OwnerApprovalReference": "fixture-owner-review",
            "BudgetRetentionApprovalReference": "fixture-budget-retention",
            "ExternalControlsEvidence": "fixture-controller-review",
            "NetworkApprovalReference": "fixture-network-review",
            "VpcId": "vpc-fixture", "SubnetId": "subnet-fixture", "SubnetAvailabilityZone": "us-east-2c",
            "AmiId": "ami-fixture", "DockerPackageVersion": "26.1.3-fixture",
            "ExpectedDockerVersion": "26.1.3", "SecureParameterPrefix": "/therfour/fixture",
        },
    }
    default_state = {"caller": f"arn:aws:sts::{ACCOUNT}:assumed-role/deployer/fixture",
                     "role": ROLE, "cf_role": CF_ROLE}
    config = tmp_path / "config.json"

    def run(action="create", *, changes=None, state_changes=None, lint_exit=0):
        values = copy.deepcopy(settings)
        values.update(changes or {})
        state.write_text(json.dumps({**default_state, **(state_changes or {})}))
        config.write_text(json.dumps(values))
        calls.unlink(missing_ok=True)
        env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_STATE": str(state),
               "FAKE_CALLS": str(calls), "FAKE_LINT_EXIT": str(lint_exit), "AWS_EC2_METADATA_DISABLED": "true"}
        args = ["bash", str(SCRIPT), action] + ([] if action == "validate" else [str(config)])
        result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=15)
        commands = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
        return result, commands

    return run


def assert_no_writes(commands):
    assert not any(set(args) & {"create-stack", "delete-stack", "start-instances", "run-instances",
                                "stop-instances", "send-command", "create-change-set"} for args in commands)


def load(name):
    return yaml.load((ROOT / "infra" / name).read_text(), Loader=CfnLoader)


def as_list(value):
    return [value] if isinstance(value, str) else value


def policy_statements(role):
    return [s for p in role["Properties"]["Policies"] for s in p["PolicyDocument"]["Statement"]]


def test_identity_template_least_privilege():
    template = load("shared-runtime-identity.yaml")
    resources = template["Resources"]
    assert {r["Type"] for r in resources.values()} == {"AWS::IAM::Role"}
    assert template["Parameters"]["ApprovedRegion"]["AllowedValues"] == ["us-east-2"]
    # Root can never be the named operator principal.
    assert ":root" not in template["Parameters"]["OperatorPrincipalArn"]["AllowedPattern"]
    deployer = resources["DeploymentRole"]
    trust = deployer["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
    assert trust["Condition"] == {"Fn::If": ["MfaRequired", {"Bool": {"aws:MultiFactorAuthPresent": "true"}},
                                             {"Ref": "AWS::NoValue"}]}
    assert template["Parameters"]["RequireMfa"]["Default"] == "true"
    statements = policy_statements(deployer)
    actions = {a for s in statements for a in as_list(s["Action"])}
    # No instance start (bypasses the controller), no secret read-back, no wildcards.
    assert not actions & {"ec2:StartInstances", "ec2:RunInstances", "ssm:GetParameter",
                          "ssm:GetParameters", "ssm:GetParametersByPath", "iam:CreateRole"}
    assert not any("*" in a for a in actions)
    put = next(s for s in statements if s["Action"] == "ssm:PutParameter")
    assert put["Resource"]["Fn::Sub"].endswith("parameter${SecureParameterPrefix}/runtime-env")
    create = next(s for s in statements if "cloudformation:CreateStack" in s["Action"])
    assert "cloudformation:RoleArn" in create["Condition"]["StringEquals"]
    cfn = resources["CloudFormationServiceRole"]
    cfn_statements = policy_statements(cfn)
    iam = [s for s in cfn_statements if any(a.startswith("iam:") for a in as_list(s["Action"]))]
    assert iam and all("${RuntimeStackName}-*" in str(s["Resource"]) for s in iam)
    ec2 = next(s for s in cfn_statements if "ec2:RunInstances" in as_list(s["Action"]))
    assert ec2["Condition"]["StringEquals"]["aws:RequestedRegion"] == {"Ref": "ApprovedRegion"}
    assert not set(ec2["Action"]) & {"ec2:CreateVpc", "ec2:CreateNatGateway", "ec2:CreateKeyPair", "ec2:CreateImage"}


def test_controls_template_guardrails():
    template = load("shared-runtime-controls.yaml")
    resources = template["Resources"]
    assert not any(r["Type"] in {"AWS::EC2::Instance", "AWS::Lambda::Function"} for r in resources.values())
    assert template["Parameters"]["MonthlyBudgetUsd"]["MaxValue"] == 50
    notices = resources["RuntimeBudget"]["Properties"]["NotificationsWithSubscribers"]
    assert [n["Notification"]["Threshold"] for n in notices] == [25, 40, 50]
    assert all(n["Notification"]["NotificationType"] == "ACTUAL" for n in notices)
    role = resources["StopSchedulerRole"]
    (statement,) = policy_statements(role)
    assert statement["Action"] == "ec2:StopInstances"
    assert statement["Resource"]["Fn::Sub"].endswith("instance/${InstanceId}")
    # Backstop is opt-in and never starts instances.
    assert template["Parameters"]["DailyBackstopStopCron"]["Default"] == ""
    assert resources["DailyBackstopStop"]["Condition"] == "BackstopEnabled"
    assert resources["DailyBackstopStop"]["Properties"]["Target"]["Arn"].endswith(":ec2:stopInstances")


def test_session_watchdog_is_bounded_and_stop_only():
    template = load("shared-runtime-controls.yaml")
    resources = template["Resources"]
    limit = template["Parameters"]["SessionLimitSeconds"]
    assert limit["Default"] == 7200 and limit["MaxValue"] == 7200
    rule = resources["SessionWatchdogRule"]["Properties"]
    assert rule["EventPattern"]["detail"]["state"] == ["running"]
    assert rule["EventPattern"]["detail"]["instance-id"] == [{"Ref": "InstanceId"}]
    assert rule["Targets"][0]["Arn"] == {"Ref": "SessionWatchdog"}
    (trigger,) = policy_statements(resources["WatchdogTriggerRole"])
    assert trigger["Action"] == "states:StartExecution"
    stop, alert = policy_statements(resources["SessionWatchdogRole"])
    assert stop["Action"] == "ec2:StopInstances" and stop["Resource"]["Fn::Sub"].endswith("instance/${InstanceId}")
    assert alert["Action"] == "sns:Publish" and alert["Resource"] == {"Ref": "AlertTopic"}
    definition = json.loads(resources["SessionWatchdog"]["Properties"]["DefinitionString"]["Fn::Sub"]
                            .replace("${SessionLimitSeconds}", "7200").replace("${AWS::Partition}", "aws")
                            .replace("${InstanceId}", "i-0123456789abcdef0").replace("${AlertTopic}", "arn:topic"))
    states = definition["States"]
    assert definition["StartAt"] == "WaitForSessionLimit" and states["WaitForSessionLimit"]["Seconds"] == 7200
    assert states["StopHost"]["Resource"].endswith(":aws-sdk:ec2:stopInstances")
    assert states["StopHost"]["Parameters"] == {"InstanceIds": ["i-0123456789abcdef0"]}
    assert states["StopHost"]["Catch"][0]["Next"] == "AlertStopFailed"


def test_host_access_template_minimal():
    template = load("shared-runtime-host-access.yaml")
    resources = template["Resources"]
    assert {r["Type"] for r in resources.values()} == {"AWS::IAM::Role", "AWS::IAM::InstanceProfile"}
    assert template["Parameters"]["ApprovedRegion"]["AllowedValues"] == ["us-east-2"]
    statements = policy_statements(resources["HostRole"])
    actions = {a for s in statements for a in as_list(s["Action"])}
    assert not any(a.startswith(("ec2:", "iam:", "s3:", "kms:")) for a in actions)
    assert not actions & {"ssm:GetParameters", "ssm:GetParametersByPath", "ssm:PutParameter"}
    read = next(s for s in statements if s["Action"] == "ssm:GetParameter")
    assert read["Resource"]["Fn::Sub"].endswith("parameter${SecureParameterPrefix}/runtime-env")


def test_edge_template_cloudfront_only_and_inert_by_default():
    template = load("shared-runtime-edge.yaml")
    resources = template["Resources"]
    assert {r["Type"] for r in resources.values()} == {
        "AWS::EC2::SecurityGroupIngress", "AWS::CloudFront::VpcOrigin", "AWS::CloudFront::Distribution",
        "AWS::CloudFront::Function"}
    params = template["Parameters"]
    assert params["ApprovedRegion"]["AllowedValues"] == ["us-east-2"]
    assert params["DistributionEnabled"]["Default"] == "false"
    assert params["OriginPort"]["MinValue"] >= 1024
    ingress = resources["OriginIngress"]["Properties"]
    # Only the CloudFront prefix list on the single app port; never a CIDR.
    assert ingress["SourcePrefixListId"] == {"Ref": "CloudFrontPrefixListId"}
    assert not {"CidrIp", "CidrIpv6", "SourceSecurityGroupId"} & set(ingress)
    assert ingress["FromPort"] == ingress["ToPort"] == {"Ref": "OriginPort"}
    origin = resources["HostVpcOrigin"]["Properties"]["VpcOriginEndpointConfig"]
    assert origin["OriginProtocolPolicy"] == "http-only"
    assert origin["Arn"]["Fn::Sub"].endswith("instance/${InstanceId}")
    config = resources["EdgeDistribution"]["Properties"]["DistributionConfig"]
    behavior = config["DefaultCacheBehavior"]
    assert behavior["ViewerProtocolPolicy"] == "https-only"
    assert behavior["CachePolicyId"] == "4135ea2d-6df8-44a3-9df3-4b5a84be39ad"  # CachingDisabled
    assert behavior["OriginRequestPolicyId"] == "216adef6-5c7f-47e4-b989-5492eafa07d3"  # AllViewer
    assert "POST" in behavior["AllowedMethods"]
    (edge_origin,) = config["Origins"]
    assert edge_origin["VpcOriginConfig"]["VpcOriginId"] == {"Ref": "HostVpcOrigin"}
    assert "CustomOriginConfig" not in edge_origin and "S3OriginConfig" not in edge_origin
    assert not any("PricingPlan" in str(r) for r in resources.values())
    # Only the Twilio routes pass the edge; docs, openapi, health and admin are 403.
    code = resources["PathAllowlistFunction"]["Properties"]["FunctionCode"]
    for route in ("/calls/inbound", "/calls/transfer-completed", "/calls/stream"):
        assert route in code
    for blocked in ("/docs", "/openapi.json", "/health"):
        assert blocked not in code
    assert behavior["FunctionAssociations"][0]["EventType"] == "viewer-request"


def test_validate_offline_and_linter_failure(workflow):
    result, calls = workflow("validate")
    assert result.returncode == 0 and not calls
    result, calls = workflow("validate", lint_exit=2)
    assert result.returncode != 0 and not calls


@pytest.mark.parametrize("caller", [f"arn:aws:iam::{ACCOUNT}:root", f"arn:aws:iam::{ACCOUNT}:user/fixture",
                                    f"arn:aws:sts::{ACCOUNT}:assumed-role/other/fixture"])
def test_refuse_root_users_and_wrong_role(workflow, caller):
    result, calls = workflow(state_changes={"caller": caller})
    assert result.returncode != 0 and "exact reviewed deployment role" in result.stderr
    assert_no_writes(calls)


@pytest.mark.parametrize("changes", [{"region": "us-east-1"}, {"owner_decision": "allow-duplicate"},
                                    {"parameters": {}}, {"SecretValue": "forbidden"}])
def test_bad_configuration_before_aws(workflow, changes):
    result, calls = workflow(changes=changes)
    assert result.returncode != 0 and not calls


@pytest.mark.parametrize("status", ["pending", "running", "stopping", "stopped", "shutting-down"])
@pytest.mark.parametrize("instance_type", ["g4dn.xlarge", "g6e.2xlarge", "p5.48xlarge"])
def test_existing_gpu_including_stopped_blocks(workflow, status, instance_type):
    result, calls = workflow(state_changes={"gpu": True, "status": status, "type": instance_type})
    assert result.returncode != 0 and "stopped counts" in result.stderr
    assert_no_writes(calls)


def test_other_region_gpu_blocks(workflow):
    result, calls = workflow(state_changes={"gpu": True, "gpu_region": "us-west-2"})
    assert result.returncode != 0 and "us-west-2" in result.stderr
    assert_no_writes(calls)


@pytest.mark.parametrize("state", [{"inventory_failure": True}, {"region_failure": True},
                                  {"malformed": True}, {"role": ROLE.replace("reviewed/", "other/")},
                                  {"public_subnet": True}, {"vpc": "vpc-other"}, {"architecture": "arm64"}])
def test_incomplete_preflight_fails_closed(workflow, state):
    result, calls = workflow(state_changes=state)
    assert result.returncode != 0
    assert_no_writes(calls)


def test_reuse_not_duplicate_bypass(workflow):
    result, calls = workflow(changes={"owner_decision": "reuse-existing"})
    assert result.returncode != 0 and "cannot import or restart" in result.stderr
    assert_no_writes(calls)


def test_plan_read_only_and_create_needs_confirmation(workflow):
    result, calls = workflow("plan")
    assert result.returncode == 0, result.stderr
    assert_no_writes(calls)
    result, calls = workflow()
    assert result.returncode != 0 and "create_confirmation" in result.stderr
    assert_no_writes(calls)


def test_mock_create_rechecks_and_passes_reviewed_role(workflow):
    result, calls = workflow(changes={"create_confirmation": "fixture-shared-runtime"})
    assert result.returncode == 0, result.stderr
    creates = [args for args in calls if "create-stack" in args]
    assert len(creates) == 1
    assert creates[0][creates[0].index("--role-arn") + 1] == CF_ROLE
    assert "CAPABILITY_IAM" in creates[0] and "DELETE" in creates[0]
    assert sum("describe-instances" in args for args in calls) == 4


def test_recheck_race_blocks(workflow):
    result, calls = workflow(changes={"create_confirmation": "fixture-shared-runtime"}, state_changes={"race": True})
    assert result.returncode != 0 and "Existing accelerator" in result.stderr
    assert_no_writes(calls)


def test_delete_confirmation_and_ownership(workflow):
    result, calls = workflow("delete")
    assert result.returncode != 0
    assert_no_writes(calls)
    result, calls = workflow("delete", changes={"delete_confirmation": "fixture-shared-runtime"})
    assert result.returncode != 0 and "approved managed stack" in result.stderr
    assert_no_writes(calls)


def test_mock_delete_retains_cache(workflow):
    result, calls = workflow("delete", changes={"delete_confirmation": "fixture-shared-runtime"},
                             state_changes={"gpu": True, "tags": [
                                 {"Key": "therfour:source", "Value": "shared-runtime-infra"},
                                 {"Key": "therfour:approval", "Value": "fixture-owner-review"}]})
    assert result.returncode == 0, result.stderr
    assert "still billed" in result.stdout
    assert sum("delete-stack" in args for args in calls) == 1
    assert not any("delete-volume" in args or "describe-instances" in args for args in calls)