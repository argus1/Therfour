#!/usr/bin/env bash
# Source-only by default: validate is offline; plan is AWS read-only.
# No update/start/restart/reconcile bypass; no model/license operations.
set -euo pipefail
set +x
export AWS_PAGER='' AWS_CLI_AUTO_PROMPT=off
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
template="$root/infra/shared-runtime.yaml"
fail() { printf '%s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || fail "Required local command missing: $1"; }
validate() {
    bash -n "$root/scripts/shared_runtime_infra.sh"
    need cfn-lint
    cfn-lint "$template" "$root/infra/shared-runtime-identity.yaml" "$root/infra/shared-runtime-controls.yaml" "$root/infra/shared-runtime-host-access.yaml" "$root/infra/shared-runtime-edge.yaml"
}
action=${1:-validate}
case "$action" in validate|plan|create|delete) ;; *) fail 'Use validate | plan CONFIG | create CONFIG | delete CONFIG';; esac
if [[ "$action" == validate ]]; then
    [[ $# -le 1 ]] || fail 'validate takes no configuration'
    validate
    exit 0
fi
[[ $# == 2 && -f "$2" ]] || fail 'A local, non-secret owner-reviewed JSON configuration is required'
config=$2
need jq
need aws
# Values here are references/IDs, never secrets. No AWS defaults or root identity inference.
jq -e '
  type == "object" and
    ([keys[] | IN("region", "stack_name", "deployment_role_arn", "cloudformation_role_arn",
        "owner_decision", "parameters", "create_confirmation", "delete_confirmation")] | all) and
  (.region == "us-east-2") and
  (.stack_name | type == "string" and test("^[A-Za-z][A-Za-z0-9-]{0,100}$")) and
  (.deployment_role_arn | type == "string" and test("^arn:aws:iam::[0-9]{12}:role/[A-Za-z0-9_+=,.@/-]+$")) and
  (.cloudformation_role_arn | type == "string" and test("^arn:aws:iam::[0-9]{12}:role/[A-Za-z0-9_+=,.@/-]+$")) and
  (.owner_decision == "replace-after-retirement" or .owner_decision == "reuse-existing") and
  (.parameters | type == "object") and
  ([.parameters | keys[] | IN("ApprovedRegion", "ConsolidatedOwnerDecision",
    "OwnerApprovalReference", "BudgetRetentionApprovalReference", "ExternalControlsEvidence",
    "NetworkApprovalReference", "VpcId", "SubnetId", "SubnetAvailabilityZone", "AmiId",
    "RootDeviceName", "InstanceType", "RootVolumeGiB", "CacheVolumeGiB", "SecureParameterPrefix",
    "ParameterKmsKeyArn", "DockerPackageVersion", "ExpectedDockerVersion")] | all) and
  (.parameters | [.[] | type == "string" and test("^[A-Za-z0-9_./:+@~-]+$")] | all) and
  (.parameters.ApprovedRegion == .region) and
  ([.parameters.OwnerApprovalReference, .parameters.BudgetRetentionApprovalReference,
    .parameters.ExternalControlsEvidence, .parameters.NetworkApprovalReference] |
    all(. != null and length >= 8))
' "$config" >/dev/null || fail 'Invalid configuration: explicit region/roles/consolidation/budget/retention/control approvals required'
region=$(jq -r .region "$config")
stack=$(jq -r .stack_name "$config")
role=$(jq -r .deployment_role_arn "$config")
service_role=$(jq -r .cloudformation_role_arn "$config")
decision=$(jq -r .owner_decision "$config")
aws_read() { aws --region "$region" "$@" --output json --no-cli-pager; }
identity=$(aws_read sts get-caller-identity) || fail 'Cannot establish deployment identity'
caller=$(jq -er '.Arn | strings' <<< "$identity") || fail 'Missing caller ARN'
role_account=${role#arn:aws:iam::}; role_account=${role_account%%:*}
role_name=${role##*/}
[[ "$caller" == "arn:aws:sts::$role_account:assumed-role/$role_name/"* ]] || fail 'Assume the exact reviewed deployment role; root, IAM users and other roles are refused'
# Verify paths too: STS assumed-role ARN alone does not carry the IAM role path.
actual_role=$(aws_read iam get-role --role-name "$role_name") || fail 'Cannot verify reviewed role path'
[[ $(jq -er .Role.Arn <<< "$actual_role") == "$role" ]] || fail 'Deployment role ARN mismatch'
[[ "$service_role" == "arn:aws:iam::$role_account:role/"* ]] || fail 'CloudFormation role must be in the reviewed account'

if [[ "$action" == delete ]]; then
    [[ $(jq -r '.delete_confirmation // ""' "$config") == "$stack" ]] || fail 'Explicit delete_confirmation matching stack_name is required; cache remains paid'
    current=$(aws_read cloudformation describe-stacks --stack-name "$stack") || fail 'Cannot verify stack ownership'
    jq -e --arg role "$service_role" --arg approval "$(jq -r .parameters.OwnerApprovalReference "$config")" '
      (.Stacks | length == 1) and .Stacks[0].RoleARN == $role and
      any(.Stacks[0].Tags[]?; .Key == "therfour:source" and .Value == "shared-runtime-infra") and
      any(.Stacks[0].Tags[]?; .Key == "therfour:approval" and .Value == $approval)
    ' <<< "$current" >/dev/null || fail 'Not the explicitly approved managed stack'
    # CloudFormation retains ModelCache; never delete arbitrary volumes/snapshots here.
    aws_read cloudformation delete-stack --stack-name "$stack" --role-arn "$service_role"
    aws --region "$region" cloudformation wait stack-delete-complete --stack-name "$stack"
    printf '%s\n' 'Stack deleted. ModelCache is retained and still billed; reconcile it separately.'
    exit 0
fi

validate
if [[ "$decision" == reuse-existing ]]; then
    fail 'Reuse selected: no create path. Review/adopt the existing stopped host separately; this template cannot import or restart it.'
fi
[[ $(jq -r '.parameters.ConsolidatedOwnerDecision // ""' "$config") == replace-after-retirement ]] || fail 'Template consolidation decision must match owner decision'
for key in VpcId SubnetId SubnetAvailabilityZone AmiId DockerPackageVersion ExpectedDockerVersion SecureParameterPrefix; do
    jq -e --arg key "$key" '.parameters[$key] | type == "string" and length > 0' "$config" >/dev/null || fail "Missing template parameter: $key"
done
gpu_guard() {
    local regions inventory scan_region
    regions=$(aws_read ec2 describe-regions --all-regions) || fail 'Cannot enumerate enabled regions; creation refused'
    regions=$(jq -er '[.Regions[] | select(.OptInStatus == "opt-in-not-required" or .OptInStatus == "opted-in") | .RegionName] | if length > 0 then .[] else error("no regions") end' <<< "$regions") || fail 'Incomplete region inventory'
    grep -qx "$region" <<< "$regions" || fail 'Approved region not enabled'
    while IFS= read -r scan_region; do
        inventory=$(aws --region "$scan_region" ec2 describe-instances \
            --filters Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down \
            --output json --no-cli-pager) || fail 'GPU inventory inaccessible; creation refused'
                jq -e '(.Reservations | type == "array") and
                    all(.Reservations[]; (.Instances | type == "array") and
                        all(.Instances[]; (.InstanceType | type == "string") and
                            (.State.Name | IN("pending", "running", "stopping", "stopped", "shutting-down", "terminated"))))
                ' <<< "$inventory" >/dev/null || fail 'Malformed inventory'
        if jq -e 'any(.Reservations[].Instances[];
            .State.Name != "terminated" and (.InstanceType | test("^(g[0-9]|p[0-9]|vt[0-9]|dl[0-9]|inf[0-9]|trn[0-9])")))' <<< "$inventory" >/dev/null; then
            fail "Existing accelerator host in $scan_region (stopped counts). Reconcile/reuse it; no duplicate-host bypass exists."
        fi
    done <<< "$regions"
}
gpu_guard
subnet=$(aws_read ec2 describe-subnets --subnet-ids "$(jq -r .parameters.SubnetId "$config")") || fail 'Cannot verify subnet'
jq -e --arg vpc "$(jq -r .parameters.VpcId "$config")" --arg az "$(jq -r .parameters.SubnetAvailabilityZone "$config")" '
  (.Subnets | length == 1) and .Subnets[0].VpcId == $vpc and
  .Subnets[0].AvailabilityZone == $az and .Subnets[0].State == "available" and
  .Subnets[0].MapPublicIpOnLaunch == false
' <<< "$subnet" >/dev/null || fail 'Subnet must match VPC/AZ and disable automatic public IPs'
image=$(aws_read ec2 describe-images --image-ids "$(jq -r .parameters.AmiId "$config")") || fail 'Cannot verify pinned AMI'
jq -e --arg root_device "$(jq -r '.parameters.RootDeviceName // "/dev/sda1"' "$config")" '
  (.Images | length == 1) and .Images[0].Architecture == "x86_64" and
  .Images[0].State == "available" and .Images[0].RootDeviceType == "ebs" and
  .Images[0].VirtualizationType == "hvm" and .Images[0].RootDeviceName == $root_device
' <<< "$image" >/dev/null || fail 'AMI must be available x86_64 HVM EBS with matching root device'
printf '%s\n' 'Read-only plan: one private GPU host; encrypted deletable root + paid retained cache; zero ingress.'
printf '%s\n' 'Approvals are attestations, not verification of policy, egress, readiness, watchdog or monthly ledger.'
[[ "$action" == create ]] || exit 0
[[ $(jq -r '.create_confirmation // ""' "$config") == "$stack" ]] || fail 'Explicit create_confirmation matching stack_name is required'
mapfile -t parameters < <(jq -r '.parameters | to_entries[] | "ParameterKey=\(.key),ParameterValue=\(.value)"' "$config")
# Recheck immediately before create. Not an account-wide atomic lock: external
# exclusive provisioning/IAM restrictions remain a required owner approval gate.
gpu_guard
aws_read cloudformation create-stack --stack-name "$stack" --template-body "file://$template" \
    --role-arn "$service_role" --capabilities CAPABILITY_IAM \
    --parameters "${parameters[@]}" \
    --tags Key=therfour:source,Value=shared-runtime-infra \
    "Key=therfour:approval,Value=$(jq -r .parameters.OwnerApprovalReference "$config")" \
    --on-failure DELETE
aws --region "$region" cloudformation wait stack-create-complete --stack-name "$stack"
printf '%s\n' 'Stack creation finished; bootstrap, SSM, controller and inference readiness still require verification.'