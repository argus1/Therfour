# Issue #16: source-only shared-runtime infrastructure

Status: **local artifacts only; not deployed or lifecycle-certified**. No AWS or
GitHub mutation, instance start, model download, license acceptance, commit or push
is part of this work. Existing application/configuration/Compose changes are not
owned by this implementation.

Read together with the [ADR](ADR-shared-runtime.md),
[topology](shared-runtime-topology.md), and the actual
[NIM EC2 runtime record](EC2-NIM-runtime.md). This document does not supersede
their pending owner approvals or claim that all of #16 is complete.

## First resolve the existing-host and budget conflict

The recorded existing **g6e.2xlarge `i-0644c26b23cb08d2a` in us-east-2 is STOPPED**,
with **300 GiB encrypted gp3** retained. This is a paid optional NIM evaluation
host, not the original T4 baseline. Nothing here queries its live state, starts,
imports, resizes, terminates or modifies it. The source record's final state is
not a new live AWS observation. Its four-hour transient in-host timer is not a
durable external two-hour watchdog or a monthly ledger.

| Profile | Compute at 20 hours | Persistent storage planning assumption | Consequence |
| --- | ---: | ---: | --- |
| Original g4dn.xlarge / 100 GiB total | $10.52 at recorded $0.526/h | $8/month at assumed $0.08/GiB-month | Separate $50/month, 20-hour baseline |
| Optional g6e.2xlarge / existing 300 GiB | $44.84 at recorded $2.24208/h | $24/month at the same assumption | About $68.84 before other costs: exceeds $50 |

Rates are historical evidence/planning assumptions, not a current quote. EBS
continues billing while stopped; snapshots, retained replacement volumes,
endpoints, egress, telephony and taxes consume additional budget. Keeping 300 GiB
and adding the 100 GiB baseline would mean 400 GiB/$32 storage alone. Neither
stopping compute nor deleting this stack makes retained disks free. The template
does not allocate an Elastic IP or any public IPv4; the ADR's address allowance
does not authorize an address here.

**Required consolidated owner decision**, recorded outside secrets:

1. Select **reuse-existing** (preferred to a duplicate) and explicitly revise
   budget/storage/hours and model-rights gates, or approve **replace-after-retirement**
   with evidence/cache export and a separate authorized retirement plan.
2. Record region, AMI publisher/build/hash review, sizing, deployment and service
   roles, operational owner, external two-hour stop/controller and 20-hour monthly
   accounting evidence, and a costed retention/cleanup decision.
3. Use a reviewed least-privilege assumed role, **never root or an IAM user**.

The workflow recognizes reuse only to stop with instructions: it has **no
import/restart/reconcile implementation**. There is no `allow-duplicate` switch.
Creation scans all enabled regions and blocks on any existing G/P/VT/DL/Inf/Trn
accelerator instance, including **stopped, stopping and shutting-down** hosts.
Thus the recorded NIM host must block creation if it remains present. This
deliberately conservative policy also blocks unrelated accelerator hosts; review
consolidation rather than weakening it. It cannot discover resources in another
account or replace account-wide policy enforcement.

## Template coverage and prerequisites

[CloudFormation](../infra/shared-runtime.yaml) creates exactly one x86 GPU EC2
host, security group, instance role/profile, and attached model cache. It reuses
explicit **VpcId/SubnetId/AZ**; it creates no VPC, NAT, ALB, Internet gateway,
endpoint, DNS record, proxy, public database or second inference worker.

- Default type **g4dn.xlarge**; optional **g6e.2xlarge** requires its own owner
  cost/capacity approval. No autoscaling/Spot/size fallback.
- Pinned explicit AMI, expected Docker version and exact APT package version;
  no automatic latest-image or package-version lookup. Confirm the AMI's minimum
  root snapshot size before selecting disk sizes. Default storage is **40 GiB
  deletable root + 60 GiB retained cache = 100 GiB**, not 100 GiB plus a root disk.
- IMDSv2 mandatory, metadata hop limit one, encrypted gp3 root with explicit
  **DeleteOnTermination=true**; OS shutdown stops the host.
- No SSH key, **zero ingress including 443**, no public IP. App/Ollama/inference
  must stay on the private bridge/loopback; no workload is launched here.
- HTTPS-only security-group egress is **not hostname filtering**. VPC resolver
  DNS rules are not enforceable by security groups; resolve DNS/time and egress
  policy in the network review. Current APT sources must work over the approved
  network (for example reviewed HTTPS repositories/private mirrors).
- Existing private SSM/ssmmessages connectivity with private DNS and endpoint
  security-group ingress from this host, plus separately approved bootstrap
  package reachability, are prerequisites. Endpoints/egress have costs. A private
  subnet without endpoints or a reviewed existing egress path **will not bootstrap**.
  The workflow checks subnet VPC/AZ and disabled automatic public addresses, not
  route tables, DNS, endpoint policies or destination hostname enforcement.
- Minimal modern SSM agent/channel permissions plus **GetParameter for exactly
  PREFIX/runtime-env**; no GetParametersByPath, S3, EC2 writes or model registry
  access. Use a current SSM agent with ssmmessages support (3.3.40.0 or later).
  Four message-channel APIs and UpdateInstanceInformation require `Resource:*`;
  this is not a wildcard administrative grant. Operator StartSession permissions
  must separately target the chosen host and approved SSM documents.
- Optional customer-managed Parameter Store KMS key: decrypt only that ARN,
  through regional SSM and with the exact parameter encryption context. Otherwise
  use the regional SSM managed key and its reviewed key policy. The template does
  not create a key, parameter or secret value. Cache/root use account EBS defaults
  with explicit encryption.

### Bootstrap and protected configuration

User-data targets a **new Ubuntu 24.04 x86_64 GPU AMI** with functioning driver,
NVIDIA Container Toolkit/runtime, AWS CLI v2, Python 3, filesystem tools and an
active modern SSM agent. It checks these rather than unpinning/replacing the
NVIDIA driver, toolkit or CUDA libraries. It installs the **exact** supplied
Ubuntu docker.io package only when Docker is absent, verifies the server version
and NVIDIA runtime registration, and otherwise fails visibly. Existing daemon
configuration is not rewritten or restarted. AMI compatibility, registry/repo
availability and actual GPU container access remain unverified until separately
authorized provisioning; a version check is not a model smoke test.

It creates separate non-login **therfour-runtime** and **therfour-bench** users
with private work/cache directories. Neither joins the root-equivalent Docker
group. A later reviewed launcher must set application/benchmark UID/resource
limits and enforce exclusive windows; these users alone do not sandbox jobs.

Model cache attaches as a separate encrypted gp3 volume, waits a bounded time
for its EBS device, formats only a blank/signature-free disk, checks ext4 and
mounts by UUID under `/srv/therfour-models` with nodev/nosuid/noexec. There are no
automatic model downloads, source clones, NGC pulls, license acceptance or
application starts. Persist only approved model/corpus data there; keep live
audio/transcripts off disk.

The root-only `therfour-fetch-config` helper is **installed but not invoked**.
After authorization, it reads the one SecureString into memory and atomically
replaces a root-owned mode-0600 protected dotenv under a mode-0700 directory on
the encrypted root volume. It rejects a plaintext String, suppresses AWS output
and exception details, and does not put values in command arguments, user-data,
template parameters or stdout. The caller must not enable AWS debug/wire logging,
shell tracing or content/session capture. Host root/SSM administrative sessions
can still read the file; this is not a defense against compromised host root.
Local host root for protected writes is distinct from the **forbidden AWS root
account deployment identity**. Do not source untrusted dotenv as shell code or
log rendered Compose configuration. No runtime service receives it automatically;
configuration schema, credential rotation and reviewed launcher integration are
remaining work. The synthetic sandbox overlay deliberately blanks provider keys.

### Dependency and workload boundary

The actual [Dockerfile](../Dockerfile) pins torch/torchaudio 2.5.1 CPU in its
base, with [CUDA user-space pins](../requirements-cuda.txt) in its GPU stage;
that does not replace the host driver. [Application requirements](../requirements.txt)
are not a complete locked deployment manifest.
[Benchmark extras](../requirements-bench.txt) include application requirements
and F5/Piper; [optional CUDA F5 pins](../requirements-f5-cuda.txt) require their
separately matched cu124 torch pair. Run them in a reviewed isolated benchmark
image/venv, not by upgrading the running application or host CUDA stack.

[Base Compose](../docker-compose.yml) uses latest Ollama and public port mappings;
it must not be launched unchanged as this private runtime. The
[GPU overlay](../docker-compose.gpu.yml) opts into devices, and the
[sandbox overlay](../docker-compose.sandbox.yml), applied last with Compose
2.24.4+, removes public model access and bounds CPU/RAM/PIDs/logs. None of those
files is changed here. A later manifest must pin images/artifact hashes/licenses,
explicitly map the retained cache into all relevant bind/named volumes, and
validate a small Whisper/approximately-3B/Piper set on the chosen host. The default
35B GGUF is not T4-certified. Cache directories here do not automatically relocate
Docker's existing named volumes. Do not infer simultaneous NIM residency or real
inference from prior synthetic client tests.

## One-command workflow (not executed against AWS)

Run the [shell workflow](../scripts/shared_runtime_infra.sh) with Bash; execute
permission is not required. Local prerequisites: Bash, jq, AWS CLI v2 for
cloud actions and cfn-lint on PATH for validation/plan/create. Local validation
does not use AWS credentials or call `validate-template` remotely. Install a
pinned cfn-lint in a development environment, not into application dependencies.

Actions: `bash scripts/shared_runtime_infra.sh validate`, or the same command
with `plan OWNER_REVIEW_JSON`, `create OWNER_REVIEW_JSON`, or
`delete OWNER_REVIEW_JSON`. These are operator documentation, not authorization
to run create/delete now. `plan` is a read-only preflight, **not** a CloudFormation
change set, cost estimate, drift detection or deployment preview. No change set
is created as a side effect. There is no update action.

The non-secret local JSON object must contain:

| Key | Required value |
| --- | --- |
| region | us-east-2, explicitly approved; CLI defaults are ignored |
| stack_name | Unique approved stack name |
| deployment_role_arn | Exact reviewed IAM role ARN; caller must already assume it |
| cloudformation_role_arn | Pre-existing reviewed service role ARN in the same account |
| owner_decision | reuse-existing or replace-after-retirement |
| parameters | Object of CloudFormation parameter names to **string** values |
| create_confirmation / delete_confirmation | Exact stack name for the respective explicit write |

Parameters required for plan/create: **ApprovedRegion**, **ConsolidatedOwnerDecision**
(replace-after-retirement for a new stack), **OwnerApprovalReference**,
**BudgetRetentionApprovalReference**, **ExternalControlsEvidence**,
**NetworkApprovalReference**, **VpcId**, **SubnetId**, **SubnetAvailabilityZone**,
**AmiId**, **DockerPackageVersion**, **ExpectedDockerVersion**, **SecureParameterPrefix**.
The four approval/evidence references must be at least eight characters.
Optional parameters use template defaults: **InstanceType**, **RootDeviceName**,
**RootVolumeGiB**, **CacheVolumeGiB**, **ParameterKmsKeyArn**. Unknown keys are
rejected. References use simple non-secret identifiers/paths, not free-form
credentials or account records; do not check a real account/root ID or review
configuration into Git. Tests use synthetic IDs only.

The workflow rejects root/users/other roles, checks the exact role path, requires
the approved region, inventories all enabled regions with pagination left on,
rejects malformed/unreadable inventory, verifies subnet VPC/AZ/public-IP policy
and AMI x86_64/HVM/EBS/root-device identity, then repeats the accelerator scan
immediately before create. Capacity, AMI provenance and actual least privilege
cannot be proven by these checks. Review the referenced role policies, not just
their names. There is still a scan/create race: **external exclusive provisioning
and IAM/SCP restrictions are required**, not implemented by a local script.

The deployer needs read-only STS identity, IAM GetRole for that exact role,
EC2 region/instance/subnet/image inventory (all enabled regions), targeted
CloudFormation create/describe/delete/wait permissions and **iam:PassRole only
for the approved CloudFormation service role with PassedToService=cloudformation.amazonaws.com**.
No broad administrator policy, self-escalation, direct RunInstances/StartInstances
or IAM mutation belongs on the deployer. A separately managed, least-privilege
CloudFormation service role must restrict EC2/IAM/profile/volume/SG actions to the
reviewed stack, pinned AMI, allowed types, region/tags and instance role; bound
role creation/policies and PassRole to EC2 explicitly. Review permissions
boundaries/SCPs and deny bypassing the external start/provisioning controller.
This template does not manufacture its own deployment authority.

Creation waits for stack completion, but has **no cfn-signal/CreationPolicy**:
CloudFormation success does not prove bootstrap completion, SSM online, cache
mount, secret injection or inference readiness. Investigate cloud-init privately
and confirm the local bootstrap marker plus actual health before any workload.
Failed creation uses rollback deletion; a created retained cache may still remain
paid even after rollback. Never retry by silently creating another host/cache.

Deletion requires explicit stack-name confirmation, the exact reviewed service
role, and source/owner-approval tags on the named stack. It does not import,
delete or stop the existing NIM instance. Root disk data is intentionally deleted;
**ModelCache remains paid**. Export approved evidence first; record its volume ID,
size, owner, expiry and separate approved final-delete decision. No automatic
snapshots or unbounded retention. Reattaching/importing a retained cache on a
replacement is a separate reviewed procedure, **not built into this new-stack
workflow**; recreating this template allocates another paid cache. Do not use
routine `down -v` or assume cache retention covers root results/configuration.

## Identity and guardrail templates (source-only, 2026-12-02)

Two more templates are authored and cfn-lint clean; **neither has been applied**.

- [shared-runtime-identity.yaml](../infra/shared-runtime-identity.yaml): an
  administrator applies it once to create `therfour-shared-runtime-deployer`
  (named non-root principal, MFA, no instance start, write-only
  `PREFIX/runtime-env`, `CreateStack` only with the CloudFormation role) and
  `therfour-shared-runtime-cfn` (EC2/IAM actions limited to Ohio and the stack's
  `${RuntimeStackName}-*` names). Residual risk: the CloudFormation role can attach
  inline policies to roles with that name prefix, so review every template change
  before creating a stack; a permissions boundary is not yet enforced.
- [shared-runtime-controls.yaml](../infra/shared-runtime-controls.yaml): $25/$40/$50
  actual-spend email alerts (not a cap), a status-check alarm, a scheduler role
  that can only stop the one host, and an opt-in daily backstop stop. The budget
  filters on the `therfour:source` tag, which must be **activated as a cost
  allocation tag** or it reads $0. See "Ledger, retention, monitoring and log
  redaction" below for the ledger event log (added to this template, undeployed)
  and the separate monitoring template.

Read-only AWS check on 2026-12-02 (account identity is still **root** after
`aws login`, so the create path correctly refuses to run):

- Three stopped accelerator hosts exist in us-east-2: a `g4dn.xlarge`, a
  `g4ad.xlarge` and the `g6e.2xlarge` NIM evaluation host. The one-host guard
  blocks creation until one is chosen for reuse or retirement.
- Only the default VPC exists (public subnets), no `/therfour` SSM parameter, no
  budget, no CloudFormation stack. On-Demand G/VT quota is 8 vCPUs.
- Twilio credentials cannot be injected yet: no parameter exists, `project.env` was
  empty on disk, and no non-root identity or domain is approved.

## Applied to AWS (2026-12-08, host never started)

Applied by the administrator in account `579920977469`, us-east-2 only:

- IAM user `therfour-operator` (assume-only) and stack
  `therfour-shared-runtime-identity` (deployer and CloudFormation roles,
  `RequireMfa=false` because an unattended agent cannot supply MFA; redeploy with
  `true` to re-enable).
- SecureString `/therfour/shared-runtime/runtime-env` (version 1) holding only
  `TWILIO_ACCOUNT_SID` and `TWILIO_AUTH_TOKEN`.
- Stack `therfour-shared-runtime-host-access`
  ([shared-runtime-host-access.yaml](../infra/shared-runtime-host-access.yaml)): role
  and profile `therfour-shared-runtime-host` (SSM agent plus `ssm:GetParameter` on
  that one parameter). Associated with the existing **stopped** `g4dn.xlarge`
  `i-0ba0f00b374c999de`, which is also tagged `therfour:source=shared-runtime-infra`.
  The association shows `associating` until the host next starts.
- Stack `therfour-shared-runtime-controls` for that host: budget, alarm and an
  SNS topic to engineering@nikkyhealth.com. The email subscription is confirmed
  and the `therfour:source` cost-allocation tag was activated on 2026-12-09. The
  budget only sees resources carrying that tag, so the host's two EBS volumes
  (100 GiB and 40 GiB gp3) were tagged too; tagged cost data can lag by up to a day
  and the budget read $0 immediately after activation. Alerts are notifications,
  not spending caps. Tag any new volumes or snapshots, or they are invisible to it.
- Same controls stack, added later on 2026-12-08: an external **session watchdog**
  (EventBridge rule on the host entering `running` -> Step Functions Wait 7200 s ->
  `ec2:StopInstances`, SNS alert if the stop fails). The stop call was exercised with
  the workflow role against the already-stopped host (no-op); the trigger itself is
  unvalidated until the host first starts. A restart inside an earlier timer's window
  can be stopped early by that older timer, which fails safe. There is still no
  20-hour/month ledger.

Still unvalidated: instance boot, SSM connectivity, parameter retrieval on the
host, the model cache, any telephony call. Twilio is a **Trial** account with no
owned or verified numbers. `TELEPHONY_PUBLIC_ORIGIN`, approved callers and any
public HTTPS endpoint are not configured.

## Ledger, retention, monitoring and log redaction (source-only, not deployed)

Authored and unit-tested locally; none of it is deployed and nothing was run
against AWS or the host.

- **20-hour monthly ledger.** The controls template adds a rule that records every
  EC2 state change of the host to `/aws/events/therfour-host-state` (90-day
  retention). [usage_ledger.py](../app/services/usage_ledger.py) pairs
  running/stop events into UTC-month intervals (open intervals count to now,
  boundary-crossing intervals are clipped). [runtime_ledger.py](../scripts/runtime_ledger.py)
  offers `status`, `check-start` (exit 0 only if allowed) and `arm-stop` (creates a
  one-shot Scheduler stop with `StopSchedulerRole` at the earlier of 2 h and the
  remaining allowance). It **fails closed** (exit 2) on any log/EC2/parse error,
  an unpaired or future-dated event, an unknown state, or disagreement between the
  log and the live EC2 state; flags cannot loosen the 20 h / 2 h limits. Run
  `check-start` then `arm-stop` before every start. Limits: it is a cooperative
  external check, not an IAM start denial, so a start that skips it is only bounded
  by the watchdog and budget alerts; `--carry-in-hours` must be set to this month's
  usage that predates the event log (first deployment month only); the operator
  role needs `logs:FilterLogEvents`, `ec2:DescribeInstances` and
  `scheduler:CreateSchedule` (+ `iam:PassRole` on the scheduler role), which are not
  yet granted.
- **Retention.** [prune_artifacts.py](../scripts/prune_artifacts.py) is dry-run by
  default: logs `--max-age-days 7 --max-bytes 0`, synthetic artifacts
  `--max-age-days 30 --max-bytes 1073741824` (oldest first). It deletes only regular
  files under explicit non-symlink roots, never follows symlinks, skips files
  modified in the last 300 s and exits 3 if active files keep the total over the
  cap. It is not scheduled; run it from the runbook or a host timer once approved.
- **Monitoring.** [cloudwatch-agent.json](../config/cloudwatch-agent.json)
  (namespace `Therfour/SharedRuntime`: CPU, memory, disk `/` and
  `/srv/therfour-models`, network, NVIDIA GPU) and
  [shared-runtime-monitoring.yaml](../infra/shared-runtime-monitoring.yaml)
  (dashboard; disk 80% warning / 90% critical, memory, CPU and GPU-memory alarms).
  The host-access template gains `cloudwatch:PutMetricData` limited to that
  namespace (not yet applied to the deployed stack). The agent still has to be
  installed on the host. The 90% alarm notifies; it does not itself stop downloads.
- **Log redaction.** [redaction.py](../app/core/redaction.py): application logs no
  longer include caller or assistant text, transfer destinations or PSTN metadata
  values unless `LOG_CALL_CONTENT=true` (default false; keep off). The app writes
  no recordings or transcripts; tests assert both.

## Public edge: CloudFront with a VPC origin (deployed 2026-12-10)

[shared-runtime-edge.yaml](../infra/shared-runtime-edge.yaml) gives Twilio a
stable `https://<id>.cloudfront.net` hostname (and `wss://` on the same host for
media streams) without a domain, certificate or public host IP.

**Decision (2026-12-10, owner):** testing uses the default CloudFront hostname.
No custom domain is used, so there is no ACM certificate, no `us-east-1` region
exception and no DNS change at Porkbun or for `nikkyhealth.com`. `hcavra.com` and
`nikkyhealth.com` stay unused for this sandbox. This resolves the domain question;
the origin still does not exist until the edge stack is created.

**Applied 2026-12-10 (root session, owner-approved live window):** the host was
started at 10:29:35Z (the 2-hour watchdog execution started, so its trigger is now
validated; SSM went Online). Before the start its security group was replaced with
`sg-00e72f57c70ca7383` (`therfour-shared-runtime-host`: no ingress, TCP 443 egress),
because the host receives a public IP on start and the old `launch-wizard-2` allowed
22 and 8787 from anywhere. Stack `therfour-shared-runtime-edge` is `CREATE_COMPLETE`
with `DistributionEnabled=true`; the origin is `https://d2um5kkeq7l02a.cloudfront.net`
(distribution `EKVGP6QAEXFA7`, VPC origin `vo_1yJnwo5dI2eEJU7woBsCak`), and the
only ingress is TCP 8000 from the CloudFront origin-facing prefix list. The VPC origin
was accepted although the host is in a default-VPC public subnet with a public IP.
Nothing listens on port 8000 yet: the origin returns 504 and HTTP viewers get 403
(HTTPS-only). `TELEPHONY_PUBLIC_ORIGIN` is not set and the Twilio webhook is not
configured. `launch-wizard-2` is unattached but still exists.

- Resources: one ingress rule (CloudFront origin-facing prefix list, app port
  8000 only), one VPC origin targeting the host instance (HTTP only), one
  pay-as-you-go distribution (HTTPS-only viewers, caching disabled, all viewer
  headers forwarded so `X-Twilio-Signature` and WebSocket upgrades work,
  `PriceClass_100`). `DistributionEnabled` defaults to `false`.
- Cost: the always-free tier (1 TB out, 10M requests a month) covers this
  workload. The flat-rate Free plan has no VPC origins and Business is $200 a
  month, so use pay-as-you-go. Origin fetches, including VPC origins, are free.
- Preconditions: the host must be **running** and active to create the VPC origin
  (up to about 15 minutes), and the host subnet must be private (no route to the
  internet gateway). The deployer and CloudFormation roles currently have no
  CloudFront permissions.
- Deploy parameters: `InstanceId`, `HostPrivateDnsName`, `HostSecurityGroupId`,
  `CloudFrontPrefixListId` (`aws ec2 describe-managed-prefix-lists --filters
  Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing`;
  `pl-b6a144df` in us-east-2).
- This adds the first ingress to the host. It is limited to CloudFront
  origin-facing addresses on one port; the application still verifies Twilio
  signatures and applies the approved-caller policy.
- Then set `TELEPHONY_PUBLIC_ORIGIN` to the `PublicOrigin` output and configure
  the Twilio voice webhook; do neither before the origin exists.
- Finding (2026-12-08): the host uses console-created `launch-wizard-2`
  (`sg-03bc819b3fb84e1b6`), which allows 22 and 8787 from `0.0.0.0/0`. The host
  has no public IP so this is not currently reachable, but it must be replaced
  by a managed no-ingress group before any public IP or edge is added.

## Local test evidence and acceptance still unchecked

[Tests](../tests/test_shared_runtime_infra.py) parse template semantics and run
the actual Bash workflow against an allowlisted fake AWS executable. They test
root/role/region and missing approvals, stopped/active GPU hosts across regions,
unreadable/malformed inventory, invalid subnet/architecture, repeat-scan races,
read-only plans, explicit create/delete confirmation/ownership and retained-cache
deletion behavior. Extracted secret-helper tests exercise mode 0600, atomic
replacement, error suppression and preserving the previous file on failure.
They do **not** execute user-data, contact AWS or start containers/models.

Recorded local run: cfn-lint 1.43.1, Bash syntax validation and **45 CPU-safe
tests passed** (one pre-existing audioop deprecation warning). The linter was
installed only into the configured local development venv. No cloud validation
or provisioning/teardown result is claimed.

Unchecked issue #16/#17 acceptance gates:

- [ ] Owner consolidated reuse/retirement decision, revised budget/retention,
  approved region and actual least-privilege deployment/service identities.
- [ ] ADR review/merge; clean non-root provisioning, SSM/bootstrap/mount evidence,
  and authorized teardown with retained paid resources inventoried.
- [ ] Actual external **two-hour** stop watchdog surviving host failure/restarts,
  **20-hour monthly running-time ledger**, fail-closed starts and bypass denial.
  The ledger CLI and event log are authored (see above) but undeployed and
  unexercised against AWS; bypass denial (IAM start denial) is not implemented.
- [ ] Host-wide call/benchmark exclusion integrated and validated on the host,
  readiness/drain/reopen and caller-disconnect semantics. This IaC does not
  implement or certify any concurrent application work on those controls.
- [ ] Reviewed DNS/time/egress/endpoints and TLS origin/domain. There is deliberately
  no 443 exposure parameter. Future ingress needs a reviewed CIDR policy **and**
  TLS-origin approval, authenticated restricted routes and a new reviewed change;
  no invented fixed Twilio media CIDRs or generic all-route proxy.
- [ ] Model/license and data-use approval, immutable artifact manifests, isolated
  benchmark environment, disk/VRAM fit and observed device/fallback evidence.
- [ ] Real secret rotation/launcher integration, safe telephony/live synthetic
  calls, interruption/transfer/failure tests; synthetic tests are not live evidence.
- [ ] $25/$40/$50 alerts, CPU/RAM/disk/network/call/GPU monitoring, disk 80% warning
  and 90% admission stop, seven-day log export retention, 30-day/1-GiB report
  cleanup and explicit volume/snapshot/address cleanup. The pruning script,
  agent config and monitoring template exist but are unscheduled/undeployed;
  volume/snapshot/address cleanup remains a policy.
