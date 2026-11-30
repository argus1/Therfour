# Shared runtime topology and implementation handoff

Design for [#15](https://github.com/argus1/Therfour/issues/15), 2026-11-30.
Baseline: [EC2-only ADR](ADR-shared-runtime.md). Budget: $50/month and 20 total
host running hours/month. **Design complete for review; AWS deployment, enforcement
and real-call acceptance are not complete.** Ohio remains a proposed region to
confirm with the owner before deployment; all region-specific identifiers must be
parameters, not inferred from the current AWS CLI default.

## One host, two exclusive workload modes

```text
Twilio test caller -> provider -> HTTPS/WSS 443 -> TLS proxy -> app:8000
                                                           -> ollama:11434
                                      one shared GPU EC2 host
                                      persistent encrypted EBS
operator -> SSM -> call-validation OR benchmark window (exclusive)
optional later: private Linphone -> Asterisk -> implemented media adapter -> app
```

The provider, caller and optional softphone are external endpoints, not additional
always-on inference instances. No Lambda, ALB, NAT gateway, public database,
separate inference host, or benchmark worker is required. Shared hosting is
mandatory; parallel GPU models are not assumed to fit. Asterisk is an optional
profile on the same host only after its implemented adapter is live-validated
and capacity checked; see [private Asterisk setup](Asterisk.md).

### Compute and isolation policy

- Proposed initial class: Linux x86_64 `g4dn.xlarge`, On-Demand, one T4/16 GiB
  VRAM, 16 GiB host RAM, four vCPUs. One instance maximum; no autoscaling.
- Baseline validation models: Whisper `small`, an explicitly staged small
  quantized LLM (approximately 3B class), and Piper. Pin artifact hashes/licenses
  in the deployment manifest. The default 35B-class GGUF configuration is **not**
  certified for this instance. Never silently substitute models in acceptance evidence.
- Application and Ollama CPU budgets: two vCPUs each, 6 GiB RAM each, no
  container swap, 512 PIDs each; leave roughly 4 GiB for OS/proxy/agents/cache.
  These are starting limits, not measured capacity. VRAM is shared, not partitioned
  by these settings. F5/CUDA experiments run only in exclusive benchmark mode.
- At most **one active call** or **one benchmark job**; no overlap. Ollama
  parallelism, loaded models and queue are capped at one in the private profile.
  These Ollama limits do not themselves enforce one call or benchmark exclusion.
- Implement a single host-wide ownership lock for both workload entry points.
  Entering benchmark mode rejects new calls, drains the active call (maximum five
  minutes), stops the app, and unloads/stops competing model services. Run the
  benchmark inside the same bounded host with one job maximum. Afterwards,
  restart the app and require inference-readiness verification before reopening
  ingress. On lock/watchdog failure remain closed; never start a second host.
- Burst policy: serialize/queue or reschedule within the existing 20-hour
  allowance. No automatic instance enlargement, Spot fallback, or parallel host.
  A larger model/instance requires a new cost and memory decision.

The opt-in [private Compose profile](../docker-compose.sandbox.yml) implements
local port, resource, log and credential guardrails. It **does not** implement the
host ownership lock, active-call admission, EC2 timer or monthly runtime ledger.

## Environment and data boundaries

| Data/component | Lifetime and location | Handling |
| --- | --- | --- |
| Root OS/containers/build scratch | Replaceable host/root disk | Rebuild from pinned image/manifest; do not rely on container writable layers |
| Model files and Ollama/HF caches | Persistent encrypted gp3 EBS, initially 100 GiB total allocation | Rehydrate from hashes; 80% disk warning, 90% prevents new jobs; clean images/cache deliberately |
| Chroma data and approved source corpus | Persistent encrypted EBS | Bind `data/chroma` and read-only `doclib`; verify actual RAG config paths before enabling |
| Synthetic reports and benchmark results | Mounted results/report directories | Maximum 30 days and 1 GiB aggregate, remove oldest non-active outputs first; export only approved artifacts |
| Runtime logs | Rotated local logs; optional budgeted CloudWatch | Three 10 MiB files/service locally; exports retained seven days; redact identifiers/content |
| Live call audio/transcripts | Memory only by default | No recordings or routine transcript export; synthetic data only in retained test evidence |
| Session state | In-process, ephemeral | Restart loses the call; no distributed state/recovery claim |
| Secrets | Private secret store -> protected host dotenv -> container environment | Never Git, images, user-data, benchmark outputs, `compose config` logs or issue comments |

On EC2 stop retain EBS and any retained Elastic IP; instance-store scratch is
disposable. Do not mount model data on instance-store as its sole copy. Snapshot
only approved non-sensitive state under an explicit retention/budget allocation;
no automatic unbounded snapshots. On teardown export approved evidence, explicitly
decide data retention, then delete paid volumes/snapshots/addresses when no longer
needed. Avoid `down -v` during routine stops or rollback.

### Configuration and secrets

Use a dedicated sandbox identity and EC2 instance profile, SSM operator access,
IMDSv2, encrypted storage, and least-privilege permissions scoped to this host and
the required parameter paths. No root deployment automation or long-lived AWS
keys in dotenv. Prefer SSM Parameter Store SecureString under a dedicated prefix;
inject only required values via an authorized startup step into a mode-0600 file
on the encrypted host. The private synthetic Compose profile deliberately blanks
Twilio credentials even if supplied by dotenv; credentialed telephony needs a
separate reviewed configuration, not removal of safeguards by accident.

Pin non-secret backend/model/version settings separately. Start with Piper and
local inference; an external F5/OpenAI endpoint is a different data-egress and
cost decision. The baseline Compose mounts models/results, while the private
overlay also mounts Chroma, doclib and simulation reports. Never describe default
Compose as a complete secrets manager or hardened public deployment.

## Telephony security boundary

See [evaluation](Telephony-evaluation.md) for wire contracts and Asterisk work.

### Twilio baseline (must be implemented before public use)

- Public ingress: TCP 443 to a host TLS proxy only, with valid domain certificate,
  HTTPS/WSS and correct upgrade handling. Backend app reachable only on loopback
  or a private container network; Ollama never host-published. No public SSH.
- Allow only POST `/calls/inbound`, POST `/calls/transfer-completed`, and WSS
  `/calls/stream` at the public edge; deny harness/report/Asterisk/model routes.
  Administrative `/health` is private. Do not blindly proxy every application URL.
- Twilio documents media connections from **any public IP**. Do not require an
  invented static Twilio media CIDR allowlist. Authenticate each webhook and
  WebSocket upgrade using `X-Twilio-Signature` and the exact configured external
  URL/form semantics. Trust proxy headers only from the known proxy. Missing or
  invalid signatures fail closed before creating a session; test URL/query tampering.
- Application allowlists: dedicated account/subaccount, approved test callers on
  initial signed webhook, and server-side binding of resulting call/stream IDs.
  Do not trust caller-supplied JSON identities alone. Private operator access is
  restricted to SSM/VPN peers; a caller-number allowlist is not a network ACL.
- Proposed admission limits: ten webhook/upgrade attempts per minute per source
  with burst five, plus one active call globally, five-minute call duration,
  bounded frames/queues and request bodies. Provider limits and source-IP limits
  supplement, not replace, global authenticated-call limits. Calibrate with real
  callback traces so legitimate retries are not accidentally blocked.
- Mandatory application-level deny for emergency numbers, all unapproved E.164
  destinations and SIP URIs; provider restrictions are defense in depth. Existing
  emergency-target bypass must be fixed and negatively tested before credentials
  are supplied. An approved test transfer may use only an explicitly controlled
  destination. Never test transfers by dialing an emergency/public support service.
- `DEBUG=false`; harnesses disabled; no consent/recording implied. Use a configured
  test-only opener such as "This is a non-production automated test, not a live
  support service." Verify it is actually played. Log authentication/admission
  decisions and correlation IDs, not tokens, full phone numbers or call content.

### Optional Asterisk mode

Private SIP peers over VPN only, authenticated endpoints, no anonymous calling,
no PSTN trunk, and explicit test extensions. SIP/TLS, RTP/SRTP port ranges and
codec/NAT settings must match the pinned PBX configuration, not generic open
port ranges. ARI, PBX UI and media connections stay internal. Use a separate
credential set and the implemented [native adapter](Asterisk.md), then prove
the pinned PBX with real SIP calls; protocol tests alone are insufficient.
Do not enable both provider profiles by default.

### Outbound scope

Permit only needed HTTPS model/artifact/OS registries during bootstrap, DNS/time
to approved resolvers, SSM/log/secret service endpoints, and approved provider API
and media destinations during sessions. Keep traffic between app/Ollama/PBX on
the private bridge. Security groups cannot enforce domain-based egress by
themselves; #16 must document resolved IP policy or a maintained egress proxy and
its cost, not claim hostname filtering from an unrestricted 443 rule.

## Lifecycle and cost controls

- On-demand, operator-booked sessions in **UTC**, initially a maximum of **two
  hours per session**; no automatic daily start and no 24/7 availability promise.
  Assign the actual operator before deployment. UTC/two hours are design defaults,
  not owner-provided calendar times; changing them must retain the monthly cap.
- Before starting, an external controller checks cumulative monthly EC2 running
  time against 20 hours and arms a one-shot managed stop schedule at the earlier
  of session deadline or remaining allowance. Include setup/warm-up time and
  unexpected running time. Refuse starts when usage cannot be established.
- Implement stop scheduling outside the workload host (for example EventBridge
  Scheduler calling EC2 StopInstances through a narrowly scoped role; no Lambda
  inference runtime required). An in-host watchdog alone cannot survive host failure.
  Deny normal operator starts bypassing the controller, and record break-glass
  usage. Scheduler execution is a required deployment gate, not implemented here.
- Gracefully close admission/drain calls before stopping, but the hard deadline
  overrides drain. Explicitly document caller disconnect behavior. Use stop, not
  hibernate; no hibernation support or pricing savings are assumed.
- Configure monthly alerts at $25, $40 and $50; alerts are not hard caps. Track
  phone charges separately. Enforce artifact/log retention and one-instance/job
  limits; review ongoing EBS/EIP costs even while compute is stopped.

## Observability contract

- Private `GET /health` checks app liveness/configuration only. It does not
  exercise models or prove readiness. Also check Ollama reachability/model load,
  a bounded synthetic STT/LLM/TTS turn, GPU visibility and disk headroom before
  opening a window. Store actual device/fallback observations, not settings alone.
- Capture CPU, RSS/container limits, disk bytes/inodes, network bytes/errors,
  NVIDIA VRAM/utilization/temperature, active calls, lock ownership, job count,
  session deadline/monthly usage and per-turn latency/fallback/error counters.
  Use the existing GPU telemetry sampler for the content-free GPU subset; host
  and call metrics/alert dashboards still need #16 implementation.
- Correlate app call/session/turn IDs with a benchmark run/window ID. Existing
  trace fields are useful but do not by themselves prove content redaction or
  backend latency tracing. Redact existing application logs before live testing.
- Alert/close admission on failed readiness, memory pressure/OOM, disk >=90%,
  missed stop deadline, missing telemetry, concurrent workloads, authentication
  failures and spend thresholds. Warning at 80% disk. Keep synthetic benchmark
  artifacts 30 days/1 GiB and logs seven days as above; raw real-call content off.

## Concrete handoff and completion boundaries

| Issue | Required implementation / acceptance evidence |
| --- | --- |
| [#16](https://github.com/argus1/Therfour/issues/16) | IaC/VPC/SG/SSM/IAM/encrypted storage, reviewed TLS/egress/secrets, bounded model bootstrap, host workload lock/admission, external stop/runtime ledger, retention and monitoring; prove clean provisioning/teardown without root |
| [#17](https://github.com/argus1/Therfour/issues/17) | Harden Twilio signatures/safe routing or configure and live-validate the implemented private Asterisk adapter, execute real scripted calls, interruption/transfer/failure tests, benchmark windows and capture reproducible evidence/runbook |

Detailed operation and acceptance sequence: [sandbox runbook](telephony-sandbox-runbook.md).
Review and merge the ADR separately; drafting this design does not satisfy the
ADR-merged acceptance checkbox. No AWS resources or live calls were created for
this design. Region/provider/number approval, least-privilege identity, staged
model hashes, domain/TLS and implementation evidence remain deployment gates.
