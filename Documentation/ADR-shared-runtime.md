# ADR: EC2-only baseline for the shared Therfour sandbox

- Decision issue: [#15](https://github.com/argus1/Therfour/issues/15)
- Date: 2026-11-30
- Status: EC2-only baseline confirmed by owner; ADR produced locally, pending review and merge.
- Budget input: $50/month and 20 total EC2 running hours/month, interpreting the owner's "$50/ 20hrs" response to the monthly-budget question. Confirm the period if a different cadence was intended.
- Provisioning authorization: none. This record does not authorize creating resources.

## Decision

Use **EC2-only** for the initial application and benchmark runtime. Run the
application, Ollama, model caches, and benchmark workloads on **one shared,
x86_64 GPU EC2 host**, not separate always-on instances. Lambda is not required
for the baseline; revisit it only for a demonstrated control-plane need.

Propose Linux On-Demand `g4dn.xlarge` in **us-east-2 (Ohio)**. Ohio is a verified
quota candidate, not an owner-approved deployment region or a capacity reservation.
Final instance sizing remains subject to a combined model-memory smoke test.

Benchmarks and interactive call validation must use exclusive execution windows
initially. Drain calls and unload competing models before GPU benchmarks; do not
claim simultaneous inference fits the GPU merely because each model fits alone.
The 20-hour allowance includes bootstrapping, model warm-up, calls, and benchmarks.

## Rationale and alternatives

- [EC2 readiness](EC2.md) identifies G4 as the local CUDA benchmark path; T4g has no GPU.
- [Call routes](../app/api/routes/calls.py) maintain live Media Stream WebSockets,
  and [CallSession](../app/services/telephony.py) holds per-call state in process.
- [Base Compose](../docker-compose.yml) already colocates app and Ollama with
  persistent volumes; [GPU Compose](../docker-compose.gpu.yml) opts both into GPU access.
- **Lambda-only rejected for this baseline:** it does not supply the local NVIDIA
  GPU runtime required by these CUDA benchmarks, and the current WebSocket/session
  implementation is not a stateless Lambda handler.
- **Hybrid deferred:** Lambda could later schedule or coordinate EC2 work, but
  adding a function now does not remove the GPU host and introduces another
  deployment/security surface without a demonstrated requirement.
- **Separate app/benchmark hosts rejected initially:** duplicate capacity conflicts
  with the consolidation goal and a 20-hour sandbox budget.

Tradeoffs: warm model caches and minimal application changes versus a single point
of failure, no service outside booked windows, interrupted calls on host shutdown,
and the need to serialize GPU-heavy work. This is not a high-availability design.

## Cost envelope

Read-only AWS Pricing API lookup on 2026-11-30 confirmed the Ohio Linux shared
On-Demand `g4dn.xlarge` rate of **$0.526/hour** (no Savings Plan or free-tier assumption).

| Component | Planning assumption | Monthly estimate |
| --- | --- | ---: |
| GPU host | 20 hours × $0.526 | $10.52 |
| Persistent gp3 storage | 100 GiB × assumed $0.08/GiB-month | $8.00 |
| Retained public IPv4 | 730 hours × assumed $0.005/hour | $3.65 |
| Fixed subtotal | Compute plus storage and address | **$22.17** |
| Unallocated allowance | $50 minus fixed subtotal | **$27.83** |

Storage and IPv4 rates are planning assumptions to revalidate before provisioning,
not prices verified in this session. A 744-hour month raises IPv4 to $3.72 and the
subtotal to $22.24. Stopping EC2 does **not** stop EBS or retained IPv4 charges.
The remaining allowance must cover telephony/number rental, DNS/domain costs,
logs, artifact storage, data transfer, any snapshots, taxes, and contingencies;
it is not a quote for those services. Phone provider and usage remain unspecified.
Do not add an always-on NAT gateway, load balancer, or second host without a new
cost review. At 730 running hours, compute alone would cost $383.98.

Required implementation guardrails: one runtime host maximum, one benchmark job
maximum, booked start/stop windows with a maximum-session watchdog, and a tracked
20-hour monthly runtime allowance. Budget alerts are notifications, not a hard
spending cap. Schedule, watchdog, and billing controls are **not implemented**.

## Verified blockers and missing information

1. **Region:** owner must confirm Ohio, including latency/data-residency suitability.
   All 17 enabled regions were queried for EC2 quota `L-DB2E81BA`: Ohio has **8
   vCPUs**; the other 16, including Virginia, have **0**. Ohio had no pending,
   running, or stopping G/VT instances at inspection. `g4dn.xlarge` requires **4
   vCPUs** and is listed in `us-east-2a`, `us-east-2b`, and `us-east-2c`. Quota and
   offerings do not guarantee immediate capacity; no launch was attempted.
2. **Access:** the current AWS CLI session is root. Establish a least-privilege
   deployment role/session before provisioning; do not use root for automation.
3. **Scheduling:** the budget/hours are supplied, but timezone, booking mechanism,
   per-session timeout, and operational owner remain unspecified.
4. **Capacity:** verify selected LLM/STT/TTS models against 16 GiB host RAM and
   16 GiB T4 VRAM, disk requirements, and warm-up time on the actual EC2 target.
5. **Telephony:** provider/number, permitted test destinations, domain/TLS, signature
   verification for webhook/WebSocket upgrades, ingress limits, and safe routing
   must be specified and implemented before public exposure. The inspected call
   routes do not implement these ingress controls; the Compose ports are not a
   hardened public deployment. Keep model-serving ports private.
6. **Operations:** persistent/ephemeral boundaries, secrets injection, telemetry,
  retention limits, and handoff/runbook details are now defined in the
  [topology/handoff](shared-runtime-topology.md) and
  [operations runbook](telephony-sandbox-runbook.md). Their deployment/enforcement
  still requires #16/#17 implementation and evidence.

## Detailed design and telephony follow-up

The [shared topology](shared-runtime-topology.md) defines the one-host design,
exclusive workload modes, persistence/secrets boundaries, capacity/lifecycle
policy, security, observability and retention. The [telephony evaluation](Telephony-evaluation.md)
recommends Twilio for the fastest existing-code E2E and Asterisk/Linphone for a
future private open-source path. Neither provider choice nor public deployment
is owner-approved merely by documenting the recommendation.

The [private Compose profile](../docker-compose.sandbox.yml) is a locally tested
synthetic-only preparation step: no provider credentials, app bound to loopback,
Ollama not host-published, bounded resources/logs. It is not a working public
telephony security boundary, call/benchmark lock or cloud stop controller.

## Follow-on ownership and completion boundaries

- [#16](https://github.com/argus1/Therfour/issues/16): IaC, least-privilege access,
  networking, model storage/bootstrap, job exclusion, lifecycle and budget controls.
- [#17](https://github.com/argus1/Therfour/issues/17): deployment, safe telephony
  endpoint, real scripted-call validation, shared-host benchmark and operations evidence.
- This ADR is not merged. The separate "ADR is merged" acceptance criterion stays
  unchecked. No AWS resources, quota changes, or live calls were made.
