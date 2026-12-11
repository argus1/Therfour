# Telephony sandbox operations and validation runbook

Published for [#17](https://github.com/argus1/Therfour/issues/17), 2026-11-30.
Companions: [topology/handoff](shared-runtime-topology.md),
[telephony evaluation](Telephony-evaluation.md), [ADR](ADR-shared-runtime.md).

**Current scope:** private Compose configuration is implemented and regression
tested. Cloud infrastructure, public ingress authentication/admission and actual
provider calls are not validated. This is a preparatory runbook, not evidence that
the target environment is deployed or a new engineer can complete it in one session.
Do not expose the current unprotected application through a tunnel or public proxy.

## 1. Before starting (operator checklist)

- Name an operator and approve region (Ohio proposed), test provider/number or
  private SIP-only path, monthly 20-hour/$50 allowance and timezone (UTC default).
- Use a least-privilege AWS role, not root. Confirm instance ID, region and
  account locally without pasting credentials or full account identity into logs.
- Require completed #16 IaC/runbook before creating cloud resources. No
  provisioning command or template exists in this handoff yet; do not improvise
  a root/manual launch and report that as reproducible IaC.
- Confirm the external hard-stop schedule, remaining monthly runtime, one-host
  and one-job controls before any cloud start. Keep a cleanup operator available.
- On the target, use the [NVIDIA setup/validation](NVIDIA.md) and
  [CUDA compatibility profile](cuDNN-compatibility.md). Stage selected model files,
  hashes/licenses, Piper binary/config, and Ollama model config. The private
  6 GiB/container limits require a small model: the default 35B-class GGUF is not
  a certified baseline. Do not fetch models without space/time/cost approval.
- Protect the host dotenv (mode 0600, not committed). Never log expanded Compose
  configuration against a real secret-bearing dotenv. Keep build artifacts and
  models intact during rollback.

## 2. Private synthetic profile (no provider credentials)

Use Compose >=2.24.4. The file order is base, optional GPU, then sandbox **last**.
The last profile replaces the app's public binding with `127.0.0.1:8000` and
removes the host-published Ollama port. It deliberately overrides Twilio
credentials to empty strings and disables debug/harness/custom transfer settings.

From the repository root, an operator on a prepared host uses
`docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.sandbox.yml up -d --build`.
For CPU-only validation omit the GPU file, not the sandbox file. Do not treat
the profile as a TLS proxy, host firewall, credentialed provider deployment,
active-call limiter, or cloud auto-stop implementation.

Check `http://127.0.0.1:8000/health` from the host, or through SSM port forwarding;
never add a public port to make this private diagnostic reachable. A successful
health response reports configuration, **not** successful inference.

Run the existing two-turn synthetic validator inside the prepared app container:
`docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.sandbox.yml exec -T -e RAG_WAITING_AUDIO_ENABLED=false app python scripts/validate_local_audio_call.py --timeout 180 --output benchmarks/results/sandbox/local-audio.json`.
Use CPU file order when appropriate and explicitly document any larger CPU timeout.
The validator supplies no call SID and performs real model inference over an
in-memory Twilio-format transport. Output may contain **synthetic** transcripts;
do not use real callers or describe this as provider network acceptance.

## 3. Credentialed Twilio gate (blocked until implemented)

Use a separate reviewed provider configuration, not the synthetic profile that
intentionally removes credentials. Supply the test subaccount credentials via
the approved secrets path; configure the exact external HTTPS origin. Confirm:

1. Valid HTTPS/WSS 443 certificate and WebSocket upgrade; backend/model ports and
   administrative routes private; trusted proxy handling tested.
2. `X-Twilio-Signature` validation for both webhook POSTs and media upgrades;
   reject missing/invalid signatures, altered URL/query/body, wrong account and
   unapproved test caller. Do not assume a static media-server IP allowlist.
3. One-call cap, bounded frames/queues, rate limit and five-minute call timeout;
   second call rejected without allocating a second inference session.
4. An enforced sandbox transfer policy rejects emergency numbers and unapproved
   PSTN/SIP targets, including direct harness calls. Current empty custom
   allowlists **do not** block `911`/`988`; confirmation is not a sandbox deny.
5. A non-production opener is configured/played and only approved testers can
   enter. Recording/content retention disabled; raw content/tokens absent from logs.

Only after these tests pass, configure the dedicated voice number's incoming
webhook as POST `https://<approved-host>/calls/inbound`. It should return
`<Connect><Stream>` using `wss://<approved-host>/calls/stream`. If post-transfer
reopen is explicitly tested, its signed POST callback is `/calls/transfer-completed`.
No number purchase, registration, carrier call or emergency-service test is
authorized by publication of this runbook.

## 4. Alternative Asterisk/Linphone gate

Use a pinned supported Asterisk with `chan_websocket` and, for the chosen JSON
contract, version >=22.8.0 on the 22 LTS line. Keep SIP peers on VPN, ARI/media
and admin interfaces private, no PSTN trunk, no anonymous registration, and
explicit test-only extensions. Register Linphone as a SIP test endpoint.

The binary-audio/JSON-control adapter, ARI channel/bridge lifecycle, flush/mark
handling and safe mapped call control are now implemented and protocol-tested.
Follow the [Asterisk setup](Asterisk.md) and private PBX examples. Do not mistake
mocked protocol tests for live acceptance. Test caller/destination registration,
two-way audio, interruption, hangup cleanup and blocked non-test routes before
selecting this path for #17 acceptance. Post-transfer AI reopen is unsupported.

## 5. Scripted call and failure matrix

Record the actual provider/protocol, host/image/model versions and effective
backends. A real accepted call must produce audible responses for two harmless
scripted prompts, for example relaxation suggestions and a breathing exercise,
then process hangup without a leaked session. Verify actual STT, LLM/RAG when
enabled, TTS and outbound media, not just the provider's initial greeting.

Required additional cases: caller interruption/flush; denied emergency/arbitrary
transfer (mocked or locally rejected, **never dialed**); permitted transfer only
to a controlled test destination; fallback on model timeout; provider disconnect;
malformed/oversized frames; wrong signatures; second-call rejection; model-server
restart; call cleanup; and failed-readiness closure. Reopen after transfer is a
separate explicitly enabled test. Retain redacted IDs/outcomes, not real content.

## 6. Shared-host benchmark window

Reserve the same host; obtain the workload lock, close admission and drain calls.
Stop/unload competing models before a single bounded smoke benchmark using the
selected harness in [benchmark instructions](Inference-benchmarks.md). Do not run
an arbitrary default harness that downloads new models or starts parallel work.
Record harness, explicit workload/model arguments, deadline, memory/VRAM, exit
code and artifact paths. Enforce one job and reopen only after app readiness.

For this serialized design, availability outside call-validation windows is not
promised. Prove calls are rejected/drained rather than silently destabilized by
benchmarks, zero overlap, bounded resource use and recovery. No measured latency
SLO exists yet: capture baseline latency and agree a threshold before claiming
that the separate "SLO not violated" checklist subitem is satisfied.

## 7. Stop, rollback and teardown

- Close admission, drain/terminate the test call, stop benchmark/model processes,
  then use the same Compose files with `stop`. Use `down` only for container/network
  teardown; **not** `down -v`. Reconcile EC2 running time and stop the actual host
  with the approved controller before the hard deadline; stopping containers does
  not stop EC2 billing. Verify EC2 reaches `stopped` and the one-shot schedule is
  reconciled. Keep monitoring until stop is confirmed.
- Roll back by restoring a previously validated image digest and non-secret
  configuration/model manifest; keep volumes, re-run private readiness, then
  reopen only if all security gates still pass. No known-good cloud image digest
  is available yet: #17 must record the first successful version before rollout.
- For full teardown use the future #16 IaC deletion workflow after approving any
  retained evidence/data. Release unneeded Elastic IPs and paid volumes/snapshots;
  removing containers alone is not cloud teardown. Verify remaining paid resources.

## 8. Evidence index and remaining blockers

Store synthetic/redacted run metadata under `benchmarks/results/sandbox/<run-id>/`:
UTC times, issue/commit and image digest, protocol/provider, model hashes, region/
instance class, readiness results, scripted-call outcome, measured latency/device/
fallback/resource observations, benchmark command+exit+artifact paths, negative
security results, and start/stop/rollback outcomes. Credentials, full phone numbers,
real audio and real transcripts must not enter artifacts or issue comments.

Retain at most 30 days/1 GiB of synthetic artifacts; logs seven days with rotation.
Current validation covers Compose rendering, not launched container enforcement,
real inference on EC2, call quality, security gates or cloud billing controls.
Record each unavailable check as blocked, never as passed. See the latest issue
comments for the executed local test count and outstanding provider/region inputs.

## 9. First credentialed T4 deployment record (2026-12-10)

Host `g4dn.xlarge` (T4 16 GB, us-east-2c), Docker data-root and models on the
`/srv/therfour-models` ext4 volume (`defaults,nodev,nosuid,nofail`), SSM access
only, host security group with TCP 8000 ingress from the CloudFront prefix list
and TCP 443 egress only.

Deploy procedure: ship the source to `/srv/therfour-models/runtime/app-src`
(hash-verified), build the `.env` (mode 0600) on the host from the SSM runtime
environment parameter, then run, from that directory:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
  -f docker-compose.telephony.yml up -d --build
```

Never add `docker-compose.sandbox.yml` here: it blanks the provider credentials and
binds loopback. Because egress is 443 only, the host-local Dockerfile copy switches
the apt sources to https (not committed). Effective backends: Whisper `small` on
CUDA float16, Piper `amy`, Ollama `qwen2.5:3b` (RAG off).

Verified through the CloudFront edge: signature, account, caller, call-SID,
rate-limit and one-call negative tests; a scripted Twilio REST call from the
verified caller ID to the dedicated number reached the stream and produced two
STT -> LLM -> Piper responses, with call content redacted in logs
(`LOG_CALL_CONTENT=false`). The edge CloudFront Function allows only
`POST /calls/inbound`, `POST /calls/transfer-completed` and `GET /calls/stream`;
`/health`, `/docs` and `/openapi.json` return 403 at the edge (probe health on the
host through SSM instead).

After the provider's test warning and stream connection, the sandbox session
speaks a short introduction using the configured TTS backend. Caller speech can
interrupt it, as with other assistant audio. Verify it is audible on a real test
call; a successful webhook or stream connection alone does not establish this.

Operational findings:

- Twilio signs the WebSocket upgrade with the `wss://` Stream URL; webhooks are
  signed with the `https://` URL.
- Ollama `keep_alive` must be a duration with a unit (for example `30m`) or a
  number; the string `-1` is rejected with HTTP 400.
- A cold model load takes longer than the app's per-turn LLM timeout, so the first
  turn fails ("Load failed", client aborted). Warm the model (for example
  `docker compose exec ollama ollama run qwen2.5:3b --keepalive 30m "hello"`)
  before every validation window.
- A finished call keeps the single admission slot until its 300 s deadline, so a
  second call within five minutes is answered 409 (Twilio "busy").
- All CloudFront peers share one rate-limit bucket, so unauthenticated traffic
  can exhaust it and block a real call.

### Enabling the client voicemail transfer (host-local, 2026-12-10)

Non-emergency transfers are closed by default in `docker-compose.telephony.yml`.
To allow a transfer to the client office voicemail number, on the host:

1. Create a catalog file outside the repo (copy
   `config/transfer_services.telephony.example.json` and set the real E.164 number).
2. In the host dotenv (mode 0600) set `TRANSFER_SERVICES_ENABLED=true`,
   `TRANSFER_ALLOW_CUSTOM_TARGETS=true`, `TRANSFER_ALLOWED_NUMBERS=<number>`,
   `TRANSFER_SERVICES_FILE=<absolute path of the catalog>`, and append the number to
   `TELEPHONY_OUTBOUND_ALLOWLIST` (all three lists must contain it).
3. Recreate the app container. The caller is still asked for verbal permission
   before the transfer; 911/988, SIP and unlisted numbers stay denied.

A completed test call dials the client number, so announce test windows to the
client first and keep the number out of logs and issue comments.
