# Shared EC2 evaluation host — issues #11, #13, and #14

Provisioned **2026-11-30** following explicit owner authorization. Hardware is
available; **NIM model deployment remains gated on owner confirmation of rights
and domain-use approval**. No real NIM inference or quality result is claimed.

**Final state: STOPPED**, verified **2026-11-30 23:09:39 UTC**, with setup/disk
retained and the ephemeral public IPv4 released. No idle GPU compute is running.

> **Update 2026-12-10:** the owner confirmed the NVIDIA and Meta terms and the host was
> resized to **g6e.xlarge** (4 vCPU / about 30 GiB RAM, about $1.861/hour) for live
> NIM work and concurrency measurement: Llama 3.1 8B (#14), Parakeet and Magpie
> (#13), and the call-pipeline load test. Results:
> [nim_issues13_14_g6e.md](../benchmarks/results/nim_issues13_14_g6e.md). The 300 GiB
> volume grew to about 290 GiB usable and held about 100 GB of images and caches.
> Cleanup at the end: all NIM containers stopped, the NGC credential file and
> container-registry login removed from the host, and the instance stopped. The NGC key
> was passed in SSM command text, so it remains in SSM command history; **rotate it**.
> The AWS root identity was used for this session at the owner's instruction; no IAM
> users or keys were created. The T4 shared host (`i-0ba0f00b374c999de`) was used for
> the baseline, restored to its original containers, and stopped.

## Provisioned resources

| Resource | Actual configuration |
| --- | --- |
| Instance | `i-0644c26b23cb08d2a`, On-Demand **g6e.2xlarge** |
| Region / placement | **us-east-2 / us-east-2c** |
| Launch | **2026-11-30 22:51:28 UTC** |
| AMI | `ami-0ac221eaf31b5b104`, AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04), build 20261120 |
| CPU / RAM | 8 vCPU / 64 GiB class; guest reports about **61 GiB RAM / 60 GiB available** after bootstrap |
| GPU | **NVIDIA L40S, compute capability 8.9** |
| Measured GPU memory | **46,068 MiB total**, 45,509 MiB free at initial inspection; this runtime figure differs from the EC2 specification's 45,776 MiB |
| Driver | **620.70.06**; NVIDIA-SMI reports CUDA driver capability 13.5, not an installed CUDA SDK version |
| Containers | Docker **29.10.0**, NVIDIA Container Toolkit **1.20.2** |
| Root volume | `vol-069f344e1145065f5`, **300 GiB gp3, encrypted**, deleted on instance termination; guest initially had **239 GiB free** |
| Security group | `sg-0eeeff335d9406389`; **zero ingress rules**, outbound access for package downloads/SSM |
| Management | Dedicated `therfour-nim-eval-20261130` EC2 IAM role/profile with AmazonSSMManagedInstanceCore; **SSM Online** |
| Metadata | **IMDSv2 required**, hop limit 1; containers do not need instance-role access |
| SSH / inference | No SSH key attached; no public SSH, HTTP, gRPC, or inference ingress |
| Shutdown behavior | **Stop**, not terminate; see automatic-stop safeguard below |

The host has an ephemeral public IPv4 for outbound Internet/SSM access in the
default VPC. **It is not a private-subnet deployment**; security comes from zero
inbound rules and authenticated SSM management. Do not open inference ports to
the Internet or treat the IP as an inference endpoint.

Explicit launches in Ohio zones a/b/c reported insufficient capacity. A subsequent
regional request without an explicit subnet succeeded in zone c. No instance-size
upgrade, second GPU instance, existing-instance restart, or quota increase was
performed. This one instance consumes the observed **8-vCPU G/VT quota**.

## Cost safeguard and lifecycle

Bootstrap armed `therfour-budget-stop.timer` for **2026-12-01 02:53:32 UTC**,
four hours after setup. It initiates OS shutdown; the verified EC2 shutdown
behavior is `stop`. **The timer is transient and must be re-armed after a restart.**

The earlier observed Linux/shared Ohio rate was **$2.24208/hour**. Four hours of
compute is approximately **$8.97**, plus the few minutes before timer activation,
EBS, IPv4, networking, licenses/support, and taxes. This is not a billing cap.
**EBS continues charging while stopped.** Termination deletes this root volume
and its evidence/cache unless explicitly exported first.

After client validation, a stop was explicitly requested at **2026-11-30
23:03:08 UTC**, rather than waiting for the four-hour guard: remaining model work
needs owner approval and does not justify idle GPU charges. EC2 subsequently
reported **stopped**; console evidence showed a clean guest power-down. The
volume and evaluation environment are retained. No force-stop was necessary.

Management requires AWS authorization; interactive sessions/port forwarding also
require the local Session Manager plugin. No long-lived AWS/GitHub credentials
were copied onto the instance. Example lifecycle commands:

```bash
aws ec2 start-instances --region us-east-2 --instance-ids i-0644c26b23cb08d2a
aws ec2 wait instance-status-ok --region us-east-2 --instance-ids i-0644c26b23cb08d2a
aws ssm start-session --region us-east-2 --target i-0644c26b23cb08d2a
aws ec2 stop-instances --region us-east-2 --instance-ids i-0644c26b23cb08d2a
```

Only restart when the remaining approval gates are resolved and a test window is
budgeted. Restart is subject to EC2 capacity; retaining the stopped instance does
not reserve an L40S. Wait for SSM to return Online. After any future start,
re-arm a stop timer through an authorized SSM command:

```bash
sudo systemd-run --unit=therfour-budget-stop --on-active=4h /usr/sbin/shutdown -h now
```

Before termination, preserve necessary results and confirm volume deletion is
intended. The dedicated IAM profile/role and security group require separate
cleanup after instance termination. Do not delete pre-existing resources.

## Verified hardware/runtime evidence

- EC2 system/instance status checks passed and SSM registered Online.
- Bootstrap completed successfully, including Docker runtime configuration.
- A standard **Ubuntu 24.04** container, run with GPU access but **no network,
  read-only filesystem, unprivileged UID, all capabilities dropped, and
  no-new-privileges**, successfully reported L40S / sm89 / 46,068 MiB / driver
  620.70.06. This proves driver-device injection, **not CUDA model inference**.
- The public base image resolved to
  `ubuntu@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b`.
  No NIM server image or model weights were pulled.
- The absolute-path host compiler reports **CUDA toolkit 13.5 / nvcc
  V13.5.37**; additional nvcc paths exist for 13.2, 13.3, and 13.4. Validate the
  selected container's actual runtime/profile separately; host toolkit presence
  is not proof of release-specific inference compatibility.
- Initial bootstrap evidence is under `/opt/therfour-eval/evidence` on the host;
  the cloud-init log is `/var/log/therfour-eval-bootstrap.log`.
- GPU-bootstrap verification SSM command:
  `a87191d2-7cf4-4e06-8f7c-84aee568e0b1` (**Success**).

Reproducible setup: [bootstrap script](../scripts/ec2_nim_bootstrap.sh).
It targets a **new isolated AWS GPU AMI**, not the existing demo workstation.

## Client implementation and source isolation

Issue #14 now has an explicitly opt-in `LLM_PROVIDER=nim` adapter with:

- Separate `NIM_BASE_URL`, `NIM_MODEL`, optional secret `NIM_API_KEY`, and positive
  bounded `NIM_MAX_TOKENS` (default 256, maximum 4096).
- Loopback endpoint default `http://127.0.0.1:8000/v1`; **no inheritance of the
  public OpenAI endpoint or key**. Configure the actual server model ID.
- Shared OpenAI-compatible JSON/SSE parsing, existing safety/system prompts,
  transfer directives, RAG and post-generation formatting paths.
- Provider-aware health label and startup; NIM selection does not bootstrap
  Ollama. Transcript confirmation uses the provider's auth and shared timeout.
- Rollback by setting `LLM_PROVIDER=ollama` and restarting the app. This is
  configuration rollback, **not automatic per-request NIM-to-Ollama failover**.

If the application and NIM share a host, avoid their port-8000 collision: after
approval, publish NIM only on `127.0.0.1:8001:8000` and configure
`NIM_BASE_URL=http://127.0.0.1:8001/v1`. A separate application container must use
an explicitly isolated container network/service endpoint, not its own loopback.

Local validation of this code: **860 passed / 4 skipped** (optional Riva SDK
absent), one existing `audioop` deprecation warning. The
[NIM contract tests](../tests/test_nim.py) use synthetic HTTP responses;
the [Riva transport tests](../tests/test_riva.py) use synthetic gRPC responses.
Neither is proof of real model behavior or caller-visible fallback quality.

For remote client checks, a source-only archive excludes real dotenv files,
Git credentials, model binaries, audio recordings, and benchmark results. It
contains the current working source, including uncommitted NIM changes, not a
claim that those changes were pushed to GitHub. Archive SHA256:
`d749b06d061fabae56b23f143f68c147892d2da0c1e07b8c9acc3bb7ae3afd92`.

The archive is transferred via a temporary encrypted S3 bucket with all public
access blocked and a one-day expiry safeguard. The instance receives temporary
read-only permission for the single archive object, not general S3 access.
Transfer resources/permission are removed after the source download completes.

**Cleanup verified:** the source object and temporary bucket were deleted; the
role has **no inline policies** remaining. Its SSM managed policy is retained.

The [client check script](../scripts/ec2_nim_client_checks.sh) uses a separate
unprivileged venv, **CPU** torch/torchaudio, pinned Riva client, and offline model
flags. It does not replace the host NVIDIA runtime or download model weights.
Its dependency install/test logs, freeze, and JUnit results stay under the host's
evidence directory.

### Remote client results

- **235 passed**, no skips, **2.50 seconds**; `pip check` reports **No broken
  requirements found**. One existing `audioop` warning plus an upstream
  pytest-asyncio fixture-scope configuration deprecation were emitted.
- Includes the optional **Riva SDK 2.19.0** real gRPC loopback transport tests
  for synthetic English/Spanish ASR/TTS and bounded failure/fallback paths,
  alongside NIM HTTP contracts and existing LLM/RAG/API/audio client tests.
- First remote run exposed a test assuming server remaining time never exceeds
  exactly 1.0 seconds; gRPC reported **1.0087 seconds**. The test now allows a
  small rounding tolerance while still requiring a bounded finite deadline.
  Exact configured client timeout remains covered independently. The loopback
  test now explicitly prevents a failure from trying to load a fallback model.
  This is a **test correction**, not a production timeout increase.
- Successful rerun SSM command:
  `a11f0fd1-374b-451f-ad3b-e10072d50241` (**Success / exit 0**).
- Completion marker: **2026-11-30 23:01:27 UTC**. The freeze records
  `nvidia-riva-client==2.19.0`, `grpcio==1.67.1`, `protobuf==5.29.6`,
  `torch==2.5.1+cpu`, and `torchaudio==2.5.1+cpu`.
- JUnit result SHA256:
  `9cd11e30da88cc45bb3bbf2ebe2954c6b7fbdf541727777c06a2885cd47f7a08`;
  dependency-freeze SHA256:
  `304e29efa2fef99b255fd4f8be50551d490021a658268e70fb27f3bd2efe59e8`.
  Final evidence SSM command:
  `6308e1ea-51e2-4902-b67e-fd0f713c612d` (**Success / exit 0**).
- The source archive was followed by the corrected transport test, SHA256
  `1253b13fd917c37b80b8230ccd4c5d4c96c7f8e9e4167d585340cfbf3366a21f`,
  and client runner, SHA256
  `f01eac4d2bd9fb809e7002b72b6435ba6166aa5b1aa29d0f720ae69a7086169d`.
  These changes remain uncommitted locally; the archive alone is not the final
  patched test snapshot.
- **No NIM model, external caller audio, real inference, model-quality result,
  or combined GPU residency claim** is part of these transport/client results.

## Remaining gates and issue accounting

Provisioning authorization was explicit. NVIDIA AI Enterprise/evaluation
entitlement, Speech NIM model terms, and Meta Llama 3.1 domain-use/license approval
were **not confirmed**. The owner was unavailable when asked. No approval was
inferred from AWS access, public image availability, or permission to work
autonomously. No secrets were requested in public issue comments.

1. **#11:** Hardware is now available for Parakeet/Magpie evaluation. Keep the
   existing optional Riva adapter; verify actual server/client versions and
   voice/language inventories after rights/access are established. Real
   English/Spanish smoke, comparative quality/latency, and live interruption-free
   fallback remain open.
2. **#13:** Reuse the same selected offline Parakeet service for overlapping ASR
   work from #11; do not launch a duplicate ASR just for issue bookkeeping.
   An EC2 host is not a verified model endpoint. Deployment/real smoke and
   comparative benchmark checkboxes remain open.
3. **#14:** Isolated client implementation and configuration rollback can be
   tested without model rights. Actual Llama startup/profile fit, suitable model
   selection, representative live responses, and Ollama latency/quality
   comparison remain open.

Start with each approved service separately. Concurrent ASR/TTS/LLM residency
is **not validated**; independently fitting models do not establish combined
capacity. Preserve the existing local stack and use synthetic/consented inputs
only after the applicable data-handling approval.

Related assessments: [Riva](Riva-evaluation.md),
[Speech NIM](NeMo-NIM-evaluation.md), and [LLM NIM](NIM-LLM-evaluation.md).

Published progress: [#11](https://github.com/argus1/Therfour/issues/11#issuecomment-7294752299),
[#13](https://github.com/argus1/Therfour/issues/13#issuecomment-7294752827),
[#14](https://github.com/argus1/Therfour/issues/14#issuecomment-7294753290).
Only three newly verified backend/default/configuration-rollback checklist items
were checked on #14. All three issues remain open; real-model gates were not
checked based on hardware or synthetic client tests.
