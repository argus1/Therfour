# Optional NeMo / Speech NIM evaluation — issue #13

> **Update 2026-12-10:** with the owner's confirmation of terms and an NGC key,
> Parakeet 1.1B CTC (ASR) and Magpie multilingual (TTS) NIMs were run on a
> g6e.xlarge (L40S) and exercised through the existing Riva adapter; see
> [live results](#live-results-2026-12-10). The remainder of this document is the
> original 2026-11-30 assessment, which selected a different model
> (`parakeet-ctc-0.6b-es`) and is kept as historical evidence.

Evaluated **2026-11-30**. Status: **local Speech NIM NO-GO; EC2 deployment
deferred pending entitlement/access and approval of the test budget**. No EC2
resources were provisioned, existing instances restarted, server images pulled,
license terms accepted, or application defaults changed during this evaluation.

## Decision and initial scope

Select **one offline ASR microservice**, NVIDIA Speech NIM **Parakeet 0.6b CTC
Spanish English**. Do not add a TTS service, streaming API, diarizer, or NeMo
training environment for this first experiment.

- Container ID: `parakeet-ctc-0.6b-es`.
- Profile selector: `mode=ofl,vad=default,diarizer=disabled`.
- Vendor-listed model languages: Spanish/English (`es-US`, `en-US`); confirm the
  loaded server's actual locale inventory before configuring the client.
- Vendor-listed profile disk usage: **8.05 GB**; GPU memory: **5.2 GB**. These
  are vendor figures, **not local measurements or whole-host sizing guarantees**.
  The NIM's general GPU gate remains compute capability >=8.0 and >=16 GB VRAM,
  even though this profile's reported allocation is smaller.
- Pin the actual image version **and digest**, selected profile, and matching
  client/schema before deployment; no image version/digest has been validated
  here. Do not treat a moving `latest` tag as a reproducible experiment.

This NIM exposes the Riva offline gRPC API. Reuse the existing
[STT backend](../app/services/stt.py) and [transport adapter](../app/services/riva.py)
from issue #11; a duplicate `nemo` backend or installation of the NeMo training
toolkit in the serving environment is unnecessary. Client/server compatibility
still needs a real-model smoke test. The pinned
[optional CPU-side client](../requirements-riva.txt) is not part of base
requirements or the application's Docker build.

**NeMo distinction:** the NIM support gate is not proof that every standalone
NeMo model is impossible on Turing or CPU. Direct NeMo inference with a separately
built service is a different, untested option with model-specific requirements.
It is not the selected, time-bounded endpoint experiment; do not install it or
replace the shared PyTorch/CUDA stack to bypass the NIM gate.

## Platform, account, license, and container gates

| Requirement | Finding / action |
| --- | --- |
| Linux / architecture | Selected deployment: x86_64 Linux; Ubuntu 22.04+ recommended. NIM prerequisites require glibc >=2.35. Local Ubuntu 24.04/glibc 2.39 satisfies this software gate. |
| GPU | General ASR NIM gate: compute capability >=8.0 and >=16 GB VRAM. Check the selected release/profile's GPU compatibility as well. |
| Driver / runtime | General ASR matrix: driver >=535 and Docker >=23.0.1. Install/configure NVIDIA Container Toolkit and prove GPU access inside the container. Respect any stricter pinned-image requirements. Container owns CUDA/TensorRT libraries; do not copy them into the application venv. |
| NVIDIA account / key | An NGC personal key with **NGC Catalog** access is required for images/models. `NGC_API_KEY` and `NVIDIA_API_KEY` were unset in this shell; this does not establish whether the owner has an account or credentials stored elsewhere. Never put keys in reports, issue comments, Git, or shell history. |
| Licensing | Current Speech NIM prerequisites explicitly require **NVIDIA AI Enterprise for self-hosting**. Owner must establish entitlement or an applicable evaluation license, permitted event/demo use, model/container terms, expiry, redistribution, and audio-data handling before pulls/deployment. NGC authentication or AWS access alone is not a license grant. No entitlement was established or terms accepted here. |
| Storage / RAM | Isolate image layers, model cache, engine build scratch, and results from demo workloads. Recommend 32 GiB host RAM and a 200 GiB encrypted gp3 volume for the experiment; these are planning allowances, not vendor minimums or measured peaks. Verify actual free space and peak RAM during startup. |
| Networking | Keep gRPC 50051 and HTTP health 9000 on loopback/private access. No public unauthenticated inference ports. Use a private network with TLS for remote traffic, or authenticated SSH/SSM port forwarding with loopback binds. Use synthetic/consented audio only. |

The newer HTTP-only Nemotron Transcribe runtime is **not** this selection and
has different hardware/driver requirements. Likewise, legacy Riva SDK Turing
support is not support for current Speech NIM containers.

## Measured local hardware: insufficient for the selected NIM

Read-only inspection on 2026-11-30:

| Component | Observed |
| --- | --- |
| GPU | RTX 2080 Ti; compute capability **7.5** |
| VRAM | **11,264 MiB total**, 9,244 MiB free at inspection |
| Host | Intel i7-4790, 8 logical CPUs; approximately 31 GiB RAM / 17 GiB available |
| Driver / containers | Driver **595.99.02**; Docker **29.10.1**; Compose **v5.8.1** |
| Storage | Approximately **64 GiB free**, root filesystem 96% used |
| Running workloads | Existing Therfour application and Ollama containers |

Both GPU architecture and total VRAM fail the selected NIM's support gate.
Upgrading the driver or freeing GPU memory cannot fix these physical limits.
Do not evict demo workloads, pull large images onto the nearly full filesystem,
or downgrade to an unverified legacy container. The local host can still run
the CPU-side client and send audio to an approved remote endpoint.

## EC2 recommendation: us-east-2 (Ohio)

**Recommend one isolated On-Demand `g6.2xlarge`**: one NVIDIA L4 (24 GB class;
EC2 reports 22,888 MiB), 8 vCPU, 32 GiB host RAM. The L4 is listed in the ASR NIM
hardware matrix. Prefer the extra host RAM/CPU over `g6.xlarge` for initial
model optimization and artifact collection. This is sizing for **one ASR NIM**,
not an assurance that ASR, TTS, Ollama, F5, and Whisper all fit concurrently.

Read-only AWS EC2 specifications/offerings and AWS Price List queries returned:

| Instance | GPU | vCPU / RAM | Linux shared On-Demand USD/hour | Decision |
| --- | --- | --- | --- | --- |
| `g4dn.xlarge` | T4, 16 GB | 4 / 16 GiB | Not priced for this experiment | Reject: Turing compute 7.5, despite sufficient nominal VRAM |
| `g5.xlarge` | A10G, 24 GB class | 4 / 16 GiB | 1.0060 | Possible FP16 alternative; less host RAM |
| `g5.2xlarge` | A10G, 24 GB class | 8 / 32 GiB | 1.2120 | Backup if G6 capacity is unavailable; validate image/profile on A10G |
| `g6.xlarge` | L4, 24 GB class | 4 / 16 GiB | 0.8048 | Lower-cost candidate after proving startup host-memory needs |
| **`g6.2xlarge`** | **L4, 24 GB class** | **8 / 32 GiB** | **0.9776** | **Preferred initial host** |
| `g6e.xlarge` | L40S, 48 GB class | 4 / 32 GiB | 1.8610 | Unnecessary for this single small ASR profile; reconsider only with measurements |

Prices retrieved 2026-11-30 from the AWS Price List API, effective date
2026-11-01, filtering regionCode=us-east-2, Linux, shared tenancy,
preInstalledSw=NA, capacitystatus=Used. The pricing API was queried through
us-east-1; **the product prices are for us-east-2**, not Virginia. Prices exclude
EBS, transfer, public IPv4, NVIDIA entitlement, taxes, and other services. Four
hours of preferred-instance compute is **$3.9104**, not an all-in cost estimate.
Recheck prices before launch.

All five G5/G6/G6e candidates above were offered in **us-east-2a, 2b, and 2c**
for this account. An offering is **not** a capacity reservation or a successful
launch. Account quota observations:

- Running On-Demand G and VT instances: **8 vCPU**. One `g6.2xlarge` consumes
  the entire allowance. No pending/running G/VT instance was returned at
  inspection; recheck usage before launch.
- All G and VT Spot Instance Requests: **2 vCPU**; insufficient even for a
  4-vCPU xlarge. Do not assume Spot is available without a quota increase.
- Existing Ohio `g4dn.xlarge` and `g4ad.xlarge` instances were **stopped**.
  Neither is a substitute: the former is Turing, the latter AMD. They were not
  restarted or changed.

The older [EC2 benchmark assessment](EC2.md) describes G4 for the existing F5 /
Whisper stack. Its G4 recommendation must not be applied to Speech NIM.

## Pre-telephony verification: pass actual audio files

No SIP, Asterisk, PSTN, microphone, or live caller is needed for this proof.
Use the **real NIM endpoint**, not a mock, and preserve the audio/transcripts
and measurement metadata so success can be reproduced.

1. **Health and inventory:** after the licensed, isolated deployment is ready,
   check HTTP `/v1/health/ready` on port 9000 and query the server's model/locale
   inventory. Verify that an offline Recognize model is loaded, not just a
   listening socket or a streaming-only model.
2. **Audio input:** use synthetic or consented English and Spanish WAV files
   with known reference transcripts. Normalize to mono 16 kHz PCM16. Include
   at least one short, representative appointment/request sentence per locale;
   record SHA-256, duration, sample rate, language, and reference text. Preserve
   any telephony-bandlimited/resampled variants separately from clean audio.
3. **Wire path:** load the WAV into a 1-D float32 array in [-1, 1]. Call
   `stt.transcribe(audio, language, "riva")` through the existing STT protocol.
   The Riva adapter converts samples to little-endian PCM16 **bytes**, and
   sends a unary gRPC `RecognizeRequest` containing those bytes plus encoding,
   16 kHz rate, channel count, and locale. It sends audio contents, not a local
   filename, to the private/forwarded EC2 endpoint on port 50051.
4. **Attribution:** a smoke passes only with a nonempty, recognizably correct
   reference utterance, `backend_name="riva"`, and `fallback_used=false`.
   Reject empty/garbled transcripts and any Whisper/Sherpa fallback as NIM
   smoke success. Also use the direct `riva.recognize()` call for attributed
   quality/latency measurements: it raises instead of silently benchmarking a
   fallback. The adapter's `riva` label denotes the API/backend, not proof of
   the server model identity; capture the server inventory and image digest.
5. **Compare fairly:** feed identical audio to the pinned faster-whisper
   baseline. Save hypotheses, normalized reference text, WER, request failures,
   and per-utterance wall latency/RTF. Record first-use latency separately from
   warm latency; for a small pilot collect at least 20 warm requests per
   locale, report sample count/median/p95, and do not claim production-tail or
   multilingual quality from two smoke sentences. Separate server-local
   inference from client-observed network/tunnel latency and avoid concurrent
   unrelated GPU workloads. Compare telephony-style audio as well as clean
   speech before later live-media integration.
6. **Fallback separately:** simulate unavailable server, deadline expiry,
   empty output, and unsupported locale, and verify Whisper then optional
   Sherpa fallback with `fallback_used=true`. Disable the experiment simply
   by restoring `STT_PRIMARY_BACKEND=whisper`. Leave the user's current
   `TTS_BACKEND` unchanged. Software fallback does not prove interruption-free
   caller playback; actual telephony/barge-in testing remains a later gate.

Client configuration is already documented in [.env.example](../.env.example):
explicit `STT_PRIMARY_BACKEND=riva`, `RIVA_ASR_SERVER`, matching
`RIVA_LANGUAGE_CODES`, and TLS settings for an appropriate private deployment.
Install the optional client only in an isolated evaluation environment.
`RIVA_TIMEOUT_S` defaults to 1 second and is bounded to <=10 seconds; any
evaluation-only increase must be recorded, not silently turned into a changed
production timeout. Health readiness and one successful real inference must
precede load tests.

## Controlled deployment sequence (not executed)

1. Obtain owner confirmation of NVAIE/model/container rights and NGC access,
   consent/data policy, test budget, and event-freeze deadline. Do not launch
   billable GPU infrastructure before these gates are met.
2. Recheck Ohio On-Demand G/VT quota/usage and AZ offerings; select an available
   `g6.2xlarge` in us-east-2. Use a supported x86_64 Ubuntu 22.04/24.04 or
   validated NVIDIA GPU image, appropriate least-privilege instance role,
   encrypted storage, and no public inference ingress. Verify installed driver,
   Container Toolkit, Docker, glibc, and in-container GPU visibility.
3. Set a **four-hour maximum approved runtime**, with an independent scheduled
   stop/termination verified before starting the NIM; a cost alert is not an
   automatic shutdown. Assign a responsible owner and capture instance/volume
   IDs. Prefer no public IPv4 where access/network design permits. EBS continues
   billing while an instance is stopped, so plan explicit volume cleanup.
4. Resolve and record the selected image tag/digest and actual compatible model
   profile, authenticate to NGC using a protected credential mechanism, and
   deploy only the selected ASR container. Use an isolated persistent model
   cache with correct container-user permissions, 8 GiB shared memory as in
   the vendor tutorial, and bind ports 9000/50051 only to loopback/private
   access. Do not import its runtime libraries into the application venv.
5. Check readiness/inventory and execute the file-based tests above before any
   telephony work. Keep client/server artifacts isolated and record timestamps,
   versions, GPU/host peak memory, profile, and failures. Revalidate the existing
   client 2.19.0 schema against this actual server; if incompatible, change only
   the isolated client environment and rerun contract tests before proceeding.
6. Export non-secret results, disable the experimental client selection, stop
   the experiment, and clean up only its explicitly recorded resources with
   owner approval. Do not touch the existing Ohio instances or local demo.

## Stop condition / event protection

No event-freeze date was supplied. Until one is supplied, use this conservative
timebox **after approval and a working supported host are available**:

- Stop immediately for missing entitlement/key, unsupported GPU/profile,
  unavailable quota/capacity, unsafe network exposure, or demo interference.
- Allow at most **90 minutes total setup** (including image/model downloads,
  engine build, and at most one bounded corrective retry), then **30 minutes**
  for initial smoke/comparison collection. Stop earlier at the event freeze;
  if that leaves insufficient validation time, defer without deploying.
- Do not debug native dependencies in the shared environment, add another
  model/service, broaden public ingress, or extend the budget to rescue this
  optional experiment. If the timebox expires without real endpoint evidence,
  record the blocker and defer issue #13. A deferred issue must not imply a
  successful inference or benchmark.
- The four-hour cloud shutdown ceiling is a safety margin, not permission to
  exceed the two-hour technical experiment timebox. Core backends remain the
  supported event path.

## Live results (2026-12-10)

Tested images: `nvcr.io/nim/nvidia/parakeet-1-1b-ctc-en-us:1.6.3` and
`nvcr.io/nim/nvidia/magpie-tts-multilingual:1.11.0`, each started alone with
`NIM_TAGS_SELECTOR`, loopback-published ports (HTTP 9000/9001, gRPC 50051/50052) and
reachable by the app over a private Docker network. Details, tables and caveats:
[nim_issues13_14_g6e.md](../benchmarks/results/nim_issues13_14_g6e.md); raw data in
`benchmarks/results/nim/`. `scripts/riva_speech_eval.py` reproduces the ASR/TTS runs
(it needs `nvidia-riva-client==2.19.0`, installed per run, not in the image).

| Check | Result |
| --- | --- |
| Endpoint smoke through `STT_PRIMARY_BACKEND=riva` and `TTS_BACKEND=riva` | Pass; 0 failed turns, 0 ASR fallbacks, `RIVA_TIMEOUT_S=10` (the shipped 1 s default is tight under load) |
| ASR quality | WER 0.0 clean and 0.0 at 10 dB white noise on 8 synthetic sentences (Whisper small: 0.0 / 0.03). Clean synthetic audio only; English only |
| ASR latency p50 (1 / 16 concurrent) | 0.10 / 0.63 s (Parakeet) vs 0.30 / 3.05 s (Whisper small CUDA) |
| TTS (Magpie default voice vs Piper CUDA) | Round-trip WER 0.0 for both; p50 0.27 s vs 0.19 s single, 1.14 s vs 1.40 s at 16 concurrent. Naturalness not judged |
| Whole pipeline (Parakeet + Magpie + Ollama) | 2.07 turns/s at 8 callers, 2.18 at 16: no better than Whisper + Piper CUDA (2.09, 2.37) because LLM and TTS bound the turn |
| GPU memory | Both NIMs plus Whisper and Piper: about 23.7 GiB; adding Ollama about 6 GiB more |

Conclusion: the speech NIMs work with the unmodified adapter and cut ASR latency
3-5x, but the end-to-end gain is nil on this workload and the model tested is
English-only. Spanish (`parakeet-ctc-0.6b-es`), real telephone audio, a listening
review of Magpie voices, and combined LLM NIM plus speech NIM residency were not
measured and remain open.

## Verified evidence and checklist boundaries

*(Historical, 2026-11-30.)* Only documentation/navigation changed for issue #13; the adapter already exists
from issue #11. No current behavior/configuration/dependency was changed.

| Evidence | Actual result on 2026-11-30 |
| --- | --- |
| Local/EC2 requirements and choice | Read-only local hardware, AWS specs, AZ offerings, quota, usage, and regional pricing queries completed |
| Existing STT/TTS + optional adapter tests without SDK | **49 passed, 4 skipped** across `tests/test_riva.py`, `tests/test_stt.py`, `tests/test_tts.py` |
| Existing adapter with pinned real SDK/protobuf/gRPC transport | **25 passed**, using the pre-existing isolated `/tmp/therfour-riva-client-issue11` install via PYTHONPATH; no shared dependency installation |
| Full regression suite without optional SDK | **798 passed, 4 skipped**; no deselections or failures |
| What the transport tests prove | English/Spanish request encoding, generated schema, actual loopback RPC/deadlines/channel cleanup, opt-in defaults, and software fallback; server responses and fallback inference are **synthetic/mocked** |
| Selected NIM deployment / real-model smoke | **NOT RUN**: local hardware unsupported; remote entitlement/access gates outstanding |
| NIM vs faster-whisper WER / cold-warm latency | **NOT MEASURED**; no NIM timing or quality claims inferred from vendor footprint figures or loopback tests |
| Live telephony success / interruption-free failover | **NOT TESTED**; intentionally outside this pre-telephony proof |

The focused and full-suite runs overlap; do not sum them as distinct tests. All
reported only the existing `audioop` deprecation warning. Standard Piper voice
environment overrides were used to isolate the host's custom dotenv settings.

Requirements research, selection, the existing minimal adapter, explicit
stop condition, unchanged defaults, and software disable/fallback can be checked
off. Leave deployment, real smoke, quality/latency comparison, and the combined
documentation-of-results acceptance open until actual endpoint evidence exists.
Keep the issue open for review/resumption; closing it as deferred is an explicit
owner/reviewer decision, not a successful implementation claim.

## Sources

- [NVIDIA Speech NIM prerequisites and required NVAIE license](https://docs.nvidia.com/nim/speech/latest/get-started/prerequisites.html)
- [ASR hardware, software, and model/profile matrix](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/asr.html)
- [NGC account/key setup](https://docs.nvidia.com/nim/speech/latest/get-started/ngc-access-setup.html)
- [ASR deployment, readiness, inventory, and audio-file tutorial](https://docs.nvidia.com/nim/speech/latest/get-started/tutorials/asr.html)
- [NVIDIA AI Enterprise license terms](https://www.nvidia.com/en-us/data-center/products/nvidia-ai-enterprise/eula/)
- [AWS G6 / L4 instances](https://aws.amazon.com/ec2/instance-types/g6/)
- [AWS EC2 instance offerings API](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_DescribeInstanceTypeOfferings.html)
- [AWS On-Demand GPU quota documentation](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)
- [AWS Price List GetProducts API](https://docs.aws.amazon.com/aws-cost-management/latest/APIReference/API_pricing_GetProducts.html)
- [Related Riva assessment / existing adapter](Riva-evaluation.md)
