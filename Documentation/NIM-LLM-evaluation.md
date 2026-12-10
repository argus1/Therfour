# Optional LLM NIM hardware evaluation — issue #14

> **Update 2026-12-10:** the Llama 3.1 8B NIM was deployed on a g6e.xlarge (L40S)
> and measured against Ollama `qwen2.5:7b`; see
> [live results](#live-results-2026-12-10). The rest of this document records the
> original 2026-11-30 pre-deployment assessment (it names `g6e.2xlarge`; the trial
> ran on `g6e.xlarge`).

Evaluated **2026-11-30** for [issue #14](https://github.com/argus1/Therfour/issues/14).
**Local NO-GO for the selected candidate; recommend an isolated us-east-2
`g6e.2xlarge` trial only after access, license/use-policy, and budget approval.**
No resources were provisioned or restarted, containers/models downloaded, terms
accepted, caller data transmitted, or application defaults changed. This is a
hardware/requirements assessment, not a working NIM backend or quality benchmark.

## Candidate and release scope

Use **Meta Llama 3.1 8B Instruct** as the initial hardware-sizing candidate:

- Documented model-specific image: `nvcr.io/nim/meta/llama-3.1-8b-instruct:2.1.7`.
  The tag is a research baseline, not a pulled/validated image. Resolve and record
  its immutable digest before the experiment.
- NVIDIA documents **24 GB minimum GPU memory** for this model. Its versioned
  support matrix lists **L40S** among verified GPUs, but not RTX 2080 Ti, T4,
  L4, or A10G for this particular model/release.
- Investigate the single-GPU BF16 profile (`vllm-bf16-tp1-pp1`) first. Inspect
  `list-model-profiles` and the selected image's metadata on the actual host,
  then pin the compatible profile using `NIM_MODEL_PROFILE`. A generic profile
  name is not proof of fit, and verified hardware is not an optimized profile.
  Do not copy B200/H200-specific profile IDs or assume every precision works.
- An 8B instruction model is a bounded first experiment for short responses,
  **not a finding of suitability for this application's domain**. Concision,
  English/Spanish behavior, safety, grounding, and routing require real tests.
  Larger models and alternate model-free NIMs need separate sizing.

This is **LLM NIM**, not issue #13's Speech NIM. Do not copy the latter's L4
recommendation, gRPC adapter, `NIM_TAGS_SELECTOR`, or licensing assumptions here.
The working quantized Ollama deployment is not evidence that the selected NIM
image fits on the same GPU; this assessment does not reject all local LLMs.

## Requirements and access gates

| Area | Requirement / assessment |
| --- | --- |
| Platform | NIM 2.1.7 supports AMD64/ARM64; use x86_64 Ubuntu 22.04 LTS or later for this trial. |
| Software | Versioned prerequisites list driver >=580, CUDA SDK >=12.9, Docker >=24, NVIDIA Container Toolkit >=1.14. Confirm the selected image's compatibility and GPU visibility inside the container before inference. The driver-reported CUDA version alone does not establish an installed SDK. |
| Runtime isolation | Keep NIM's CUDA/inference libraries inside its container; do not replace the application's shared CUDA/PyTorch environment or stop existing workloads to make space. |
| NVIDIA access | Current prerequisites allow free NVIDIA Developer Program membership **or** NVIDIA AI Enterprise licensing. Eligible public model/container releases >=2.0.10 support keyless downloads. PB/older/private/gated releases and some artifacts can require a personal NGC key. Verify this exact tag/model's access before booking compute. |
| Credentials | `NGC_API_KEY`, `NVIDIA_API_KEY`, and `HF_TOKEN` were unset in the inspection shell, not proof the owner lacks access. HF-gated model sources can separately require approval/token. Never record secrets in Git or reports. |
| Model/container terms | Owner must review applicable NVIDIA container/model terms and Meta's Llama 3.1 Community License/AUP. Keyless downloads and account authentication do not establish permission for the intended use. No terms were accepted here. |
| Domain-use gate | Meta's AUP addresses unlicensed medical/health practice, sensitive health information without required rights/consent, and activities involving controlled substances that present risk of harm. Owner/legal review must establish whether the proposed harm-reduction demo complies; this assessment does not grant legal approval. Review attribution/disclosure obligations too. |
| RAM / disk | Plan **64 GiB host RAM** and **200 GiB encrypted gp3** for OS, image layers, model cache, startup scratch, and results. These are conservative planning allowances, not vendor minimums or observed peaks. Check actual free space and startup memory. |
| HTTP API | Default port **8000**; `/v1/models`, `/v1/chat/completions`, `/v1/health/live`, `/v1/health/ready`. JSON messages and OpenAI-style SSE ending in `[DONE]`; use the actual served model ID. Health alone is not model success. |
| Privacy/network | Bind to loopback/private access, never a public unauthenticated inference port. Use authenticated SSH/SSM forwarding or private TLS. Allow only synthetic inputs initially; real transcripts, history, RAG excerpts, and logs require explicit data-handling approval. Self-hosting in EC2 still moves data off the local host. |

Do not treat NVIDIA AI Enterprise as universally mandatory for this current
public LLM release merely because Speech NIM has a different prerequisite.
Conversely, do not assume public accessibility means unrestricted production use.

## Local inspection: insufficient

| Component | Observed on 2026-11-30 |
| --- | --- |
| GPU | RTX 2080 Ti, compute capability **7.5** |
| VRAM | **11,264 MiB total**, **9,194 MiB free** |
| CPU / RAM | Intel i7-4790, 8 logical CPUs; approximately **31 GiB RAM / 17 GiB available** |
| Root filesystem | **96% used**, approximately **64 GiB free** |
| Software | Ubuntu 24.04/glibc 2.39; driver **595.99.02**; Docker **29.10.1**; Compose **v5.8.1**; NVIDIA Container Toolkit **1.20.2** |

The physical 11 GB GPU is below the documented 24 GB floor and is absent from
the selected model's verified GPU list. Driver upgrades, freeing VRAM, or more
disk cannot fix that capacity mismatch. Current disk/RAM headroom is another
reason not to pull a large optional service onto the shared demo host. No NIM
container runtime or inference validation was attempted locally.

## Ohio EC2 recommendation and observed costs

Read-only AWS EC2, Price List, and Service Quotas queries on 2026-11-30:

| Instance | GPU / AWS-reported VRAM | vCPU / RAM | Linux shared On-Demand USD/hour | Decision |
| --- | --- | --- | --- | --- |
| `g4dn.xlarge` | T4 / 16,384 MiB | 4 / 16 GiB | Not queried for this assessment | Reject for selected NIM: below 24 GB and not verified. |
| `g5.2xlarge` | A10G / 22,888 MiB | 8 / 32 GiB | 1.212 | Not preferred: nominal 24 GB class, but absent from this model's verified list; little memory headroom. |
| `g6.2xlarge` | L4 / 22,888 MiB | 8 / 32 GiB | 0.9776 | Not preferred for this LLM: absent from selected model's verified list. Issue #13's speech sizing is not transferable. |
| `g6e.xlarge` | L40S / 45,776 MiB | 4 / 32 GiB | 1.861 | Lower-cost conditional alternative; same GPU, less host RAM/CPU. Validate loading peaks before choosing. |
| **`g6e.2xlarge`** | **L40S / 45,776 MiB** | **8 / 64 GiB** | **2.24208** | **Preferred isolated single-service experiment.** |
| `g6e.4xlarge` | L40S / 45,776 MiB | 16 / 128 GiB | 3.00424 | Same GPU, more host capacity; exceeds current On-Demand quota. |

L40S is marketed as a 48 GB GPU; the table preserves EC2's reported MiB rather
than equating marketed capacity with usable VRAM. It gives substantial headroom
above this model's stated minimum, but actual profile/context fit remains a
startup gate. This is not a measured concurrency or latency guarantee.

- G5/G6/G6e candidates above were listed in **us-east-2a, 2b, and 2c**. Offerings
  do not prove available capacity at launch.
- Observed **Running On-Demand G and VT** quota: **8 vCPU**. One preferred
  instance consumes the entire allowance; recheck all running/pending usage.
  A simultaneous 8-vCPU speech trial would require additional quota or sequential
  runs. The observed **Spot** quota was **2 vCPU**, insufficient for these
  candidates; use On-Demand for the bounded trial.
- Existing Ohio `g4dn.xlarge` and `g4ad.xlarge` instances were stopped; neither
  was restarted. Do not repurpose core services for this optional experiment.
- Prices are EC2 Linux/shared us-east-2 products, effective **2026-11-01**,
  obtained via the Price List API in us-east-1. Requery before approval/launch.
  Preferred compute for **4 hours = $8.96832 (~$8.97)**; this excludes EBS,
  transfer, public IPv4, entitlement/support, and taxes. Stopped EBS still costs.
- Do not colocate Ollama, Speech NIM, STT/TTS, and this LLM on the selected GPU
  based on this sizing alone. Start with one NIM service, concurrency **1**, and
  a bounded context (initial example **4,096 total input/output tokens**).
  Include system prompt, history, and RAG in that budget; measure or reject
  overflow rather than silently discarding safety/context instructions.

## Existing integration and pre-telephony verification

Following deployment authorization, the
[backend interface](../app/services/llm_backends.py) now implements a separate
**opt-in `nim` provider** sharing JSON/SSE parsing with the OpenAI-compatible
backends. The [settings](../app/core/config.py) accept `ollama`, `lmstudio`,
`openai`, and `nim`; **Ollama remains the default**. NIM has independent
endpoint/model/key/output settings, a loopback URL by default, optional secret
auth, and no inheritance of the public OpenAI endpoint/key. Contract tests cover
transport, application prompt/RAG/directive wiring, failures, and configuration
rollback, but do not establish real model compatibility or quality.

After the owner confirms the remaining model/license gates:

1. Record image digest, served model ID, actual compatible profile/precision,
   GPU/driver, container engine, tokenizer, context/output limits, and cache path.
   Inspect profiles first; **`--dry-run` can download model weights**, so it is
   not a no-download access check. Measure cache size, host RAM, and VRAM.
2. Verify liveness/readiness and `/v1/models`, then run synthetic **text** chat
   in both non-streaming and streaming modes. Prove a real completion, correct
   SSE termination, bounded output, cancellation, and deadlines.
3. Use the existing explicitly opt-in isolated backend, which reuses the
   [application prompt and directive handling](../app/services/llm.py),
   [RAG](../app/services/rag.py), and
   [turn strategy](../app/services/turn_strategy.py). Preserve Ollama as the
   default and test configuration-only rollback in a new application process;
   manual rollback is not an automatic per-request fallback guarantee.
4. Evaluate representative benign help, safe refusal, human-transfer routing,
   English/Spanish turns, injected/irrelevant RAG context, and concise spoken
   formatting with fixed synthetic fixtures. Have a domain reviewer judge
   grounding/safety. Existing mocked parser tests cannot establish model quality.
5. Compare against the **actual configured Ollama model and quantization**, not
   a presumed historical default. Record warm/cold startup, time to first token,
   full response latency p50/p95, output tokens/length, quality rubric, failures,
   VRAM/RAM, and cost for identical turns/context/concurrency. A different model
   comparison is model+runtime comparison, not isolated NIM acceleration proof.
6. Only then replay a synthetic/consented audio file through existing STT,
   the approved LLM backend, and existing TTS; listen to the output and inspect
   transcript/routing. **Audio does not go to this text LLM endpoint**: STT text,
   system prompt, permitted history, and RAG are the inputs; generated text is
   passed to TTS. No SIP/Twilio deployment is required for this check.

Stop if terms/access are unresolved, no compatible profile loads, memory/context
is insufficient, budget expires, safety/routing regresses, or existing workloads
would be disturbed. Retain Ollama; stop/terminate the approved trial resources
and explicitly decide cache-volume retention. Resume only with owner approval,
supported hardware/profile, confirmed terms/access, a fixed test budget and
private data path. Do not close the issue as implemented or deferred merely
because a hardware recommendation exists.

## Live results (2026-12-10)

The owner confirmed the NVIDIA and Meta terms for synthetic-data evaluation. The
image `nvcr.io/nim/meta/llama-3.1-8b-instruct:2.1.7` pulled with an NGC key, selected
its vLLM profile automatically, became ready in about 2 minutes with the model
cached, and served `meta/llama-3.1-8b-instruct`. Full tables and caveats are in
[nim_issues13_14_g6e.md](../benchmarks/results/nim_issues13_14_g6e.md); raw data in
`benchmarks/results/nim/`.

| Finding | Result |
| --- | --- |
| Routing (30 synthetic turns each) | NIM and Ollama both routed `TRANSFER:911`, `TRANSFER:988` and no-transfer cases correctly, 30/30 |
| Reply style | NIM wrote about 199-word replies with markdown lists for information questions; Ollama about 65 words, no markdown. Unsuitable for speech without prompt/`NIM_MAX_TOKENS` changes |
| Grounding | NIM invented a specific local counseling service on a "local service" probe; Ollama asked a clarifying question (one probe) |
| Latency, single caller | LLM stage p50 about 1.8-2.3 s (NIM) vs 0.44 s (Ollama) |
| Pipeline throughput at 16 callers | 1.13 turns/s (NIM, memory-capped) vs 2.37 (Ollama S2) |
| GPU memory | Default NIM claims about 41.5 GiB (90 percent, 131,072-token context) and starves Whisper/Piper into CPU fallback. Use `NIM_PASSTHROUGH_ARGS="--gpu-memory-utilization 0.5 --max-model-len 8192"` to co-locate (about 22 GiB resident) |

Verdict: functional and correct on routing, but **not better than Ollama for this
use** on one L40S. Replies need shortening, the invented-referral behavior needs
review, and no domain reviewer has judged safety quality. Data stayed on the private
Docker network; the NIM only contacts NGC to download images/models.

Checklist boundaries: items that are satisfied by the runs above are model
identification, routing/format checks, and latency/quality documented next to
Ollama. Domain-reviewed safety and RAG-grounding judgement remain open.

## Evidence and remaining issue work

*(Historical, 2026-11-30.)* Requirements research, hardware provisioning, isolated adapter implementation,
and tested configuration-only rollback are complete. Model suitability,
owner license/access approval, real help/refusal/transfer tests, real NIM
startup/completions, and comparative latency/quality remain **open**. No live NIM
result is claimed. See the [runtime record](EC2-NIM-runtime.md) for **860 local
tests passed / 4 skipped** and **235 remote client tests passed**. Prompt/RAG/
directive wiring is tested with synthetic responses, not a real Llama model.

Earlier documentation-only regression check: **111 passed** across the existing LLM
backend, LLM service, RAG, and API tests; one existing `audioop` deprecation
warning. These CPU-safe tests are not NIM inference or quality measurements.

## Sources

- [NVIDIA NIM LLM 2.1.7 prerequisites and access](https://docs.nvidia.com/nim/large-language-models/2.1.7/get-started/prerequisites.md)
- [Versioned support matrix: Llama 3.1 8B Instruct](https://docs.nvidia.com/nim/large-language-models/2.1.7/reference/support-matrix.md)
- [Model profiles and selection](https://docs.nvidia.com/nim/large-language-models/2.1.7/deployment/model-profiles-and-selection.md)
- [NIM LLM documentation index / API guides](https://docs.nvidia.com/nim/large-language-models/2.1.7/llms.txt)
- [NGC model/container catalog](https://catalog.ngc.nvidia.com/orgs/nim/teams/meta/containers/llama-3.1-8b-instruct)
- [Meta Llama 3.1 license](https://dev.meta.ai/llama/llama3_1/license)
- [Meta Llama 3.1 acceptable-use policy](https://dev.meta.ai/llama/llama3_1/use-policy)
- [AWS G6e instances](https://aws.amazon.com/ec2/instance-types/g6e/)
- [AWS EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
