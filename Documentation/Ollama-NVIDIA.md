# Ollama NVIDIA demo and CPU recovery (Issue #5)

Use the [NVIDIA container setup](NVIDIA.md) first. The base Compose file is
CPU-only; the GPU override reserves NVIDIA devices for both Ollama and Whisper.
This document adds Ollama-specific model, memory, queue, and benchmark guidance.

## Selected small demo model

The recommended **opt-in NVIDIA demo profile** uses `qwen2.5:1.5b`: a 1.5B
instruction model, GGUF Q4_K_M, 986,061,892 bytes in the local Ollama catalog.
It fits comfortably alongside Whisper small on the tested 11 GiB RTX 2080 Ti.
Ollama reports 28 transformer blocks; its offload log counts 29 layers including
the output layer. Do not equate those two counts.

Validated model digest:
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.
Registry tags can change: compare `/api/tags` before replaying results. The
existing 35B application default and private deployment dotenv are unchanged.
This small-model profile is a performance demo, **not an approved clinical model**.

Pull the model into the same persistent Ollama volume used by the app:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull qwen2.5:1.5b
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama list
```

Set these in the deployment dotenv, retaining all unrelated values:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_MODEL_GGUF_PATH=
OLLAMA_NUM_GPU=-1
OLLAMA_NUM_CTX=2048
OLLAMA_NUM_PREDICT=96
OLLAMA_KEEP_ALIVE=10m
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_MAX_QUEUE=8
LLM_TIMEOUT=60
OLLAMA_TIMEOUT=60
```

Rebuild/recreate the GPU deployment to apply app code and server environment:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d --force-recreate
```

An empty `OLLAMA_MODEL_GGUF_PATH` skips local-file bootstrap for a pulled model.
Request options apply to both streaming and non-streaming `/api/chat` calls:

| Setting | Meaning |
| --- | --- |
| `OLLAMA_NUM_GPU` | Unset: server default; `0`: CPU; `8`: request eight GPU layers; `-1`: request all |
| `OLLAMA_NUM_CTX` | Context including system prompt, history, and output; larger values increase KV-cache memory |
| `OLLAMA_NUM_PREDICT` | Maximum output tokens, not a guarantee of a complete response |
| `OLLAMA_KEEP_ALIVE` | Residency duration; unset app option preserves server behavior |
| `OLLAMA_NUM_PARALLEL` | Server parallel slots; default one in Compose |
| `OLLAMA_MAX_LOADED_MODELS` | Server resident model limit; default one in Compose |
| `OLLAMA_MAX_QUEUE` | Server pending request bound; default eight in Compose |

The last three are **server environment settings**, not per-request options.
Client concurrency two does not mean two parallel inference slots. Keep one slot
for a single-call demo and predictable VRAM use; only increase after rerunning
the benchmark. Queued callers still incur latency; eight queued requests is a
bound, not an eight-live-call capacity claim. Tune admission control separately.

The 2048-token context was used for short synthetic benchmark prompts, not long
production history. Measure the application's full system prompt/history and
increase context if necessary; Ollama can discard old context when it is full.
Longer answers may hit the 96-token cap. Validate natural completion and response
quality, rather than hiding truncation by increasing timeouts.

## Reproducible CPU / partial GPU / full GPU comparison

Run on the Ollama host so local `nvidia-smi` measures the relevant hardware:

```bash
.venv/bin/python benchmarks/ollama_concurrency_benchmark.py \
  --model-tag qwen2.5:1.5b --model-slug qwen2_5-1_5b-q4_k_m \
  --gpu-layers 0,8,-1 --concurrency 1,2 --requests-per-worker 3 \
  --num-predict 96 --num-ctx 2048 --representative-turns \
  --latency-budget 10 --output-suffix issue5
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama ps
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --no-color ollama \
  | grep -E 'offloaded|offloading|inference compute'
```

The matrix deliberately unloads the selected model between offload modes. **Do
not run it against an active call-serving instance**; it changes model residency.
Use `--url` for a dedicated server. GPU samples always describe the benchmark
host, not a remote server; they include other GPU processes. CPU runs can show
nonzero host GPU use even though `/api/ps` reports zero model VRAM.

Each mode gets a separate cold warmup, excluded from timed request p95 but
recorded in JSON. Repeated prompts can use Ollama's prompt cache. Pass requires
successful warmup and timed requests, matching before/after model residency,
no token-limit truncation, and **whole-response p95 <= 10 s**. A silent CPU
fallback fails a requested GPU profile. Positive layer counts are requests;
confirm actual counts in logs, not just the CLI options. Telemetry errors remain
explicit in JSON; a latency/offload pass alone is not proof of GPU utilization.

The synthetic workload covers a short harm-reduction explanation, supportive
engagement, and finding community support. JSON records actual generated text,
token counts, durations, model metadata/digests, residency and sampled GPU peaks.
No caller audio, real call transcripts, or credentials are included.

## Hardware validation record

Measured UTC **2026-11-30** according to the host clock (not inferred from the
conversation date): Ubuntu/Linux x86_64, RTX 2080 Ti 11264 MiB, driver 595.99.02,
Ollama 0.40.19. The live server had no explicit parallel override; the bounded
single-slot Compose defaults are a newly added reproducible recommendation.
Concurrency below is **client load**, not a claim of server parallel execution.

Initial hardware run, 27/27 timed generations, all natural stops:

| Mode | Client concurrency | P95 whole response | Ollama VRAM bytes |
| --- | ---: | ---: | ---: |
| CPU | 1 | 2.419 s | 0 |
| CPU | 2 | 3.963 s | 0 |
| Partial | 1 | 1.782 s | 482,093,301 |
| Partial | 2 | 3.308 s | 482,093,301 |
| Full GPU | 1 | 0.200 s | 1,108,565,032 |
| Full GPU | 2 | 0.363 s | 1,108,565,032 |

Full GPU serial p95 was about **12.1x faster** than CPU in this short run. Peak
sampled GPU utilization during full-GPU generation was 58% / 83% at client load
one / two. Peak host GPU memory was 1835 / 1910 MiB (includes other processes).
The server log confirmed:

```text
load_tensors: offloading 7 repeating layers to GPU
load_tensors: offloaded 8/29 layers to GPU
load_tensors: offloading 27 repeating layers to GPU
load_tensors: offloaded 29/29 layers to GPU
```

Machine-readable evidence and its Markdown summary:
[offload matrix](../benchmarks/results/ollama_offload_qwen2_5-1_5b-q4_k_m_issue5.md).
These are small, warmed, text-only samples—not statistically stable production
p95, time-to-first-token, full application prompt testing, RAG, STT/TTS, PSTN,
multi-GPU, or clinical/transfer quality certification. Repeat with representative
history and more requests before increasing real call capacity.

A separate application-adapter smoke test constructed the real application
system/guardrail/catalog messages via `_construct_turn()` and sent three
single-user turns through `OllamaBackend` to `/api/chat`, using the demo profile
above and RAG disabled. All three returned nonempty responses with natural
`stop` completion: **0.409 / 0.243 / 0.419 s**, 1287–1290 prompt tokens and
29 / 42 / 78 output tokens. This verifies short application turns fit the demo
context; it does not verify accumulated conversation history or response quality.

## Verified no-device fallback and manual recovery

Keep `qwen2.5:1.5b` downloaded in the persistent model volume. It is also the
reduced-model fallback for larger local GGUFs; recovery needs no registry access.
Do not delete the named volume or run `down --volumes`.

If GPU use becomes unavailable:

1. Stop admitting new calls and inspect Ollama errors/residency. Setting
   `num_gpu=0` cannot fix a Docker GPU reservation failure before startup.
2. Set `OLLAMA_NUM_GPU=0`, keep the small model/context/token settings above,
   and set `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8`.
3. Recreate both services **without** the GPU override, preserving the model
   volume and project name:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
unset COMPOSE_FILE
docker compose -f docker-compose.yml up --build -d --force-recreate
curl --fail http://localhost:8000/health
.venv/bin/python benchmarks/ollama_concurrency_benchmark.py \
  --model-tag qwen2.5:1.5b --model-slug qwen2_5-1_5b-q4_k_m \
  --gpu-layers 0 --concurrency 1 --requests-per-worker 3 \
  --num-predict 96 --representative-turns --latency-budget 10 \
  --output-suffix cpu-recovery
docker compose -f docker-compose.yml exec ollama ollama ps
```

Resume only after the actual call path also passes. This is **operator-driven
recovery**, not an automatic retry/circuit breaker. Mid-stream retries could
duplicate spoken content and are not introduced here. Existing `lmstudio` and
`openai` providers remain available with their existing configuration; online
provider recovery was not tested and requires separate privacy/credential review.

For isolated verification, a temporary Ollama container used the existing model
cache read-only on loopback port 11435, with no GPU reservation and no
`/dev/nvidia*` nodes. Its log reported CPU inference and `total_vram="0 B"`.
Requesting all GPU layers first produced CPU residency, which correctly failed
the GPU benchmark gate (despite valid responses). Explicit CPU recovery then
passed 3/3 turns, natural stops, p95 **2.632 s**, and zero model VRAM:

- [Unavailable GPU detection](../benchmarks/results/ollama_offload_qwen2_5-1_5b-q4_k_m_issue5-no-device-gpu-request.md)
- [CPU recovery](../benchmarks/results/ollama_offload_qwen2_5-1_5b-q4_k_m_issue5-no-device-cpu-recovery.md)

The temporary container was removed. The main app/GPU deployment and private
dotenv were not changed. This simulates GPU unavailability, **not a physical
GPU crash or a separately tested physically CPU-only host**. Full deployment
CPU recreation/audio evidence is recorded separately in
[Issue #4 validation](NVIDIA-validation.md).

## Regression checks

The repository regression run passed **238 tests, 1 deselected**, with the
repository-standard Piper catalog settings (the host deployment uses a different
voice). The existing unrelated OpenAI streaming test uses an invalid async
context-manager mock and remains deselected, as in the Issue #4 baseline:

```bash
PIPER_DEFAULT_VOICE_ID=en-US-libritts-r-medium \
PIPER_MODEL_PATH=models/piper/en_US-libritts_r-medium.onnx \
PIPER_VOICES_CONFIG_PATH=app/core/piper_voices.json \
  .venv/bin/python -m pytest -q \
  -k 'not test_generate_stream_uses_openai_with_bearer_auth'
```

New tests cover streaming/non-streaming request options, preserving `num_gpu=0`,
unset defaults and invalid bounds, Compose server limits, GPU telemetry peaks,
missing NVIDIA tooling, representative prompt cycling, failed/empty responses,
silent GPU-to-CPU fallback, token truncation and latency gate failures, and
artifact filenames containing dots. Whitespace checks and editor diagnostics
for changed Python/config files passed.

## Artifact tracking

The ignore rules allow only these reviewed synthetic Issue #5 JSON/Markdown
artifacts; other runtime/caller results remain ignored. They are present locally
for review. **They are not committed yet**; keep Issue #5's committed-artifact
acceptance box open until a reviewed commit actually contains them.