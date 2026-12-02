# NVIDIA inference benchmark: STT, LLM, TTS

## Tool choice and scope

Issue #9 permits NVIDIA AIPerf **or an appropriate local equivalent**. This
implementation uses [the inference harness](../benchmarks/inference_benchmark.py)
and NVIDIA's `nvidia-smi` telemetry. It does not install AIPerf or claim to produce
AIPerf-schema exports or NVIDIA-certified results.

[NVIDIA AIPerf](https://docs.nvidia.com/aiperf/) supports served inference;
its [upstream quick start](https://github.com/ai-dynamo/aiperf#quick-start)
includes Ollama's OpenAI-compatible chat endpoint, and its supported APIs include
OpenAI audio. Therfour's local faster-whisper iterator and serialized F5 waveform
API are **not OpenAI HTTP endpoints**. Adding serving shims would measure new
infrastructure rather than these application engines. The local equivalent is:

| Stage | Adapter | CPU / NVIDIA placement | First response |
| --- | --- | --- | --- |
| STT | cached faster-whisper, full segment iterator | CPU / CTranslate2 CUDA, both float32 | first nonempty segment |
| LLM | Ollama streaming `/api/generate` NDJSON | `num_gpu=0` / `-1`, verified with `/api/ps` | first nonempty content chunk (TTFT) |
| TTS | cached F5-TTS Python API, fixed reference and seed | PyTorch CPU / CUDA, checked against actual parameters | complete waveform, **not** streaming first audio |

Each stage/device runs in a new subprocess. Native crashes, missing libraries,
timeouts, and request failures fail the run rather than falling back to CPU or
Piper. A failed stage does not discard earlier results. Models are local-only;
Hugging Face/Transformers offline flags are set in workers. No model is pulled
from Ollama. Reference text avoids F5's separate ASR/download path.

Stages are deliberately separate: timings are **not** STT→LLM→TTS pipeline,
WebSocket, telephony, networked STT/TTS, or simultaneous three-model VRAM/call
capacity measurements. Only Ollama includes HTTP transport.

## Fixed workload and load profiles

[The synthetic workload](../benchmarks/inference_workload.json) has three short
support prompts and three reply texts. A supplied synthetic WAV is reused as
the STT input and immutable F5 conditioning reference; supply its exact transcript.
Only synthetic/public test speech should be used in publishable reports.

- STT deterministically tiles/crops the WAV from its start to four seconds,
  mono 16 kHz. Language English, beam/best-of 1, temperature 0, VAD off,
  previous-text conditioning off. The complete lazy generator is consumed.
- LLM uses seed 42, temperature 0, context 2048, maximum 48 generated tokens.
  Natural EOS is allowed, so tokens/request can differ; actual token counts and
  termination reasons are exported. There is no fixed-length or accuracy claim.
- F5 uses the same model/reference/transcript/text order, seed 42, speed 1,
  guidance 2 and NFE setting for CPU/CUDA. F5's native checkpoint loader uses
  **float32 CPU versus float16 CUDA** on this hardware; the actual dtype is
  exported. Thus the F5 result compares native deployment configurations, not
  an equal-precision kernel microbenchmark. Audio duration can differ slightly.
- Defaults: concurrency 1/2/4, 12 requests **at each level**, one unscored warmup,
  four CPU threads. Index modulo payload count gives the same order/count for
  CPU and CUDA. STT uses `num_workers=max(concurrency)` in both modes. Model
  request batch=1; Ollama's internal scheduler can batch requests.
- This is a finite closed-loop worker-pool workload without arrival-rate or
  caller-think-time simulation. At most C requests execute at once. Recorded
  request latency excludes executor backlog (`executor_queue_s` is separate),
  but includes F5's internal lock queue. Throughput divides **successful**
  requests/output units by the entire measured profile wall time, including
  failures and executor overhead. Failed requests are excluded from latency
  percentiles and remain visible in failure counts/raw samples.
- F5's lock intentionally preserves the application's seed/cache serialization;
  increasing caller concurrency does not imply concurrent F5 kernels.

Cold start = fresh worker adapter setup (including heavy imports, file validation,
STT checkpoint hashing, model construction) + first inference. For Ollama the
model is explicitly unloaded first; server startup is **not** included, but model
load and CUDA initialization are. Disk, OS, driver JIT and download caches may
already be warm. `setup_s`, cold request latency, Ollama model-load time and
warmup samples remain separate in JSON. Warm start is reported as resident-model
request/first-response p50/p95. A hard stage timeout contains native stalls;
HTTP has a separate socket timeout. Use generous cold-start timeouts on new GPUs.

## Setup and reproduction

Use the [shared CUDA compatibility profile](cuDNN-compatibility.md) and
[F5 setup](F5-CUDA.md). No new Python dependencies are required beyond existing
STT/Ollama dependencies and optional pinned F5 dependencies. Avoid unconstrained
benchmark-extra installs into an already validated CUDA environment.

The original GPU application and Ollama services need not be rebuilt or changed.
Start a **dedicated, co-located** Ollama instance using the same cached models:

```bash
docker run -d --name therfour-issue9-ollama --gpus all \
  -p 127.0.0.1:11435:11434 \
  -v therfour_ollama_data:/cache:ro \
  -e OLLAMA_MODELS=/cache/models -e OLLAMA_NO_CLOUD=1 -e OLLAMA_NOPRUNE=1 \
  -e OLLAMA_NUM_PARALLEL=2 -e OLLAMA_MAX_LOADED_MODELS=1 \
  ollama/ollama:latest
curl --max-time 10 --retry 30 --retry-connrefused --retry-delay 1 \
  -fsS http://127.0.0.1:11435/api/version
```

Use your deployment's volume name and pin the image digest for repeat experiments.
Inspect server logs to confirm GPU discovery is complete. A responsive API alone
does not prove GPU discovery/model initialization has finished. The measured image
ID and version are recorded below. Never point `--allow-model-unload` at an active
call-serving instance. This flag acknowledges unloading, not automated isolation.

Supply a previously cached Whisper model directory (must contain model weights,
config and tokenizer), or use `--whisper-model small --local-cache /path/to/hub`.
If copying Hugging Face snapshots, resolve **nested symlinks** to the actual
blobs; copying a snapshot directory alone can leave broken links. Download models
as a separate provisioning step, not within the measured run.

Example using a user-supplied synthetic reference and local models:

To prepare synthetic audio from a cached Piper voice (outside measured timing):

```bash
mkdir -p benchmarks/results/issue9
printf '%s\n' 'Take a deep breath. Small steps can help. Drink a glass of water and step outside.' | \
  .venv/bin/python -m piper --model models/piper/en_US-lessac-medium.onnx \
  --noise-scale 0 --noise-w-scale 0 --output-file benchmarks/results/issue9/reference.wav
```

Piper is an existing optional benchmark dependency. Use the same voice/config and
Piper version; zero noise removes random voice sampling. The measured report hashes
the resulting WAV so byte-identical input can be checked rather than assumed.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python benchmarks/inference_benchmark.py \
  --audio /path/to/synthetic-reference.wav \
  --reference-text 'Exact spoken words in that WAV.' \
  --whisper-model /path/to/cached/whisper-small \
  --llm-model qwen2.5:1.5b --ollama-url http://127.0.0.1:11435/api/generate \
  --allow-model-unload --concurrency 1 2 4 --requests 12 \
  --warmup 1 --nfe-step 32 --cpu-threads 4 --request-timeout 600 \
  --timeout 3600 --output-prefix benchmarks/results/inference
```

On hosts without correctly configured CUDA library lookup, prefix the command
with the validated wheel directories, **not** a mismatched system CUDA tree:

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
```

Adjust Python minor-version paths for the selected environment; this command only
changes the current shell, not application dotenv. On CPU-only hosts use
`--devices cpu`; to debug one adapter use `--stages stt`, `llm` or `tts`.
Missing CUDA must produce an explicit failed case; do not treat it as a CPU result.
For sustained-load evidence increase `--requests` (e.g. 120), repeat full runs,
and compare recorded elapsed times, errors, thermal/load conditions and percentiles.

Cleanup only the temporary server:

```bash
docker rm -f therfour-issue9-ollama
```

## Artifacts and telemetry

The output prefix produces JSON (hardware, driver, runtime/package versions,
settings, hashes, raw requests, errors, cold/warm/GPU data), flat CSV for a slide
or spreadsheet, and a compact Markdown table also printed to the terminal.
Worker JSON/logs stay in a neighboring `_workers` directory. Exit 0 means every
requested case and measured/warmup request passed; errors/native exits/timeouts
give exit 1 and explicit failure summaries.

GPU telemetry polls `nvidia-smi` about every 100 ms during cold inference and
each warm profile; model setup can happen outside those windows. Peak memory and
utilization are **host-wide per physical UUID**, not process attribution or proof
of GPU execution. CPU runs can show GPU usage from the desktop/other processes.
Missing/unsupported telemetry is unknown (`null`/N/A), never zero. Polling misses
short peaks; an external/remote Ollama server needs its own telemetry. Placement
is independently checked through CT2, F5 parameters and Ollama residency.

## Measured demo on this host

The reviewed synthetic evidence is [JSON](../benchmarks/results/inference_issue9.json),
[CSV](../benchmarks/results/inference_issue9.csv), and
[terminal/slide summary](../benchmarks/results/inference_issue9.md).
These are local artifacts, not a claim that changes have been committed/pushed.

- NVIDIA RTX 2080 Ti, 11 GiB VRAM, driver **595.99.02**; actual PyTorch build
  **2.5.1+cu124 / CUDA 12.4**. Driver-advertised maximum CUDA 13.2 is not the
  installed runtime. Linux x86_64, Python 3.12.3, host CPU/RAM details in JSON.
- Existing native environment was used; see issue #8's compatibility caveats.
  No environment rebuild, dependency upgrade, dotenv edit or application restart.
- Whisper small cache revision `536b0662742c02347bc0e980a01041f333bce120`,
  F5 `F5TTS_v1_Base`, Ollama **0.40.19**, Qwen2.5 1.5B Q4_K_M,
  digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.
- Dedicated Ollama image ID
  `sha256:7e8c7ba387b11b09dcce1eff1118b1ab433564ed263434a7730c209f2ee346f4`,
  parallel=2, max-loaded-models=1; GPU log confirms 29/29 layers offloaded.
- Demo settings: four requests at C=1 and C=2, one warmup, NFE=8 (reduced-cost
  **performance demo**, not production quality validation), all other workload
  settings as above. Reference generated separately with cached Piper lessac:
  “Take a deep breath. Small steps can help. Drink a glass of water and step outside.”
  The input WAV/model caches remain ignored; report hashes permit checking inputs.
  The Piper preparation command above regenerates the source without relying on
  earlier ignored validation files; timings will not be byte-for-byte identical
  and the source WAV hash must be checked when comparing hosts.
- Shared workstation, desktop GPU activity and OS caches introduce variability.
  Four samples per profile are illustrative, **not statistically stable p95s**
  or a production sustained-capacity claim.
- Initial attempts correctly failed for a broken snapshot copy, a server still
  starting and the initial CUDA model cold request exceeding 120 s. Provisioning
  was corrected and the HTTP cold timeout raised to 600 s; no fallback was used.

The exact final command and measured table are in the linked summary. For a live
demo, display that summary or import the CSV; do not run long CPU F5 synthesis
on stage. No quality, MOS, word-error-rate or end-to-end conversational SLA is
inferred from this performance run.

Final matrix: **6/6 cases, 48/48 measured warm requests**, plus successful cold
and warmup requests. Illustrative serial warm medians:

| Stage | CPU seconds | NVIDIA seconds |
| --- | ---: | ---: |
| STT | 6.443 | 0.200 |
| LLM | 1.608 | 0.116 |
| TTS (native precision differs) | 42.857 | 0.362 |

## Regression validation

[CPU-safe benchmark tests](../tests/test_inference_benchmark.py) cover CLI and
payload validation, failed-request accounting, streaming TTFT, lazy STT iteration,
device checks, F5 locking/invalid audio, exports and native worker failures.
Benchmark-focused tests: **189 passed**. Full suite: **546 passed, 1 deselected**:

```bash
PIPER_DEFAULT_VOICE_ID=en-US-libritts-r-medium \
PIPER_MODEL_PATH=models/piper/en_US-lessac-medium.onnx \
PIPER_VOICES_CONFIG_PATH=app/core/piper_voices.json \
.venv/bin/python -m pytest -q -k 'not test_generate_stream_uses_openai_with_bearer_auth'
```

The catalog default remains libritts for selection tests while the benchmark's
actual installed synthesis model is lessac. The deselected OpenAI async-mock
streaming test is a pre-existing unrelated failure. An initial full-suite run
used a missing libritts binary and encountered a transient Docker CLI version
timeout; the corrected run above passed without changing application code/tests.
Editor diagnostics and `git diff --check` are clean. The dedicated benchmark
container was removed; the original app and Ollama containers were not restarted.
