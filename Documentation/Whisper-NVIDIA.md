# faster-whisper CUDA acceleration — issue #6

## Runtime behavior

- Native `WHISPER_DEVICE` accepts `cpu`, `cuda`, or `auto`. CPU/INT8 remains
  the default; the [GPU Compose override](../docker-compose.gpu.yml) selects
  CUDA/FP16 using `GPU_WHISPER_DEVICE` and `GPU_WHISPER_COMPUTE_TYPE`.
- At lazy model load, [compute selection](../app/services/whisper_runtime.py)
  queries the installed CTranslate2 runtime, not PyTorch. Supported explicit
  compute types are honored, including CUDA `int8_float16`. Unsupported types
  log a warning and negotiate FP16 → INT8/FP16 → INT8 → FP32 on CUDA, or
  INT8 → INT8/FP32 → FP32 on CPU. `auto`/`default` use these preferences too.
  This is capability negotiation, not a VRAM sizing estimator: request
  `int8_float16` explicitly for lower GPU model memory.
- [The STT backend](../app/services/stt.py) logs requested and selected
  device/compute type during loading and when ready. Model construction,
  decoding, **and lazy segment iteration** are protected against CUDA
  `RuntimeError`/`OSError`: discard the failing GPU model and retry the audio
  once on CPU with supported INT8/FP32. Partial GPU transcripts are discarded.
- CPU recovery is independent of the language/beam retry setting and Sherpa
  fallback. Results carry `fallback_used=true`; subsequent calls reuse CPU
  without repeatedly initializing a broken CUDA backend. Recreate the backend
  (normally restart the app) to attempt CUDA again. CPU failures still propagate
  to the existing Sherpa/dispatcher handling; this is not an unbounded retry.
- Backend calls are serialized so no thread replaces a model while another
  is consuming its lazy iterator. This trades parallel STT throughput for
  safe model replacement in the current single-call-oriented deployment.
- Startup visibility checks remain in [GPU diagnostics](../app/services/gpu_diagnostics.py).
  Enumeration alone does not prove library compatibility; a real decode does.
  Fatal native-process aborts, host driver hangs, and Docker refusing to start
  with an unavailable GPU reservation cannot be recovered by Python exceptions.
  Omit the GPU override when deploying without a GPU.

To auto-detect multiple languages, leave `WHISPER_LANGUAGE` unset. A private
dotenv pinned to `en` intentionally forces English; validation below explicitly
set the in-memory language setting to `None`, without editing the dotenv.

## Verified compatibility

Recorded on the machine clock at **2026-11-30 07:54 UTC** (the editor session
date was November 29). Tests used disposable containers from the existing GPU
image, with the working source bind-mounted read-only. Running app/Ollama
containers were not rebuilt, restarted, or modified to deploy these changes.

| Component | Observed |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2080 Ti, 11,264 MiB |
| Driver | 595.99.02 |
| faster-whisper | 1.2.1 |
| CTranslate2 in GPU image | 4.9.1 |
| cuBLAS wheel | nvidia-cublas-cu12 12.4.5.8 |
| cuDNN wheel | nvidia-cudnn-cu12 9.1.1.17 |
| CUDA supported types | float16, float32, int8, int8_float16, int8_float32 |
| CPU supported types | float32, int16, int8, int8_float32 |

`ctypes.CDLL` successfully loaded both `libcublas.so.12` and `libcudnn.so.9`.
CUDA model construction and full real audio decoding then passed for **base
and small**, which exercises library loading beyond device enumeration.
The [Dockerfile](../Dockerfile) GPU target supplies CUDA 12.4/cuDNN 9.1 wheels
and CTranslate2 4.5–4.x with their library directories on `LD_LIBRARY_PATH`.
The native test venv had CTranslate2 4.7.1; hardware runs used the container's
4.9.1. This validates this combination, not every allowed dependency version.

## Benchmark evidence

- [Raw JSON](../benchmarks/results/whisper_device_issue6.json)
- [Generated Markdown](../benchmarks/results/whisper_device_issue6.md)
- [Benchmark CLI](../benchmarks/whisper_device_benchmark.py)

**48/48 decodes passed**: two models × CPU/CUDA × English/Spanish × 4/12 s
× three repeats. Every run had a nonempty transcript and the expected
auto-detected language. CPU selected INT8 (CTranslate2 reports `int8_float32`);
CUDA placement was explicitly checked as `cuda`/`float16`, not inferred from
memory use. The harness fails nonzero on model/placement/decode errors or
empty text, and never uses the application's automatic CPU fallback.

Representative **12-second** profiles (seconds, lower is better):

| Model | Language | CPU p50 / p95 | CUDA p50 / p95 | CPU / CUDA p50 RTF |
| --- | --- | --- | --- | --- |
| base | en | 1.971 / 2.011 | 0.162 / 0.168 | 0.164 / 0.014 |
| base | es | 2.052 / 2.063 | 0.156 / 0.157 | 0.171 / 0.013 |
| small | en | 6.257 / 6.301 | 0.321 / 0.326 | 0.521 / 0.027 |
| small | es | 6.251 / 6.384 | 0.298 / 0.301 | 0.521 / 0.025 |

Load times CPU/CUDA were **0.779/0.424 s** for base and **10.253/0.597 s**
for small. These include local cache resolution, not downloads. Sampled CUDA
process memory reached **426 MiB** (base) and **874 MiB** (small).

Methodology and limitations:

- Four CPU threads, beam 1, no VAD, language auto-detection, no warmup.
  Full lazy iterator consumption is timed; audio file loading/resampling and
  telemetry setup/teardown are excluded. Application tests separately used
  the production beam/VAD settings. `RTF = latency / actual audio seconds`.
- Three repeats per profile are a smoke comparison, not production tail
  certification. The first base CUDA 4-second English decode includes cold
  initialization: its p50/p95 are 0.099/3.310 s; do not hide that cold cost.
- English was synthetic Piper `en_US-lessac-medium`; Spanish was synthetic
  espeak-ng `es`, speed 145. Source durations were 7.485/9.427 s, then
  deterministically repeated/cropped to 4/12 s. SHA-256 values are in JSON.
  No caller recordings, secrets, or downloaded model weights are in evidence.
  Two attempted Spanish Piper voices were incompatible with the installed
  old Piper phoneme parser; espeak-ng ran in a disposable container instead.
- The transcripts are meaningful English/Spanish, but contain recognition
  errors (especially base with robotic Spanish). This is execution/language
  smoke coverage, **not WER, clinical, telephony-noise, or accuracy certification**.
- NVIDIA telemetry uses the benchmark PID, sampled at 100 ms. Short decode
  windows may have null peaks, meaning unknown rather than zero. A retained
  CUDA context can consume memory even during a later CPU case (160 MiB was
  observed); that does not imply CPU inference was accelerated. Use observed
  CTranslate2 placement. JSON includes raw samples and timing boundaries.
- Hardware is shared; no claim of isolated GPU utilization, physical GPU
  fault testing, live PSTN calls, or medium/large model coverage is made.

### Reproduce

Provide local English and Spanish WAVs and already-cached `base`/`small`
models. The harness never downloads models or audio implicitly. Models may
also be complete local model directories (`model.bin`, `config.json`,
`tokenizer.json` required). From the repository root in an environment with
the dependencies and CUDA libraries configured:

```bash
python benchmarks/whisper_device_benchmark.py \
  --models base small --devices cpu cuda --durations 4 12 \
  --languages en es --samples en=/path/en.wav --samples es=/path/es.wav \
  --repeats 3 --output-prefix benchmarks/results/whisper_device_issue6
```

The recorded invocation used the existing GPU image, read-only workspace
and input mounts, the Hugging Face cache volume, and the results bind mount.
It additionally used `--pid=host` so NVIDIA's host PIDs match Python's PID for
process telemetry. This is a validation-only permission, **not required or
recommended for the app deployment**. Without matching PID namespaces,
memory may be unknown; on a remote GPU server run telemetry on that server.
The exact Python argv and all decode arguments are recorded in JSON.

## Application recovery checks

These used the changed STT source in isolated containers and `base`, not just
the raw benchmark API:

1. **CUDA:** real English and Spanish audio passed through `_WhisperBackend`
   with auto language detection, VAD and production decode settings. Both
   returned useful nonempty transcripts on CUDA/FP16 with no fallback.
2. **Real missing-device initialization:** a container launched **without**
   `--gpus` reported zero CTranslate2 CUDA devices. Requesting CUDA raised
   `CUDA driver version is insufficient for CUDA runtime version` during
   capability probing. The public async `stt.transcribe()` path logged the
   failure, loaded CPU/INT8, and returned valid English and Spanish results,
   both with `fallback_used=true`. The second call reused the CPU model.
3. **Lazy inference failure:** after successful real CUDA decoding, a controlled
   failing segment generator was injected into only that GPU model instance.
   The CUDA `RuntimeError` was caught during iteration and real CPU decoding
   completed the same audio. This tests recovery, not a physical GPU fault.
4. Logs included `Loading Whisper model 'base': device=cuda compute_type=float16`,
   `Whisper model ready: device=cuda compute_type=float16`, and the failure
   reason followed by `Whisper model ready: device=cpu compute_type=int8`.
5. The primary `/health` endpoint remained `ok` afterward. All validation
   containers were disposable; no temporary issue #6 container remained.

## Automated regression

[Runtime tests](../tests/test_whisper_runtime.py) add 50 mocked cases for
capability selection, load/direct/lazy decode failure, persistent CPU reuse,
bounded CPU errors, auto-device detection, logging, and concurrent calls.
[Benchmark tests](../tests/test_whisper_device_benchmark.py) add 32 cases for
placement, failure reporting, metrics, and telemetry. They need no GPU or
model downloads. Existing STT tests remain unchanged.

Full suite: **320 passed, 1 deselected** using the existing standard Piper
catalog overrides and excluding the previously documented unrelated OpenAI
streaming async-context-manager mock failure:

```bash
PIPER_DEFAULT_VOICE_ID=en-US-libritts-r-medium \
PIPER_MODEL_PATH=models/piper/en_US-libritts_r-medium.onnx \
PIPER_VOICES_CONFIG_PATH=app/core/piper_voices.json \
python -m pytest -q -k 'not test_generate_stream_uses_openai_with_bearer_auth'
```

No commit, push, private dotenv edit, or primary service redeployment was
performed as part of this issue. Rebuild/redeploy the app deliberately to
activate these source changes in the long-running container.