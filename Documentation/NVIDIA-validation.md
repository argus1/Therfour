# Issue #4 runtime validation record

These observations apply to one Linux/NVIDIA host, not the full compatibility
matrix. See [NVIDIA setup](NVIDIA.md) for repeatable commands and prerequisites.

## Environment

| Component | Observed version/device |
| --- | --- |
| Host | Ubuntu 24.04.4 LTS; kernel 6.12.85-061285-generic |
| GPU | NVIDIA RTX 2080 Ti; 11264 MiB |
| Driver | 595.99.02 |
| Docker Engine / Compose | 29.10.1 / v5.8.1 |
| NVIDIA Container Toolkit | 1.20.2 |
| Ollama | 0.40.19 (`ollama/ollama:latest` at validation time) |
| GPU app | Python 3.11; CTranslate2 4.9.1; faster-whisper 1.2.1 |
| CUDA libraries | cuBLAS 12.4.5.8; cuDNN 9.1.1.17 |
| VAD libraries | Torch 2.15.0+cpu; Torchaudio 2.11.1+cpu |

Whisper used `small`, English, CUDA/float16 in GPU mode and CPU/int8 in CPU
mode. TTS used Piper `en_US-lessac-medium`. RAG was disabled for this isolated
deployment smoke test. The local Kunoichi GGUF was registered as
`issue4-kunoichi:latest`; no caller audio or Twilio credentials were needed.

## Verified GPU behavior

- Toolkit sample container and both Compose services exposed the RTX 2080 Ti
  through `nvidia-smi`; CTranslate2 enumerated one CUDA device.
- Health returned `status: ok`. A cold import uploaded the GGUF through the
  current Ollama blob/files API and registered the model successfully.
- Actual Ollama generation succeeded; `ollama ps` reported **100% GPU**.
  API residency reported `size_vram=4728616385` bytes, equal to resident model
  size. A real Whisper CUDA model load and consumed lazy decode passed.
- A local two-turn audio call exercised real Silero VAD, faster-whisper,
  Ollama, and Piper, emitted nonempty μ-law audio, and processed the stop event.
  Turn latencies were **35.591 s / 8.104 s**. The local report is
  `benchmarks/results/issue4-local-audio-gpu.json` (ignored runtime artifact).
- Restarting both services recovered health and GPU visibility. The registered
  model digest and hashes of the host dotenv, benchmark source, and GPU report
  remained unchanged. App startup reused the existing model registration.
- The private dotenv and host virtual environment were not copied into the
  built application image. Both modern and legacy benchmark result/config
  directories are bind-mounted; model and Whisper caches use persistent storage.
- After CPU validation, the latest GPU target was rebuilt and both services
  recreated with `NVIDIA_GPU_COUNT=1`. Docker inspection confirmed count one
  on each service, visibility/health passed again, and bounded Ollama generation
  succeeded with the original model digest and full GPU residency preserved.
  The repeated two-turn GPU audio test passed in **42.871 s / 6.539 s**, with
  a processed stop event and report
  `benchmarks/results/issue4-local-audio-gpu-restored.json`. Another restart
  preserved the model digest, dotenv, RAG/benchmark config, and all three audio
  reports; health and both containers' GPU visibility passed again.

Model digest after registration/restart:
`e30be293ce3897b03dc9b46e83185fed5f48132f83d34e6e04d8b234ae769144`.
Initial GPU report SHA-256:
`587ee9769c7f3ae331afb5e03ed73845924d551ba45ae3ad68db8b9b33607e64`.

## Verified CPU fallback and limitation

The base Compose deployment built and started its CPU target successfully.
Both services had empty Docker GPU device requests and no `/dev/nvidia*`
device nodes. CTranslate2 saw zero CUDA devices, Torch had no CUDA build,
Whisper used CPU/int8, health passed, and Ollama generation reported **100% CPU**.
This was a GPU-equipped host with GPU access disabled in the containers, **not
a separately tested physically CPU-only host**.

An unbounded two-turn CPU audio attempt failed with an LLM read timeout on its
second turn. A bounded retry passed both turns and the stop event using an
alias of the same weights (`issue4-cpu-smoke:latest`) with `num_predict=32`,
`OLLAMA_TIMEOUT=600`, `LLM_TIMEOUT=600`, and validator timeout 660 seconds.
The report is `benchmarks/results/issue4-local-audio-cpu.json`; turn latencies
were **145.995 s / 38.510 s**. The token cap truncates responses. This proves a
bounded inference/audio smoke path, **not production CPU latency or response
quality**, and does not change the application's default timeout settings.

## Regression checks

The selected regression suite passed: **209 passed, 1 deselected**. Standard
Piper catalog environment overrides were used for tests, without changing the
local deployment configuration. The deselected existing test
`test_generate_stream_uses_openai_with_bearer_auth` uses `AsyncMock` for an
HTTPX asynchronous context manager and fails independently of this work.
Patch whitespace checks and editor diagnostics for changed deployment/Python
files passed.

## Remaining acceptance gaps

- An actual Twilio/PSTN network voice call has not been performed. The local
  synthetic transport does not certify webhooks, network timing, real-time
  media delivery, or telephone disconnect behavior.
- A separate physically CPU-only host has not been tested.

Leave those corresponding Issue #4 checklist items open. Do not infer complete
voice-call acceptance from health, text generation, or synthetic audio alone.