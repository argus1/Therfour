# Local F5-TTS CUDA backend (Issue #7)

Select `TTS_BACKEND=f5_cuda_local` for local PyTorch inference. This is opt-in:
Piper, HTTP and Apple MLX deployments do not import the CUDA/F5 dependencies.
Audio returns through the existing application interface as mono float32 at
22,050 Hz. All call sessions share one lazily loaded model; initialization and
inference are serialized because F5 changes its seed/reference caches.

## Installation on Linux

Use the application's virtual environment, a working NVIDIA driver, and enough
disk/VRAM for F5 plus the other concurrently resident models. The demonstrated
combination is Python 3.12.3, PyTorch/torchaudio 2.5.1+cu124, F5-TTS 1.1.20,
and an RTX 2080 Ti (compute capability 7.5). Keep a wheel build that supports
your GPU architecture; a newer CUDA wheel is not necessarily compatible.

For the shared Whisper/F5 cuDNN pins, library-path remediation and strict
clean-environment smoke test, see
[CUDA/cuDNN compatibility](cuDNN-compatibility.md).

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements-f5-cuda.txt -r requirements-cuda.txt
.venv/bin/python -m pip check
.venv/bin/python benchmarks/cuda_compat_checker.py
```

The checker must report `compatible_for_local_cuda_f5=true`. Model weights and
Vocos are downloaded on first load unless cached. Keep the Hugging Face cache
between deployments and preload before accepting calls. This guide validates
the native venv deployment; it does not change the default CPU container image
or claim container validation for F5. Check pretrained-weight licensing before
commercial use. Use only a consented or synthetic reference recording.

## Configuration and startup

Configure the environment (or the application's local environment file):

```dotenv
TTS_BACKEND=f5_cuda_local
TTS_FALLBACK_BACKEND=piper
F5_CUDA_MODEL=F5TTS_v1_Base
F5_CUDA_DEVICE=cuda
F5_CUDA_REF_AUDIO_PATH=benchmarks/results/issue7/application/reference.wav
F5_CUDA_REF_AUDIO_TEXT=Take a deep breath. Small steps can help. Drink a glass of water and step outside.
F5_CUDA_PRELOAD=true
F5_CUDA_WARMUP_TEXT=Warming up the synthesis engine.
F5_CUDA_NFE_STEP=32
F5_CUDA_CFG_STRENGTH=2.0
F5_CUDA_SPEED=1.0
F5_CUDA_SEED=42
```

The reference path and exact transcript are **required**. The validator below
can generate that synthetic reference with Piper. Application startup does not
invent a reference or silently invoke Whisper to transcribe it. This backend
uses one configured reference voice; request voice/language labels do not load
additional voices. Speed aliases (`rate`, `speed`, `speakingRate`) override
configured speed; other options leave it unchanged.

FastAPI startup loads and synthesizes the warm-up text off the event loop.
Logs report the model, GPU, torch/CUDA builds, load time and startup result;
`app.state.tts_startup` records the selected backend, fallback and latency.
Disable `F5_CUDA_PRELOAD` only when first-call loading is intentional. The
startup latency includes load only when the process has not loaded F5 already.

Missing dependencies, bad CUDA devices/builds, failed model initialization,
OOM/inference errors and invalid audio become normal TTS backend errors. With
Piper fallback configured, the application and call-session paths recover via
Piper; a call session stays on Piper after its first primary failure. Failed
initialization is cached until the model/device/reference configuration changes
or the process restarts. Inference failures do not permanently poison other
sessions. With fallback disabled, errors propagate, including at startup.
Ensure the configured Piper binary, voice catalog and actual model files work.

## Repeatable host validation

The demonstration host has Lessac installed, rather than the catalog's default
LibriTTS voice. These explicit overrides use the legacy single-model resolver
without changing the user's voice configuration:

```bash
PIPER_BINARY="$PWD/.venv/bin/piper" \
PIPER_VOICES_CONFIG_PATH=/nonexistent \
PIPER_MODEL_PATH=models/piper/en_US-lessac-medium.onnx \
.venv/bin/python scripts/validate_f5_cuda.py \
  --results-dir benchmarks/results/issue7/application --runs 2
```

This verifies the CUDA checker, cold/warm synthesis through application
observability, startup warm-up and **real Piper** synthesis after injected
initialization and inference failures. It writes JSON plus non-silent WAVs.
Unset reference configuration to have it generate a synthetic reference;
otherwise it preserves the supplied reference and transcript.

Run the existing comparative script in two fresh processes:

```bash
TTS_RESULTS_DIR=benchmarks/results/issue7/comparison-a BENCHMARK_RUNS=2 \
  .venv/bin/python benchmarks/tts_comparison_benchmark.py
TTS_RESULTS_DIR=benchmarks/results/issue7/comparison-b BENCHMARK_RUNS=2 \
  .venv/bin/python benchmarks/tts_comparison_benchmark.py
```

The benchmark uses the application's CUDA implementation, fixed seed 42, a
separate deterministic Piper reference and independent output directories.
It records cold first-use including engine load, warm-up, warm repeated
latencies, exact configuration, reference hashes and CUDA compatibility.
Each passage has separate Piper/F5 WAVs plus a combined listening file that
selects successful CUDA synthesis ahead of MLX/HTTP. Outputs never overwrite
reference audio. Supplied references require matching transcript environment
variables. Model path is overridable using `PIPER_MODEL_PATH`.

MOS files are **listening-test inputs**, not measured human MOS scores. No
human listening panel or subjective quality score is claimed.

## Verified demo-host results — 2026-11-30

Driver 595.99.02; CUDA driver API 13.2; PyTorch CUDA build 12.4. Checker passes
with one RTX 2080 Ti and `cuInit=0`; dependency check reports no conflicts.

Application short sentence (2,432 ms generated audio, 32 steps, seed 42):

| Phase | Latency |
| --- | ---: |
| Initial process first-use, imports/load included | 135,921 ms |
| Warm repeat 0 | 1,703 ms |
| Warm repeat 1 | 1,594 ms |
| Injected inference failure → Piper | 3,062 ms |
| Injected initialization failure → Piper | 2,625 ms |

The first application run was substantially colder than subsequent processes;
it must not be presented as steady-state latency. Two independent comparison
runs used the same reference/transcript/configuration with two repeats per
passage and zero Piper/CUDA synthesis failures:

| Metric | Run A | Run B |
| --- | ---: | ---: |
| Piper cold first-use | 2,651 ms | 2,812 ms |
| F5 CUDA cold first-use | 19,190 ms | 17,671 ms |
| Piper easy / moderate / difficult warm mean | 951 / 1,325 / 1,300 ms | 765 / 1,120 / 1,394 ms |
| F5 CUDA easy / moderate / difficult warm mean | 2,894 / 3,378 / 4,973 ms | 2,841 / 3,391 / 5,095 ms |

All six independent passage WAVs **and** the combined WAV are byte-identical
between runs A/B. The reference SHA-256 also matches:
`662d6a1cd98e7db6871385c0475d725df485caad4df624d77819138f6045038c`.
Latency naturally varies; bitwise reproducibility on other drivers/GPUs is not
guaranteed. Warm F5 runs faster than real time for the short 2.4-second validation
sentence; end-to-end live-call suitability still depends on utterance length
and competition with STT/LLM. No concurrent full-stack GPU capacity claim is
made by this isolated TTS validation.

Local generated artifacts (ignored by Git) are under
[application validation](../benchmarks/results/issue7/application/application_validation.json),
[comparison A](../benchmarks/results/issue7/comparison-a/), and
[comparison B](../benchmarks/results/issue7/comparison-b/). Copy these directories
with a demo handoff. No large weights/audio are added to source control.

Regression validation: 101 focused tests passed. Full suite: 402 passed and
one existing OpenAI-stream test failed because it mocks `client.stream` as an
async function instead of an async context manager. With that known baseline
test deselected: 402 passed, 1 deselected. Tests used
`PIPER_DEFAULT_VOICE_ID=en-US-libritts-r-medium` and
`PIPER_VOICES_CONFIG_PATH=app/core/piper_voices.json` to avoid local voice
configuration overriding catalog assertions.