# STT Benchmark Harness

For the optional TensorRT Piper pilot, strict conversion/cache/fallback checks,
synthetic latency/memory evidence and the current `/Range` conversion blocker,
see [TensorRT pilot](../Documentation/TensorRT-pilot.md). No working engine,
optimized quality result or acceleration is claimed; default dependencies stay unchanged.

For the optional Riva ASR/TTS evaluation, hardware/licensing blockers, test
evidence and outstanding multilingual quality/latency measurements, see
[Riva evaluation](../Documentation/Riva-evaluation.md). No real Riva inference
results are available; loopback contract tests are not quality benchmarks.

For private live GPU utilization/VRAM/temperature, aggregate call/STT/LLM/TTS
correlation, a terminal viewer, and an off/on call-latency check, see
[GPU showcase telemetry](../Documentation/GPU-telemetry.md). Baseline/viewer modes
need no Python GPU packages or DCGM; all runtime captures are opt-in and bounded.

For a single stage-separated STT/LLM/TTS CPU versus NVIDIA run, cold/warm
latency, first-response timing, concurrency, GPU telemetry, and JSON/CSV/Markdown
demo artifacts, see [Inference benchmarks](../Documentation/Inference-benchmarks.md).
The local AIPerf-equivalent harness uses cached Whisper, Ollama, and F5 models;
it requires a dedicated Ollama server because it unloads the selected model.

For the Ollama CPU/partial-GPU/full-GPU comparison, synthetic support-turn
workload, JSON/Markdown evidence, latency budgets, and NVIDIA/CPU recovery
instructions, see [Ollama NVIDIA benchmarks](../Documentation/Ollama-NVIDIA.md).
The offload matrix unloads its selected model; run it on a non-call-serving
instance. Existing concurrency-only invocations remain supported.

This folder contains a reproducible benchmark harness to compare Whisper model tiers for Therfour.

For strict CPU/CUDA placement, model-load time, bilingual short/long audio,
full-generator latency/RTF, and process GPU memory, use
[whisper_device_benchmark.py](whisper_device_benchmark.py). It requires local
audio and already-cached models, never silently falls back, and writes JSON
and Markdown. See [the issue #6 validation record](../Documentation/Whisper-NVIDIA.md)
for the measured `base`/`small` matrix, reproduction, and fallback checks.

Primary comparison target:

- `small`
- `distil-large-v3`

Telephony sample source:

- https://github.com/voxserv/audio_quality_testing_samples

## What It Measures

For each model and each audio file, the harness records:

- decode latency (`elapsed_s`)
- audio duration (`duration_s`)
- real-time factor (`rtf = elapsed_s / duration_s`)
- transcript length (`text_chars`, `text_words`)
- detected language metadata
- robustness score (`robustness_score`) against the clean transcript for the same model+file

It writes both JSON and CSV outputs under `benchmarks/results/`.

It also records hardware metadata (`cpu`, `ram_gb`, `gpus`) and scenario metadata (`scenario`, `noise_file`, `target_snr_db`).

Robustness scoring details:

- baseline reference is the best clean transcript (highest `text_chars`) for that model+file
- transcripts are normalized (lowercase, punctuation stripped, spaces collapsed)
- score is `SequenceMatcher` ratio in `[0, 1]` where `1.0` means closest match to clean transcript
- model summary includes `avg_noisy_robustness`, `p50_noisy_robustness`, and `p10_noisy_robustness`

## Quick Start

From repo root:

```bash
/Users/argussun/Documents/Therfour/.venv/bin/python benchmarks/compare_whisper_models.py \
  --models small distil-large-v3 \
  --subdir testaudio \
  --device auto \
  --repeats 1
```

If samples are missing, the harness clones:

- `https://github.com/voxserv/audio_quality_testing_samples`

into:

- `third_party/audio_quality_testing_samples`

## Reproducibility Guidance

Use fixed settings when comparing models:

- same sample subset (`--subdir`)
- same language hint (`--language`)
- same decode parameters (`--beam-size`, `--temperature`, `--vad-filter`)
- same hardware and load conditions
- run at least 3 repeats for stable p95 comparisons

For preprocessing robustness experiments, keep these fixed too:

- same preprocessing profile (`--preprocess-profile`)
- same noise set and combo policy (`--noise-dir`, `--noise-combo-max-size`, `--noise-max-combinations`)
- same SNR sweep (`--noise-snr-db`)

Example with stronger statistical stability:

```bash
/Users/argussun/Documents/Therfour/.venv/bin/python benchmarks/compare_whisper_models.py \
  --models small distil-large-v3 \
  --subdir testaudio \
  --device auto \
  --repeats 3
```

## Useful Flags

- `--samples-dir`: custom location of sample repo
- `--no-auto-clone`: fail instead of cloning samples
- `--subdir {testaudio,orig,all}`: choose telephony-focused or source audio sets
- `--max-files N`: quick smoke-run limit
- `--compute-type`: override `auto` selection
- `--no-vad-filter`: disable Whisper internal VAD for controlled experiments
- `--preprocess-profile {telephony,none}`: run production-like codec/resample path or raw decode
- `--noise-dir`: directory of background noise files to mix with speech
- `--noise-snr-db`: SNR sweep values (supports negative SNR where speech is quieter than noise)
- `--noise-combo-max-size`: max simultaneous noise files in one scenario (default 2)
- `--noise-max-combinations`: cap generated noise combinations (default 12)
- `--no-edge-cases`: disable extra robustness scenarios (very low speech, clipped audio, leading noise)

## Stress-Test Example

Run all single noise files plus some pairwise combinations, with negative SNR sweeps:

```bash
/Users/argussun/Documents/Therfour/.venv/bin/python benchmarks/compare_whisper_models.py \
  --models small distil-large-v3 \
  --subdir testaudio \
  --device auto \
  --repeats 3 \
  --preprocess-profile telephony \
  --noise-dir benchmarks/ambient_noise \
  --noise-snr-db 0 -5 -10 \
  --noise-combo-max-size 2 \
  --noise-max-combinations 12
```

## Output Files

For each run:

- `benchmarks/results/whisper_benchmark_<RUN_ID>.json`
- `benchmarks/results/whisper_benchmark_<RUN_ID>.csv`

`RUN_ID` is UTC timestamp in `YYYYMMDDTHHMMSSZ` format.

## TTS CUDA quick-check (new hardware)

Before running local F5-TTS CUDA benchmarks on a new Linux machine, run:

```bash
python benchmarks/cuda_compat_checker.py
```

This prints a JSON report covering:

- `nvidia-smi` visibility and driver/runtime versions
- CUDA driver API init (`cuInit`)
- PyTorch CUDA build/runtime availability
- final boolean: `compatible_for_local_cuda_f5`

Then run the TTS comparison benchmark:

```bash
BENCHMARK_RUNS=1 python benchmarks/tts_comparison_benchmark.py
```

The raw benchmark JSON includes `config.cuda_compatibility`, `f5_cuda_local/*`
summary keys and explicit `cold`, `warmup`, and `warm` result phases. CUDA uses
the application implementation with a fixed seed and a separate reference WAV.
Independent backend WAVs are listening inputs, not computed human MOS scores.
The combined WAV prefers successful CUDA audio over MLX/HTTP. Configure
`TTS_RESULTS_DIR` for independent repeat runs and `PIPER_MODEL_PATH` to select an
installed voice. See
[the F5 CUDA deployment and validation record](../Documentation/F5-CUDA.md).

TTS benchmark artifacts are written under:

- `benchmarks/benchmarks/results/TTS/CUDA/`
