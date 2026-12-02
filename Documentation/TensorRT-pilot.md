# TensorRT Piper pilot — issue #12

## Decision: NO-GO for the demo (2026-11-30)

The existing Piper `en_US-lessac-medium` ONNX model was selected as the
lowest-risk TTS candidate: the model is already present, has an existing Piper
fallback, and does not require exporting or changing Whisper/F5 checkpoints.
The actual NVIDIA runtime initializes, but **native TensorRT conversion fails
at the model's dynamic-duration `/Range` operator**. No working engine, optimized
audio, TensorRT inference latency, TensorRT inference memory measurement, or
speedup is claimed. Keep the existing event configuration unchanged.

This is a bounded feasibility pilot, not a production acceleration backend.
An opt-in adapter and reproducible benchmark are provided so compatibility can
be re-evaluated without touching the default backend or dependency profile.

## Verified compatibility and blocker

| Component | Observed on demo host |
|---|---|
| OS / Python | Linux x86_64 / Python 3.12.3 |
| GPU | NVIDIA GeForce RTX 2080 Ti, compute capability 7.5 |
| Driver | 595.99.02 |
| Native TensorRT | `trtexec` 10.16.1, NVIDIA package 10.16.1.11 with CUDA 13.2 libraries |
| Default Python TensorRT package | Not installed; not required |
| Piper / ONNX Runtime | 1.4.2 / 1.25.1 (CPU provider for the existing subprocess) |
| Model | ONNX IR 8, opset 15, PyTorch producer 2.0.0 |
| Model SHA256 | `5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f` |
| Conversion profile | Batch 1; phoneme lengths min 8 / opt 80 / max 512; FP32, TF32 disabled; 1024 MiB workspace |

`nvidia-smi` driver capability is not the installed CUDA runtime version. The
native TensorRT packages are separate from the application's CUDA 12.4 wheel
profile. The pilot runs native TensorRT only in child processes; it does not
load these libraries into the application process or upgrade Torch/cuDNN.

The real conversion exits 1 after successful CUDA initialization. At node 2349,
`Range -> /Range_output_0`, TensorRT reports:

> Network input scales is a shape tensor and must have type Int32 or Int64.
> Type is Float. Invalid Node - /Range.

The model's floating-point synthesis controls participate in a data-dependent
output-length calculation. This is a parser/model-shape incompatibility, not a
missing GPU or an inference speed measurement. Blindly casting `scales` to an
integer, fixing output lengths, or replacing duration operators could change
speech timing and quality; no such model surgery was performed for this
low-risk pilot. Other TensorRT versions/models have not been certified.

The final command's native log explicitly confirms `Memory Pools: workspace:
1024 MiB` and `Precision: FP32`. TensorRT accepts `1024M`, not `1024MiB`, for
the workspace suffix; the latter silently means a much smaller pool here.
The independent initial conversion without an explicit workspace cap fails at
the same `/Range` node, too.

## Implementation and safety boundaries

- [Pilot runtime](../app/services/piper_tensorrt.py): offline FP32 conversion,
  engine publication, compatibility checks, and optional isolated inference.
- [TTS integration](../app/services/tts.py): explicit `piper_tensorrt` selection,
  executor offload, existing voice/options resolution, canonical resampling,
  and existing-Piper fallback with truthful backend/fallback telemetry.
- [Benchmark](../benchmarks/piper_tensorrt_benchmark.py): three representative
  synthetic passages, repeated end-to-end timings, audio validity, device memory
  sampling, optional offline Whisper transcription/WER, JSON and Markdown.
- [Optional frontend dependencies](../requirements-tensorrt.txt): Piper Python
  API only. Provision NVIDIA `trtexec` and matching native libraries separately;
  no TensorRT pip package, PyCUDA, or ONNX exporter is needed by this route.

No live call builds or downloads an engine. A missing, incompatible, corrupt,
or unbuildable engine fails closed to the existing Piper backend, even if
`TTS_FALLBACK_BACKEND=none`. A session stays on Piper after its first failure.
The benchmark calls the strict TensorRT runtime directly: fallback audio can
**never** masquerade as TensorRT output or a successful acceleration sample.

The disk cache key includes model and voice-config SHA256, TensorRT CLI version
and binary SHA256, exact GPU UUID/name/driver/compute capability, OS/architecture,
precision, shape profile, workspace cap, and CUDA/TensorRT library candidate
paths/sizes/mtimes plus `LD_LIBRARY_PATH`. Candidate libraries come from `ldd`,
`ldconfig`, and the configured library path: recent `trtexec` versions dynamically
load libraries that do not appear in `ldd` alone. This is conservative candidate
inventory, **not** a claim that every candidate library was loaded. Unrelated
candidate-library updates can therefore require a rebuild.

The manifest contains an engine checksum. Engine and metadata are published
only after native conversion succeeds; failed temporary builds are removed.
Validation runs before native deserialization, and native crashes/nonzero exits,
timeouts, invalid JSON, empty/nonfinite/silent output, and out-of-profile text
all raise errors handled by application fallback. Engines and manifests must be
trusted, locally owned artifacts; checksums are not signatures. Do not replace
or clean engine files while live calls are using them. The pilot supports only
physical device 0 without device remapping; `LD_PRELOAD` is rejected.

Inference, if a compatible engine becomes available, uses Piper's existing
phonemization/synthesis frontend and a `trtexec` process **per sentence**. The
current successful-engine path is contract-tested with mocks, not validated on
real optimized audio. It includes startup and JSON transfer overhead and must
not be described as a warm in-process TensorRT kernel benchmark. Missing optional
frontend/runtime dependencies trigger fallback; no optional imports happen on
the ordinary Piper/default TTS path.

## Reproduce the offline assessment

Run from the repository root with the existing voice/config and Piper executable.
The following writes only synthetic numeric evidence and returns **2** while
conversion is blocked; it still measures the current Piper baseline:

```bash
PIPER_BINARY="$PWD/.venv/bin/piper" .venv/bin/python -m benchmarks.piper_tensorrt_benchmark \
  --model models/piper/en_US-lessac-medium.onnx \
  --output benchmarks/results/piper_tensorrt_issue12.json \
  --runs 3 --conversion-timeout 180
```

Use `--trtexec` for an explicitly selected compatible native executable and
`--cache-dir` for a dedicated writable local cache. Models and configs are never
downloaded. A successful build writes a checksummed plan/manifest; later runs
reuse only an exactly compatible cache. A corrupt cache is rejected rather than
silently rebuilt during calls; remove its local plan/manifest offline and rerun
conversion. Native artifacts and optional synthetic WAVs are ignored by Git.

`--save-audio` saves listening inputs, not computed human MOS scores.
`--whisper-model /absolute/local/model/directory` enables transcription/WER for
optimized output if conversion succeeds. The model directory must already
contain `tokenizer.json`; `local_files_only=True` is also enforced. WER is a
proxy with case/punctuation normalization, not a perceptual quality pass or an
automatic acceptance threshold. Numeric/date pronunciation still requires
review of spoken references. Without this option quality is `not_evaluated`;
an exit code 0 means successful valid-audio measurement, **not** quality approval.

Do not enable `TTS_BACKEND=piper_tensorrt` for the event. Configuration is shown
commented out in [.env.example](../.env.example); defaults, Docker images,
Compose files, and the user's dotenv were not changed.

## Measured evidence

Reviewed final artifacts:
[JSON](../benchmarks/results/piper_tensorrt_issue12.json) and
[Markdown](../benchmarks/results/piper_tensorrt_issue12.md).
They contain only synthetic benchmark text, machine metadata, and numeric/native
diagnostics; no caller audio or engine binary is included.

| Metric | Final observation |
|---|---|
| Current backend | Existing Piper CPU subprocess, not a CUDA baseline |
| Valid baseline samples | 9/9, three passages × three runs |
| Mean / median end-to-end synthesis | 2993.99 / 2961.89 ms |
| Sample latency range | 2695.1–3253.4 ms |
| Sampled total-device peak memory | 1715 MiB; includes desktop/unrelated processes |
| Device memory delta during baseline | 0 MiB at sampled times; not a per-process allocation assertion |
| TensorRT conversion | Blocked at `/Range`; no plan published |
| TensorRT latency / inference memory | Unavailable, not zero |
| Optimized quality / speedup | Blocked / not claimed |

Timers include process startup, phonemization, model initialization and full
utterance audio generation; conversion, ASR and telemetry teardown are excluded.
Memory sampling has a nominal 100 ms delay plus query time, can miss short
peaks, and includes all work on physical device 0. Audio validity means finite,
nonempty, nonsilent mono samples, not intelligibility or perceptual equivalence.

Actual two-turn application validation after the failed conversion, with
`TTS_FALLBACK_BACKEND=none`, produced usable Piper audio both times:

| Turn | Observed backend | Fallback | E2E synthesis ms | Audio duration ms |
|---|---|---|---:|---:|
| Appointment confirmation | Piper | true | 2935 | 2496 |
| Goodbye | Piper | true, session sticky | 2526 | 1869 |

## Regression results and remaining issue items

- Final focused runtime/integration/benchmark plus existing TTS/Riva suite:
  **121 passed, 4 skipped**.
- Full suite: **740 passed, 4 skipped, 2 failed**. Existing unrelated failures:
  [OpenAI streaming test](../tests/test_llm.py) mocks an async context manager as
  a coroutine; [reference validation test](../tests/test_tts_benchmark.py) tries
  to synthesize the default MLX reference before rejecting the CUDA transcript,
  which requires the absent libritts model. Neither producer/test was modified.
- Full run excluding those two tests: **740 passed, 4 skipped, 2 deselected**.
- CPU-safe contracts cover conversion failure/no partial cache, native aborts
  and timeouts, version/device/library/model mismatch, corrupted cache, actual
  input tensor bytes, output validity, forced/sticky fallback and lazy imports.

Completed issue items: candidate selection, compatibility assessment, cache
compatibility check, existing fallback, documented conversion blocker, safe
mismatch/conversion-failure behavior, and no default TensorRT dependency.

Still open, deliberately **not checked off**:

1. Successful model conversion/export and a reusable real engine.
2. Actual TensorRT versus existing-backend inference comparison.
3. Measured TensorRT end-to-end inference latency and GPU memory.
4. Representative optimized-output quality passing review.

Resume only with a TensorRT-compatible Piper export/operator implementation or
an independently assessed replacement candidate. Build on this exact host,
verify different phoneme lengths and synthesis controls, capture strict
optimized latency/memory, and review short/long/number/date speech against the
original backend. Require both intelligibility/perceptual approval and a measured
end-to-end benefit before changing event defaults. A working toy network or
fallback-only audio does not satisfy those four items.