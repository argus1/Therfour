# GPU showcase telemetry (issue #10)

Opt-in, content-blind GPU capture uses the **`nvidia-smi` fallback**. No DCGM,
Python GPU package, administrator privileges, web endpoint, or additional port
is required. The CLI's baseline/viewer modes use only the standard library.

## Host discovery and fallback

Check on the actual event host, as its normal service user:

```bash
command -v dcgmi
command -v nv-hostengine
systemctl is-active nvidia-dcgm
ss -ltn '( sport = :5555 )'
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,pstate,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits
```

On the validation host, neither DCGM executable is installed, its service is
inactive, and no hostengine listens on port 5555. The unprivileged user can
read NVIDIA telemetry. No service installation or device permission changes
were made. If DCGM becomes available, it can provide a separate operator-owned
health dashboard; this implementation does **not** pretend to use DCGM or
automatically connect to its privileged management service.

## Baseline and terminal presentation

Run from the repository root with a new output name each time:

```bash
mkdir -p benchmarks/results/showcase
chmod 700 benchmarks/results/showcase
.venv/bin/python scripts/gpu_telemetry.py --duration 30 --interval 1 --output benchmarks/results/showcase/baseline.jsonl
```

Each line shows GPU index/model, utilization, used/total MiB, temperature,
P-state, limited health status, and active/completed pipeline counters. GPU
metrics are **host-wide**, including desktop/other processes. Independent CLI
capture cannot observe another process's pipeline counters. Monitor a remote
Ollama/F5 GPU on that server separately; local request activity is not proof
that the remote inference ran on this GPU.

## Existing live application

Enable these environment settings before starting the application, using a
private directory writable by its service account:

```dotenv
GPU_TELEMETRY_ENABLED=true
GPU_TELEMETRY_OUTPUT=benchmarks/results/showcase/call-demo-01.jsonl
GPU_TELEMETRY_INTERVAL_S=1
GPU_TELEMETRY_MAX_SAMPLES=3600
```

Sampling starts after model bootstrap and stops on application shutdown or
the sample cap. The default is **disabled**. Existing Compose mounts persist
the results directory; follow the existing [NVIDIA deployment guide](NVIDIA.md)
to rebuild/restart, rather than changing a running showcase unexpectedly.
Use one worker/process per output file and a new filename on every restart:
existing files and final-component symlinks are deliberately refused. Capture
startup fails if its directory is missing/unwritable; do not make it public to
work around ownership. A runtime disk/write error stops capture, not inference.

In a second terminal, as the same service account:

```bash
.venv/bin/python scripts/gpu_telemetry.py --follow benchmarks/results/showcase/call-demo-01.jsonl --duration 600
```

The viewer starts at the beginning, follows appended records, and launches no
GPU sampler. It refuses symlink paths/nonregular files, bounds record sizes,
sanitizes labels, validates numeric values and ignores arbitrary extra fields.
The real call pipeline instruments `CallSession.handle()`, `_run_turn()`,
`stt.transcribe()`, nonstreaming `llm.generate()`, and `tts.synthesize()`.
Counters are aggregate **per process**, never call/session identifiers. Completed
includes failed/cancelled operations, with a separate `failed` count. Cumulative
elapsed milliseconds include service waiting and overlapping operations, not
exclusive GPU time. Very short phases may appear only in completed counters.
Counters persist across captures in the same process, so use first/last sample
deltas for a capture window rather than interpreting totals as per-file counts.
TTS also counts synthetic input synthesis in local-call validation. The separate
streaming LLM API is not instrumented by this call-path integration.

## Synthetic call and overhead validation

With cached Whisper, a reachable Ollama model and working Piper/F5 configuration,
use the existing real-inference, synthetic-audio validator in the same process:

```bash
.venv/bin/python scripts/gpu_telemetry.py --local-call --timeout 300 --output benchmarks/results/showcase/synthetic-call.jsonl
.venv/bin/python benchmarks/gpu_telemetry_overhead.py --output-dir benchmarks/results/showcase --pairs 4 --interval 1 --limit-pct 5
```

The overhead benchmark performs one unmeasured warmup call then four off/on
pairs, reversing order on alternate pairs. Each call has two synthetic turns.
Latency includes synthetic-input TTS, silence boundary, STT, LLM and output TTS;
it excludes telemetry shutdown. The numeric-only summary reports both medians,
change percentage and the predeclared 5% threshold; a failure exits nonzero.
Do not run it against a busy production instance. It neither places a PSTN call
nor changes the serving model configuration. Set inference environment variables
as in the [local validation guide](NVIDIA-validation.md) and
[inference benchmarks](Inference-benchmarks.md); never overwrite an existing dotenv.

For the measured native-host run, temporary environment overrides selected:
cached Whisper small CUDA/float32, English, no confidence-confirmation flow or
Sherpa fallback, silence-timeout VAD, local `qwen2.5:1.5b` with GPU layers requested,
2048 context and 32 output tokens, and Piper Lessac. `PIPER_BINARY` was the absolute
venv executable; `PIPER_VOICES_CONFIG_PATH=/dev/null` explicitly selected the legacy
`PIPER_MODEL_PATH` because the default catalog names an uninstalled LibriTTS voice.
BLAS/OpenMP thread counts were one. RAG/waiting audio/call phrases were disabled.
These are synthetic validation controls, not production quality recommendations.

## Recorded result

RTX 2080 Ti, GPU 0, driver 595.99.02, one-second sampling:

| Check | Result |
| --- | --- |
| Idle baseline | 6 samples, mean query 39.257 ms; desktop utilization is not zero |
| Real-inference local call | 2 turns; 79 successful samples; all five phases seen active |
| Peak during call | 79% GPU, 2,997 MiB VRAM, 47°C |
| Mean/max query during call | 30.245 / 73.243 ms, in the background thread |
| Warm off/on median | 7.696 / 7.9655 s, **+3.50%**, below the declared 5% limit |
| Privacy audit | Fixed schemas, 0600 files; no audio, phrases, transcripts or stream IDs |

The first call included cold loading and had turn latencies 63.743 / 8.289 s;
it is not used for the overhead comparison. Eight warmed turns per condition
are illustrative, not a significance/capacity guarantee. Repeat on the event
host with its intended load. Real Twilio/PSTN validation remains separate.
Reviewed numeric evidence is in
[gpu_telemetry_issue10.json](../benchmarks/results/gpu_telemetry_issue10.json).
Raw captures remain ignored under the local issue10 results directory.

## Safety and limitations

- One subprocess at a time, two-second query timeout, minimum 0.5-second interval,
  default one-hour/3600-record cap. A slow query is never overlapped or backlogged.
  An early stop may take a final sample within the cap. No unbounded in-memory
  history, process lists, command lines or caller content are collected.
- Unsupported metrics are JSON `null`. Consumer cards often lack ECC counters:
  `health=limited` means unknown, **not healthy**. Supported ECC errors are flagged;
  zero means only no ECC errors reported, not comprehensive health. Temperature
  and P-state are observations, not DCGM diagnostics/Xid/thermal-throttle tests.
- Missing driver/executable, query timeout, malformed output and permission errors
  produce fixed status codes without stderr, exception text or CPU fallback claims.
  A successful capture can therefore contain an unavailable GPU: inspect `status`.
- Files are new-only, mode 0600; no HTTP endpoint exposes hardware/activity publicly.
  Keep the parent directory private, retain captures briefly and delete after review.
  General application logs and the original local validator's normal report are
  **not** privacy-filtered by this feature. The showcase wrappers suppress Python
  logging for synthetic validation and reconstruct only numeric summaries.
- CPU-safe parser, privacy, cancellation, bounded-threading, file-security,
  malformed-viewer and overhead-methodology tests cover this implementation.
  Full regression: 639 passed, one pre-existing OpenAI-stream test deselected.