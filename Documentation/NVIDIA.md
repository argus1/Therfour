# NVIDIA GPU Docker deployment (issue #4)

The default deployment is CPU-only. Enable GPU access explicitly using
[docker-compose.gpu.yml](../docker-compose.gpu.yml) alongside
[docker-compose.yml](../docker-compose.yml). Both `app` and `ollama` reserve GPUs;
no privileged containers or default NVIDIA runtime are needed. Ollama chooses
its own inference device; Whisper uses CUDA/float16 in the GPU override. Piper
remains CPU-based, and an external F5 HTTP server is not accelerated by this override.

Recorded hardware/runtime outcomes and remaining acceptance gaps are in the
[Issue #4 validation record](NVIDIA-validation.md).

Whisper compute-type negotiation, bounded model-load/inference CPU recovery,
and measured multilingual CPU/CUDA performance are documented in the
[issue #6 STT validation record](Whisper-NVIDIA.md).

See [cuDNN compatibility](cuDNN-compatibility.md) for the shared CUDA12 profile,
resolved-library checks, clean setup and strict Whisper/F5 smoke validation.

For opt-in live GPU/activity capture, the private terminal showcase view, DCGM
discovery and the measured `nvidia-smi` fallback, see
[GPU telemetry](GPU-telemetry.md).

## Compatibility baseline

- Native Linux Docker Engine; recommended host: Ubuntu 22.04/24.04 x86-64.
  Use a currently maintained Engine (24+ recommended; GPU device requests
  require Engine 19.03+) and the Docker Compose v2 plugin (2.20+ recommended).
  Legacy `docker-compose` v1 and Docker Swarm are outside this guide.
- NVIDIA GPU supported by the installed driver and CUDA 12.4; Turing or newer
  (e.g. RTX 2080 Ti or T4) is the intended float16 baseline.
- NVIDIA Linux driver **550.54.14 or newer** for the CUDA 12.4 baseline.
  Install a maintained driver appropriate for your GPU. The GPU app image uses
  CUDA 12.4 cuBLAS and cuDNN 9.1 wheels with CTranslate2 4.5+ (below 5).
  Older CUDA 11/cuDNN 8 stacks are not supported by this image target.
  Ollama may ship newer CUDA runtimes: check the chosen Ollama image's driver
  requirements separately rather than assuming the app's CUDA minimum applies.
- NVIDIA Container Toolkit: install the current stable release supported by
  your distribution. Rootful Docker is the baseline; rootless configuration
  differs and must follow the NVIDIA instructions linked below.
- CPU-only builds retain amd64/arm64 support and need no driver or toolkit.
  The GPU Python wheels target Linux x86-64; ARM GPU builds are not validated.

These are deployment requirements, not a claim that the full host matrix has
been certified. Container cold-start, restart, GPU inference, and live-call
acceptance must be run on your deployment hardware before closing the issue.
Allow enough combined VRAM for Ollama and Whisper; both share the reserved GPUs.

References: [NVIDIA installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
[Docker GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/),
[faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).

## Host setup (Ubuntu/Debian)

Install Docker Engine, Compose v2, and a compatible NVIDIA driver first using
their vendor/distribution instructions. Confirm host access before proceeding:

```bash
nvidia-smi
docker version
docker compose version
```

If Docker reports socket permission denied immediately after installation,
check `id` against `id "$USER"`. A newly added `docker` group may not be active
in existing VS Code terminals. Log out/in or refresh the terminal group session
with `newgrp docker`; do not make the Docker socket world-writable. Docker group
membership grants root-equivalent host access.

Install and configure the toolkit (the daemon restart interrupts running containers):

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

Do not enable NVIDIA as Docker's default runtime: CPU deployments should remain
independent of the toolkit. For RPM distributions or rootless Docker, follow
the NVIDIA installation guide rather than the apt commands above.

## Prepare and start

From the repository root, copy `.env.example` to `.env` only if you do not
already have one. Configure Twilio credentials, `PUBLIC_HOST`, Ollama model
name, and model GGUF path as described in [README.md](../README.md). Hydrate
model stubs/download Piper voices before testing a real call. Compose sets
`OLLAMA_BASE_URL=http://ollama:11434` regardless of the host-development value.

On first boot, the app hashes the local GGUF, checks Ollama's blob store, uploads
missing content in bounded chunks, and registers the model with the current
files-based create API. Subsequent starts reuse the registered model and skip
the upload. Allow additional disk space in `ollama_data` for the imported GGUF.

```bash
test -f .env || cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail=100 app ollama
```

Optional `.env` parameters (unset values use these defaults):

| Variable | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_GPU_COUNT` | `all` | Reserve all GPUs or a positive integer count for each service |
| `GPU_WHISPER_DEVICE` | `cuda` | Use `cpu` to keep Whisper on CPU while Ollama has GPU access |
| `GPU_WHISPER_COMPUTE_TYPE` | `float16` | Use `int8_float16` to reduce Whisper GPU memory usage; `int8` for CPU |
| `INSTALL_BENCHMARK_DEPS` | `false` | Include benchmark dependencies in either image target |

Changing build parameters requires another `up --build`. Setting the GPU count
to zero does **not** disable device requests; omit the override for CPU mode.
Docker's device reservation selects visible GPU IDs; the override does not
force `NVIDIA_VISIBLE_DEVICES=all` over a specific requested count. Native CLI
configuration ignores Compose-only keys in the shared dotenv.
The base `.env` `WHISPER_DEVICE`/`WHISPER_COMPUTE_TYPE` apply only without the
GPU override. Keep the same Compose project name/directory in every command.

## Exact validation commands

The read-only [GPU visibility validator](../scripts/validate_gpu_visibility.py)
checks host prerequisites, both running GPU containers, and CTranslate2 device
visibility. It does not install packages, change Docker configuration, start
containers, or test model inference. Run it from the repository root:

```bash
python scripts/validate_gpu_visibility.py --preflight-only
# After starting the GPU stack:
python scripts/validate_gpu_visibility.py
```

It returns zero only when every requested check passes. Missing tooling, daemon
access, stopped containers, or CUDA visibility failures return nonzero with
diagnostics; do not mark runtime checklist items complete on a preflight pass.

Use both files on every GPU lifecycle command. Driver visibility alone does
not prove inference: perform all checks below after the initial cold start.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama nvidia-smi
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app nvidia-smi
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app python -c 'import ctranslate2; n=ctranslate2.get_cuda_device_count(); print("CUDA devices:", n); assert n > 0'
curl --fail http://localhost:8000/health
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama sh -c 'ollama run "$1" "Reply with hello."' sh "$(grep '^OLLAMA_MODEL=' .env | cut -d= -f2-)"
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama ps
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail=200 ollama app
```

In `ollama ps`, verify that the model's `PROCESSOR` reports GPU usage (full or
partial offload, depending on VRAM). In Ollama logs verify NVIDIA/CUDA discovery,
not merely a healthy HTTP server. App startup logs report `nvidia-smi` output,
Whisper settings, and CTranslate2 device count when CUDA/auto is requested.

Force a real Whisper model load and decode to check cuBLAS/cuDNN resolution
(this downloads the configured Whisper model on its first execution):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec -T app python - <<'PY'
import numpy as np
from faster_whisper import WhisperModel
from app.core.config import settings
model = WhisperModel(settings.whisper_model, device="cuda", compute_type=settings.whisper_compute_type)
segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en", vad_filter=False)
list(segments)  # decoding is lazy; consume it to exercise CUDA libraries
print("Whisper CUDA model load and decode passed")
PY
```

Then perform the **complete voice-call acceptance test**:

1. Expose port 8000 through your configured HTTPS endpoint/tunnel. Set the
   Twilio voice webhook to `https://<PUBLIC_HOST>/calls/inbound` (POST).
2. Call the configured number, hear the greeting, speak a benign question,
   and verify an intelligible synthesized response. Continue for multiple
   turns, end the call, and confirm the stream disconnects cleanly.
3. Inspect app logs for successful Whisper loading, transcription, Ollama
   generation, and returned audio. Check `ollama ps` and `nvidia-smi` while
   inference is running. A `/health` response or text-only simulation is not
   evidence of a completed audio call.
4. Record driver/toolkit/Engine/Compose versions, model names, device usage,
   and outcome without storing caller audio or credentials.

For automated **local synthetic audio** validation without Twilio credentials,
run the following after the model has registered and Piper voices are available:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app python scripts/validate_local_audio_call.py --output benchmarks/results/issue4-local-audio-gpu.json
```

This runs real Piper caller audio through the call-session μ-law/VAD/Whisper/
Ollama/Piper pipeline for two turns and processes a stop event. Only the local
telephone transport is replaced; no telephone number is dialed. Use English
STT (`WHISPER_LANGUAGE=en`) and disable waiting audio for this deterministic
smoke test. It is not a substitute for the PSTN/Twilio network test above.

## Restart and persistence

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml restart app ollama
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama nvidia-smi
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app nvidia-smi
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama list
curl --fail http://localhost:8000/health
```

Repeat inference and the voice-call test after restart. The named `ollama_data`
volume retains registered models; `huggingface_cache` retains downloaded Whisper
models. Local `models/`, `benchmarks/results/`, and the legacy simulation output
path `benchmarks/benchmarks/results/` are bind-mounted. `.env` remains
on the host, and benchmark dependency selection is supplied on each build from
`INSTALL_BENCHMARK_DEPS`. Configuration packaged in the image survives restart;
edits made only inside a container do not survive recreation. Store custom
benchmark configurations/results on the mounted paths, not the writable image.
Existing Chroma/RAG persistence is outside this GPU change.

The build context excludes local model weights, caches, virtual environments,
and private environment files through [.dockerignore](../.dockerignore). Models
are supplied only through the mounts. Both image targets install CPU-only
PyTorch/Torchaudio for Silero VAD; the GPU target accelerates Whisper through
CTranslate2 and the separately installed CUDA libraries, not PyTorch CUDA.

Do not run `down --volumes` or change the Compose project name if you want to
retain the named model caches. A normal `down`/`up` preserves them.

## CPU-only fallback and troubleshooting

For a small Ollama demo model, layer/context/token controls, bounded server
concurrency, CPU/partial/full-GPU benchmarks, and measured no-device recovery,
see [Ollama NVIDIA demo and CPU recovery](Ollama-NVIDIA.md).

The app falls back to CPU/int8 when CTranslate2 reports no CUDA devices or a
device-detection error, even if CUDA/float16 was requested. It does not mask
inference failures from missing libraries or exhausted VRAM. Docker GPU device
requests fail **before startup** on a host without the toolkit/GPU, so startup
fallback cannot repair an invalid GPU deployment. Recreate with the base file:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
# Ensure WHISPER_DEVICE=cpu and WHISPER_COMPUTE_TYPE=int8 in .env.
# Unset COMPOSE_FILE if your shell previously selected GPU files.
unset COMPOSE_FILE
docker compose -f docker-compose.yml config --quiet
docker compose -f docker-compose.yml up --build -d --force-recreate
curl --fail http://localhost:8000/health
docker compose -f docker-compose.yml logs --tail=100 app ollama
```

On a CPU-only host, this requests no NVIDIA devices, uses the CPU image target,
and Ollama chooses CPU inference. Repeat model generation and the voice call
to validate fallback. The default `docker compose up --build` is also CPU-safe
when `COMPOSE_FILE` is unset. `nvidia-smi` is not expected inside CPU containers.

- `could not select device driver ... [[gpu]]`: verify toolkit setup and the
  sample `docker run` above, or use the CPU deployment.
- NVML initialization/device loss after a daemon/cgroup reload: follow the
  [NVIDIA troubleshooting guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html)
  and recreate the containers; re-run visibility and inference checks.
- Missing `libcublas.so.12`/`libcudnn.so.9`: confirm the `gpu` build target was
  built and that `LD_LIBRARY_PATH` has not been overridden.
- Out of memory: select smaller models, lower GPU Whisper compute precision,
  or set `GPU_WHISPER_DEVICE=cpu` and `GPU_WHISPER_COMPUTE_TYPE=int8`.
- For reproducible benchmark comparisons, pin the Ollama image tag/digest and
  record installed Python package versions; this project retains its existing
  `ollama/ollama:latest` default.