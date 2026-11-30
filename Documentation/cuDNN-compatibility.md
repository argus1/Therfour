# CUDA/cuDNN compatibility (issue #8)

## Supported profile and inventory

Whisper uses **CTranslate2**, not PyTorch. F5 uses **PyTorch**. A working
`torch.cuda.is_available()` or `ctranslate2.get_cuda_device_count()` alone
does not prove that Whisper can load cuDNN. Ollama runs in a separate container
with its own libraries; do not copy them into the application library path.

| Consumer | CUDA user space | cuDNN | Support here |
| --- | --- | --- | --- |
| CTranslate2 >=4.5,<5 (pinned 4.7.1), faster-whisper 1.2.1 | 12 / cuBLAS 12 | 9 | Supported |
| PyTorch + torchaudio 2.5.1+cu124, F5-TTS 1.1.20 | 12.4 | 9.1.0.70 wheel (`cudnnGetVersion=90100`) | Supported Linux x86_64 demo profile |
| CPU PyTorch in default/GPU Docker targets | None | None for torch | Intentional: CPU VAD; CUDA Whisper has separate wheels |
| CTranslate2 4.4.0 | 12 | 8 | Upstream legacy workaround, not supported/tested here |
| CTranslate2 3.24.0 | 11 | 8 | Upstream legacy workaround, not supported/tested here |

Sources: [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu),
[PyTorch previous releases](https://pytorch.org/get-started/previous-versions/#v251).
The legacy CT2 versions may also conflict with modern faster-whisper's dependency
minimum; do not downgrade a single wheel in the supported environment.

The shared pins are in [requirements-cuda.txt](../requirements-cuda.txt):
cuBLAS 12.4.5.8, cuDNN 9.1.0.70, CUDA runtime 12.4.127, CT2 4.7.1 and
faster-whisper 1.2.1. The GPU [Dockerfile](../Dockerfile) consumes this same
profile and runs `pip check`; it does **not** install F5 or CUDA torch.
F5 remains an opt-in native deployment. The CUDA12.4 Linux driver baseline is
550.54.14. A newer driver's maximum CUDA capability is not the installed CUDA
runtime version: a driver advertising CUDA13 can run the CUDA12 profile.

## Setup validation

Use the target environment's Python, not an unrelated Conda/system interpreter.
The checker runs torch, CT2 and dynamic-loader probes in separate bounded
processes, so torch cannot hide CT2 library lookup problems. Native aborts,
missing wheels, timeouts and loader errors become JSON diagnostics.

```bash
.venv/bin/python benchmarks/cuda_compat_checker.py --require-whisper --require-f5 --check-dependencies
```

This reports driver/max capability, driver API initialization, actual CUDA
runtime API version, PyTorch CUDA/cuDNN versions, CT2 version/device count,
package versions, resolved library paths, missing cuDNN component libraries,
and remediation. Strict switches return nonzero on failure; without switches
the checker is informational. `--check-dependencies` additionally fails on
`pip check` errors. `compatible_for_shared_cuda` requires both engines' probes;
this is still a preflight, **not** an inference result.

Container setup validation now also runs the checker with `--require-whisper`
and `--check-dependencies` via
[scripts/validate_gpu_visibility.py](../scripts/validate_gpu_visibility.py).
CPU torch must not make a Whisper-only GPU container fail an F5 requirement.

## Clean native installation and library path

Use a new Linux x86_64 Python 3.11/3.12 virtual environment. Install matching
CUDA torch/torchaudio before F5; do not let an unconstrained install choose a
different torch/CUDA generation. No system CUDA toolkit is needed for these wheels.

```bash
python3 -m venv .venv-cuda
.venv-cuda/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv-cuda/bin/python -m pip install -r requirements.txt -r requirements-f5-cuda.txt -r requirements-cuda.txt
.venv-cuda/bin/python -m pip check
NVIDIA_SITE=$(.venv-cuda/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia")')
export LD_LIBRARY_PATH="$NVIDIA_SITE/cublas/lib:$NVIDIA_SITE/cudnn/lib:$NVIDIA_SITE/cuda_runtime/lib"
.venv-cuda/bin/python benchmarks/cuda_compat_checker.py --require-whisper --require-f5 --check-dependencies
```

Set the library path **before** launching Python. Avoid a trailing/empty path
entry (it searches the working directory). Preserve driver-injection paths
`/usr/local/nvidia/lib:/usr/local/nvidia/lib64` when using a container.
Do not append stale `/usr/local/cuda*` paths ahead of wheel directories.
Do not overwrite the user's application dotenv or system linker configuration.

On the demo host the old path loaded system cuDNN **9.22.0** and cuBLAS
**12.9.1.4** despite installed cuDNN **9.1.0.70** / cuBLAS **12.4.5.8**
wheels. PyTorch independently loaded cuDNN **9.1**. The checker rejects this
shadowed shared profile and prints the actual loaded paths. The path above
selects the pinned wheels without uninstalling the system toolkit.

The existing native environment also contains stale CUDA13 NVIDIA distribution
metadata. Library-path correction alone is **not** a certificate for that
environment: the checker conservatively rejects mixed wheel generations.
It was not uninstalled or rewritten. The fresh environment below is the
validated shared stack.

### Remediation

- **Missing `libcudnn.so.9` / component**: install the pinned CUDA requirements
  into the interpreter being executed, set the wheel library path, restart the
  process and rerun validation. Installing a wheel without exposing its library
  directory does not fix CT2 lookup. Never symlink cuDNN8 to a cuDNN9 SONAME.
- **cuDNN version mismatch/shadowing**: compare `runtime.loaded_paths`, wheel
  version and `torch.cudnn_version`; remove older/system entries from the
  process library path. Reinstall matching pins in a clean environment if
  `pip check` reports conflicts. Do not mix CUDA11/12 or arbitrary torch builds.
- **Missing driver / failed `cuInit` / no devices**: fix the host driver, GPU
  visibility or NVIDIA Container Toolkit. Pip cannot install the host driver.
- **Probe passes, model fails**: inspect smoke logs for OOM, unsupported GPU
  architecture, incompatible other Python dependencies, missing weights or
  reference audio. cuDNN preflight cannot certify model inference by itself.
- **CPU-only deployment**: omit GPU requirements/Compose override and select
  CPU Whisper / Piper. Missing CUDA is expected; do not require CUDA smoke tests.

## Strict model smoke

Pre-cache Whisper (including tokenizer), F5 and Vocos weights. Use synthetic or
consented reference audio and its exact transcript. The script runs Whisper
CUDA/float16 decoding followed by application F5 synthesis **in one child
process**, with no permitted CPU/Piper fallback. Native failures are retained
in a log, not allowed to kill the validation parent.

```bash
.venv-cuda/bin/python scripts/validate_cuda_stack.py \
  --whisper-model /path/to/local/whisper-small-snapshot \
  --reference-audio /path/to/synthetic-reference.wav \
  --reference-text 'Exact transcript of the reference.' \
  --results-dir benchmarks/results/issue8/clean-smoke
```

Artifacts: compatibility report, smoke JSON (observed Whisper device/compute
type, transcript, F5 backend/latency/fallback), synthesis WAV and combined log.
No live telephony, simultaneous full-stack capacity or human MOS is implied.

## Verified demo results — 2026-11-30

Hardware: NVIDIA GeForce RTX 2080 Ti, compute capability 7.5, 11 GiB VRAM,
driver **595.99.02**; driver API/max capability **13.2**. Actual user-space
CUDA runtime reports **12040 (12.4)**, independently of the driver maximum.

### Fresh shared environment

A new Python **3.11.18** venv (no system site-packages) was installed from the
three requirements files after installing CUDA torch/torchaudio **2.5.1+cu124**.
It ran in a disposable GPU container using executable tmpfs for the venv to
avoid duplicating ~9 GiB onto the nearly full host filesystem. Only model
caches and a synthetic reference were reused; no installed Python packages
were inherited. The running deployment was not stopped or replaced.

- `pip check`: **No broken requirements found**.
- cuDNN **9.1.0.70 / 90100**, cuBLAS **12.4.5.8**, CUDA runtime **12.4.127**,
  CT2 **4.7.1**, faster-whisper **1.2.1**, F5 **1.1.20**.
- All three compatibility flags **true**; libraries resolve inside the new
  environment's NVIDIA wheel directories, with no CUDA13 distributions.
- **Whisper small CUDA/float16** returned the complete reference sentence:
  “Take a deep breath. Small steps can help. Drink a glass of water and step
  outside.”
- The **same process**, with Whisper still resident, initialized F5 through
  application synthesis and generated finite, non-silent audio with backend
  **f5_cuda_local**, **fallback_used=false**, first synthesis **23,084 ms**.
  This includes model initialization; it is not a warm/concurrency benchmark.

The first unconstrained clean install upgraded torch to **2.15.0**, torchaudio
to **2.11.1**, and loaded cuDNN **9.26** even though the **9.1.0.70** wheel was
still installed. `pip check` passed: differently named NVIDIA distributions
can overwrite the **same library paths**. The runtime checker caught this.
The optional F5 requirements now pin torch/torchaudio and the verified F5 ML
dependency versions. The failed environment was cleared, then reinstalled and
the successful test above was run. Do not repair overlapping wheels by merely
uninstalling one owner; recreate the environment to restore coherent files.

### Final Docker image

The final GPU Docker target built successfully with the shared CUDA pins,
Python **3.11.18**, matched **torch/torchaudio 2.5.1+cpu** for VAD,
and the same CT2/faster-whisper/cuDNN/cuBLAS/runtime versions listed above.
Build-time and runtime `pip check` passed. Strict Whisper compatibility was
**true** and actual Whisper small CUDA/float16 decoded the reference sentence.
F5/shared compatibility is correctly **false** because this production image
intentionally does not include F5/CUDA torch. F5 validation used the isolated
fresh venv above, not a new supported production Docker deployment mode.

Built image ID:
`sha256:e3051a26e1f2fe0f791bbe6a2366e193e0671a179378777fd9259a3741c19700`.
The floating Python base and unconstrained non-CUDA application dependencies
are not a complete reproducible lock; both environments' full freeze records
are retained with the local evidence. Temporary validation containers/images
and their newly created build cache were removed after validation to recover
host storage; existing services, images and model volumes were preserved.

A real container invocation with its NVIDIA wheel directories removed from
`LD_LIBRARY_PATH` returned **exit 1**, named the missing `libcudnn.so.9` and
components, and printed remediation without crashing the validation parent.
Unit tests also cover incompatible versions, cross-wheel conflicts, native
abort/timeout containment, CPU torch in Whisper-only images, strict exits,
and smoke failure/stale-result handling.

Regression: **424 passed, 1 deselected** with the established Piper catalog
environment overrides. The excluded pre-existing OpenAI-stream test mocks an
async context manager incorrectly; no LLM code was changed.

Local evidence (ignored by Git) lives under `benchmarks/results/issue8/`:
`clean-compatibility.json`, `clean-freeze.txt`, clean install logs,
`clean-smoke/{compatibility.json,smoke.json,smoke.log,f5.wav}`,
`docker-build.log`, `docker-compatibility.json`, `docker-freeze.txt`,
`docker-whisper-smoke.log`, and `docker-missing-cudnn.json`.
The native corrected-path report remains a **failure** record, not a passed
native-environment claim. Copy evidence with a handoff; weights/audio are not
committed to the repository.