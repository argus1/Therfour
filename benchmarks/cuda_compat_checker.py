"""Lightweight CUDA compatibility checker for local benchmark setups.

Run directly:
    python benchmarks/cuda_compat_checker.py

The script emits a JSON report suitable for quick triage on new hardware.
"""

from __future__ import annotations

import ctypes
import argparse
from importlib import metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any


def _run_cmd(cmd: list[str], timeout_s: float = 3.0) -> tuple[bool, str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
        return True, out.strip()
    except Exception as exc:
        return False, str(exc)


def _probe_nvidia_smi() -> dict[str, Any]:
    ok, header_or_err = _run_cmd(["nvidia-smi"], timeout_s=3.0)
    if not ok:
        return {
            "present": False,
            "error": header_or_err,
            "driver_version": None,
            "driver_cuda_max_version": None,
            "gpus": [],
        }

    driver_match = re.search(r"Driver Version:\s*([0-9.]+)", header_or_err)
    cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", header_or_err)

    ok_q, gpu_query = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        timeout_s=3.0,
    )
    gpus: list[dict[str, str]] = []
    if ok_q:
        for line in [ln.strip() for ln in gpu_query.splitlines() if ln.strip()]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                gpus.append({"name": parts[0], "driver_version": parts[1]})

    return {
        "present": True,
        "error": None,
        "driver_version": driver_match.group(1) if driver_match else None,
        # nvidia-smi reports the driver's maximum supported CUDA, not the runtime.
        "driver_cuda_max_version": cuda_match.group(1) if cuda_match else None,
        "gpus": gpus,
    }


def _probe_cuda_driver_api() -> dict[str, Any]:
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        return {
            "libcuda_load_ok": False,
            "libcuda_error": str(exc),
            "cuinit_code": None,
            "driver_api_version": None,
        }

    cu_init = lib.cuInit
    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int

    cu_driver_get_version = lib.cuDriverGetVersion
    cu_driver_get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cu_driver_get_version.restype = ctypes.c_int

    cuinit_code = int(cu_init(0))
    version = ctypes.c_int()
    version_code = int(cu_driver_get_version(ctypes.byref(version)))

    return {
        "libcuda_load_ok": True,
        "libcuda_error": None,
        "cuinit_code": cuinit_code,
        "driver_api_version": int(version.value) if version_code == 0 else None,
    }


def _probe_torch_in_process() -> dict[str, Any]:
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:
        return {
            "installed": False,
            "error": str(exc),
            "version": None,
            "cuda_built_version": None,
            "cuda_available": False,
            "cuda_device_count": 0,
            "cuda_device_name": None,
        }

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count())
    device_name = None
    if cuda_available and device_count > 0:
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            device_name = None

    return {
        "installed": True,
        "error": None,
        "version": str(torch.__version__),
        "cuda_built_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": cuda_available,
        "cuda_device_count": device_count,
        "cuda_device_name": device_name,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def _isolated_probe(function: str) -> dict[str, Any]:
    """Contain missing-library aborts/segfaults; do not preload torch for CT2."""
    code = (f"import runpy,json; m=runpy.run_path({str(Path(__file__).resolve())!r}); "
            f"print(json.dumps(m[{function!r}]()))")
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, timeout=30, check=False)
        if result.returncode:
            return {"error": f"probe exit {result.returncode}: {result.stderr.strip()}"}
        return json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"error": str(exc)}


def _probe_torch() -> dict[str, Any]:
    return _isolated_probe("_probe_torch_in_process")


def _probe_ctranslate2_in_process() -> dict[str, Any]:
    import ctranslate2

    return {"version": ctranslate2.__version__,
            "cuda_device_count": ctranslate2.get_cuda_device_count()}


def _probe_libraries_in_process() -> dict[str, Any]:
    """Load SONAMEs exactly as CT2 does, without fixing the user's search path."""
    libraries: dict[str, Any] = {}
    handles = []
    for name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9",
                 "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_adv.so.9",
                 "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9",
                 "libcudnn_heuristic.so.9", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            handles.append(lib)
            info: dict[str, Any] = {"load_ok": True}
            if name == "libcudnn.so.9":
                lib.cudnnGetVersion.restype = ctypes.c_size_t
                info["version"] = int(lib.cudnnGetVersion())
            if name == "libcudart.so.12":
                version = ctypes.c_int()
                code = lib.cudaRuntimeGetVersion(ctypes.byref(version))
                info["version"] = version.value if code == 0 else None
            libraries[name] = info
        except (OSError, AttributeError) as exc:
            libraries[name] = {"load_ok": False, "error": str(exc)}
    maps = Path("/proc/self/maps")
    paths = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                    if "/" in line and any(part in line for part in
                                          ("libcudnn", "libcublas", "libcudart"))}) if maps.exists() else []
    return {"libraries": libraries, "loaded_paths": paths}


def _package_versions() -> dict[str, str | None]:
    packages = {}
    for name in ("torch", "torchaudio", "ctranslate2", "faster-whisper", "f5-tts",
                 "nvidia-cudnn-cu12", "nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12",
                 "nvidia-cudnn", "nvidia-cudnn-cu13", "nvidia-cublas", "nvidia-cublas-cu13"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def _cudnn_major(version: int) -> int:
    return version // (10000 if version >= 90000 else 1000)


def run_cuda_compatibility_check() -> dict[str, Any]:
    nvidia = _probe_nvidia_smi()
    driver_api = _probe_cuda_driver_api()
    torch_info = _probe_torch()
    ct2 = _isolated_probe("_probe_ctranslate2_in_process")
    runtime = _isolated_probe("_probe_libraries_in_process")
    packages = _package_versions()

    notes: list[str] = []
    compatible = True

    if not nvidia["present"]:
        compatible = False
        notes.append("nvidia-smi not available")

    if not driver_api["libcuda_load_ok"]:
        compatible = False
        notes.append("libcuda.so.1 could not be loaded")

    cuinit_code = driver_api.get("cuinit_code")
    if cuinit_code not in (None, 0):
        compatible = False
        notes.append(f"cuInit failed with code {cuinit_code}")

    if not torch_info.get("installed"):
        compatible = False
        notes.append(f"torch unavailable: {torch_info.get('error', 'not installed')}")
    else:
        if not torch_info["cuda_built_version"]:
            compatible = False
            notes.append("torch was not built with CUDA")
        if not torch_info["cuda_available"]:
            compatible = False
            notes.append("torch.cuda.is_available() is False")

    libraries = runtime.get("libraries", {})
    whisper_notes = []
    if ct2.get("cuda_device_count", 0) < 1:
        whisper_notes.append(f"CTranslate2 cannot see a CUDA device: {ct2.get('error', ct2)}")
    version = re.match(r"(\d+)\.(\d+)", ct2.get("version", ""))
    if not version or not (4, 5) <= tuple(map(int, version.groups())) < (5, 0):
        whisper_notes.append("Use CTranslate2 >=4.5,<5 with CUDA 12 and cuDNN 9")
    for name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9",
                 "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_adv.so.9",
                 "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9",
                 "libcudnn_heuristic.so.9"):
        if not libraries.get(name, {}).get("load_ok"):
            whisper_notes.append(f"Missing/unloadable {name}: {libraries.get(name, runtime)}")
    cudnn = libraries.get("libcudnn.so.9", {}).get("version")
    if cudnn is not None and _cudnn_major(cudnn) != 9:
        whisper_notes.append(f"Expected cuDNN 9, loaded {cudnn}")
    shared_notes = []
    for package in ("nvidia-cudnn", "nvidia-cudnn-cu13", "nvidia-cublas", "nvidia-cublas-cu13"):
        if packages.get(package):
            shared_notes.append(f"Conflicting NVIDIA wheel {package}=={packages[package]}; rebuild a clean CUDA12 environment")
    torch_cudnn = torch_info.get("cudnn_version")
    if compatible and (not torch_cudnn or _cudnn_major(torch_cudnn) != 9):
        shared_notes.append(f"CUDA12 shared profile requires PyTorch cuDNN9, got {torch_cudnn}")
    if torch_info.get("cuda_built_version") and not torch_info["cuda_built_version"].startswith("12."):
        shared_notes.append("Shared profile requires a CUDA 12 PyTorch wheel")
    if cudnn and torch_cudnn and cudnn != torch_cudnn:
        shared_notes.append(f"Library shadowing: loader cuDNN {cudnn} != PyTorch cuDNN {torch_cudnn}")
    wheel = packages.get("nvidia-cudnn-cu12")
    if wheel and cudnn:
        parts = [int(p) for p in wheel.split(".")[:3]]
        expected = parts[0] * 10000 + parts[1] * 100 + parts[2]
        if cudnn != expected:
            shared_notes.append(f"Library shadowing: cuDNN wheel {wheel} != loaded runtime {cudnn}")
    remediation = []
    if whisper_notes or shared_notes or not compatible:
        remediation = [
            "Use a fresh environment with the pinned CUDA12 profile in requirements-cuda.txt; run python -m pip check.",
            "Set LD_LIBRARY_PATH BEFORE Python starts to this environment's nvidia/cublas/lib, nvidia/cudnn/lib and nvidia/cuda_runtime/lib; remove stale system CUDA/cuDNN paths.",
            "Do not symlink cuDNN8 to libcudnn.so.9 or mix CUDA11/12 wheels. See Documentation/cuDNN-compatibility.md.",
            "If libcuda/cuInit/device detection fails, check the host NVIDIA driver, GPU access and NVIDIA Container Toolkit, not pip cuDNN packages.",
        ]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
        "nvidia_smi": nvidia,
        "cuda_driver_api": driver_api,
        "torch": torch_info,
        "ctranslate2": ct2,
        "packages": packages,
        "runtime": runtime,
        "compatible_for_whisper": not whisper_notes and not shared_notes and driver_api.get("cuinit_code") == 0,
        "compatible_for_local_cuda_f5": compatible and not shared_notes,
        "compatible_for_shared_cuda": compatible and not whisper_notes and not shared_notes,
        "notes": notes + whisper_notes + shared_notes,
        "remediation": remediation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-whisper", action="store_true")
    parser.add_argument("--require-f5", action="store_true")
    parser.add_argument("--check-dependencies", action="store_true", help="Also run pip check")
    args = parser.parse_args(argv)
    report = run_cuda_compatibility_check()
    dependencies_ok = True
    if args.check_dependencies:
        dependencies_ok, detail = _run_cmd([sys.executable, "-m", "pip", "check"], timeout_s=120)
        report["dependencies"] = {"ok": dependencies_ok, "detail": detail}
    print(json.dumps(report, indent=2))
    return int(not dependencies_ok
               or (args.require_whisper and not report["compatible_for_whisper"])
               or (args.require_f5 and not report["compatible_for_local_cuda_f5"]))


if __name__ == "__main__":
    raise SystemExit(main())
