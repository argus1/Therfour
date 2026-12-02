"""Experimental, isolated Piper ONNX -> TensorRT CLI pilot.

No TensorRT/Piper imports occur on default application paths. Engines are built
offline, never in a call. Native parser/runtime crashes are contained in a
bounded subprocess. This intentionally measures process-per-sentence inference,
not an in-process TensorRT kernel microbenchmark.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROFILE = {"min": 8, "opt": 80, "max": 512}
SCHEMA_VERSION = 1


class PilotError(RuntimeError):
    """An unavailable or unvalidated native pilot must fall back to Piper."""


def _run(command: list[str], timeout: float) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PilotError(f"{command[0]} unavailable/timed out: {exc}") from exc
    output = result.stdout + result.stderr
    if result.returncode:
        raise PilotError(f"exit={result.returncode}\n{output[-16000:]}")
    return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(
    model_path: str, trtexec: str = "trtexec", *, timeout: float = 40,
) -> dict[str, Any]:
    """Conservative exact-host identity; driver/library updates require rebuilds.

    Runtime identity includes candidate TensorRT/CUDA shared-library paths,
    sizes and mtimes, not the driver's maximum supported CUDA version alone.
    CUDA_VISIBLE_DEVICES remapping is deliberately unsupported by this pilot.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "0"):
        raise PilotError("Pilot supports physical GPU 0 only; unset CUDA_VISIBLE_DEVICES")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise PilotError("CUDA devices are hidden")
    if os.environ.get("LD_PRELOAD"):
        raise PilotError("LD_PRELOAD is unsupported by the TensorRT pilot")
    deadline = time.monotonic() + timeout

    def probe(command: list[str], limit: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PilotError("TensorRT compatibility probe timed out")
        return _run(command, min(limit, remaining))

    binary = shutil.which(trtexec)
    if not binary:
        raise PilotError(f"TensorRT CLI not found: {trtexec}")
    binary_path = Path(binary).resolve()
    banner = probe([str(binary_path), "--help"], 15)
    version = re.search(r"TensorRT v(\d+)", banner)
    if version is None:
        raise PilotError("Cannot identify TensorRT CLI version")
    gpu = probe([
        "nvidia-smi", "--id=0",
        "--query-gpu=uuid,name,driver_version,compute_cap,memory.total", "--format=csv,noheader,nounits",
    ], 10).strip()
    dependencies = probe(["ldd", str(binary_path)], 10)
    # Recent trtexec versions dlopen libnvinfer and CUDA: ldd alone is not enough.
    inventory = probe(["ldconfig", "-p"], 10)
    candidates = set()
    for line in (dependencies + inventory).splitlines():
        if any(name in line for name in ("libnvinfer", "libnvonnxparser", "libcudart")):
            match = re.search(r"=> (/\S+)", line)
            if match:
                candidates.add(Path(match.group(1)))
            elif "not found" in line:
                raise PilotError(f"Missing runtime library: {line.strip()}")
    search_path = os.environ.get("LD_LIBRARY_PATH", "")
    for directory in search_path.split(":"):
        if directory:
            for pattern in ("libnvinfer*.so*", "libnvonnxparser*.so*", "libcudart.so*"):
                candidates.update(Path(directory).glob(pattern))
    libraries = {}
    for candidate in sorted(candidates):
        library = candidate.resolve(strict=True)
        stat = library.stat()
        libraries[str(library)] = [stat.st_size, stat.st_mtime_ns]
    model = Path(model_path).resolve(strict=True)
    return {
        "schema": SCHEMA_VERSION, "model_sha256": _sha256(model),
        "config_sha256": _sha256(Path(f"{model}.json")),
        "trtexec": str(binary_path), "trtexec_sha256": _sha256(binary_path),
        "tensorrt_version": version.group(1), "runtime_libraries": libraries,
        "library_search_path": search_path,
        "gpu": gpu, "platform": [platform.system(), platform.machine()],
        "profile": PROFILE, "precision": "fp32_no_tf32", "workspace_mib": 1024, "device": 0,
    }


def cache_paths(cache_dir: str, identity: dict[str, Any]) -> tuple[Path, Path]:
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(cache_dir)
    return root / f"piper-{key}.plan", root / f"piper-{key}.json"


def validate_engine(engine: Path, manifest: Path, identity: dict[str, Any]) -> None:
    try:
        recorded = json.loads(manifest.read_text())
        if recorded["identity"] != identity:
            raise PilotError("TensorRT engine/device/runtime/model version mismatch")
        if recorded["engine_sha256"] != _sha256(engine):
            raise PilotError("TensorRT engine checksum mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PilotError("No compatible TensorRT engine; run offline conversion") from exc


def convert(
    model_path: str, *, cache_dir: str, trtexec: str = "trtexec", timeout: float = 180,
) -> dict[str, Any]:
    """Build FP32 only, publish a complete checksummed cache or record a blocker."""
    start = time.perf_counter()
    report: dict[str, Any] = {"status": "blocked", "engine": None}
    try:
        identity = fingerprint(model_path, trtexec)
        report["identity"] = identity
        engine, manifest = cache_paths(cache_dir, identity)
        if engine.exists() and manifest.exists():
            validate_engine(engine, manifest, identity)
            report.update(status="cached", engine=str(engine))
        else:
            engine.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="build-", dir=engine.parent) as tmp:
                staged = Path(tmp) / "engine.plan"
                command = [
                    identity["trtexec"], f"--onnx={Path(model_path).resolve()}",
                    f"--saveEngine={staged}", "--skipInference", "--device=0",
                    "--memPoolSize=workspace:1024M", "--noTF32",
                ]
                config = json.loads(Path(f"{model_path}.json").read_text())
                for name, length in PROFILE.items():
                    shapes = f"input:1x{length},input_lengths:1"
                    if config.get("num_speakers", 1) > 1:
                        shapes += ",sid:1"
                    command.append(f"--{name}Shapes={shapes}")
                report["command"] = command
                report["log"] = _run(command, timeout)
                if not staged.is_file() or staged.stat().st_size == 0:
                    raise PilotError("TensorRT returned success without an engine")
                metadata = Path(tmp) / "manifest.json"
                metadata.write_text(json.dumps({
                    "identity": identity, "engine_sha256": _sha256(staged),
                }, indent=2) + "\n")
                # Metadata last: a partially published cache cannot be used.
                staged.replace(engine)
                metadata.replace(manifest)
                report.update(status="converted", engine=str(engine))
    except Exception as exc:
        report["blocker"] = str(exc)
    report["conversion_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return report


class _TrtexecSession:
    """Small ORT session adapter used only by Piper's existing phoneme pipeline."""

    def __init__(self, engine: Path, binary: str, deadline: float) -> None:
        self.engine, self.binary, self.deadline = engine, binary, deadline

    def run(self, _outputs: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        length = inputs["input"].shape[1]
        if not PROFILE["min"] <= length <= PROFILE["max"]:
            raise PilotError(f"Phoneme length {length} outside TensorRT profile {PROFILE}")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise PilotError("TensorRT synthesis timed out")
        with tempfile.TemporaryDirectory(prefix="therfour-trt-") as tmp:
            root = Path(tmp)
            files, shapes = [], []
            for name, values in inputs.items():
                target = root / f"{name}.bin"
                np.ascontiguousarray(values).tofile(target)
                files.append(f"{name}:{target}")
                shapes.append(f"{name}:" + "x".join(map(str, values.shape)))
            output_path = root / "output.json"
            _run([
                self.binary, f"--loadEngine={self.engine.resolve()}", "--device=0",
                "--shapes=" + ",".join(shapes), "--loadInputs=" + ",".join(files),
                f"--exportOutput={output_path}", "--iterations=1", "--warmUp=0", "--duration=0",
            ], remaining)
            outputs = json.loads(output_path.read_text())
            output = next(item for item in outputs if item["name"] == "output")
            samples = np.asarray(output["values"], dtype=np.float32)
            if not samples.size or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-8:
                raise PilotError("TensorRT returned empty, nonfinite or silent output")
            # Piper squeezes this tensor, so retaining singleton axes is unnecessary.
            return [samples]


def synthesize(
    text: str, *, model_path: str, cache_dir: str, trtexec: str = "trtexec",
    timeout: float = 30, options: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    """Use only a compatible offline-built engine; never silently use ORT here."""
    if not text.strip():
        raise PilotError("Cannot synthesize empty text")
    deadline = time.monotonic() + timeout
    identity = fingerprint(model_path, trtexec, timeout=timeout)
    engine, manifest = cache_paths(cache_dir, identity)
    validate_engine(engine, manifest, identity)
    # Optional dependency: imported only after a compatible engine is found.
    from piper.config import PiperConfig, SynthesisConfig
    from piper.voice import PiperVoice

    config = PiperConfig.from_dict(json.loads(Path(f"{model_path}.json").read_text()))
    session: Any = _TrtexecSession(engine, identity["trtexec"], deadline)
    voice = PiperVoice(session=session, config=config)
    opts = options or {}
    synthesis = SynthesisConfig(
        speaker_id=opts.get("speaker"), length_scale=opts.get("length_scale", 1.0),
        noise_scale=opts.get("noise_scale", 0.667), noise_w_scale=opts.get("noise_w", 0.8),
    )
    chunks = [chunk.audio_float_array for chunk in voice.synthesize(text, synthesis)]
    if not chunks:
        raise PilotError("TensorRT returned no audio chunks")
    audio = np.concatenate(chunks).astype(np.float32)
    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-8:
        raise PilotError("TensorRT returned invalid audio")
    return audio, config.sample_rate