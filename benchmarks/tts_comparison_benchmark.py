"""TTS latency and failure comparison: Piper vs F5-TTS.

Run from the repo root with the venv active:
    python benchmarks/tts_comparison_benchmark.py

Artifacts are written under TTS_RESULTS_DIR (default: the legacy CUDA results
directory). They include raw cold/warm timings and configuration, independent
MOS_<backend>_<passage>.wav files, and MOS_combined.wav with spoken labels.
Run in a fresh process for genuine process-cold first-use measurements. HTTP
cold timing measures client first use, not a remote server restart.

F5-TTS is contacted at the endpoint configured in .env (F5_TTS_ENDPOINT,
default http://localhost:8880/synthesize).  When unavailable, synthesis
attempts are recorded as failures with their error details.
"""

from __future__ import annotations

import io
import importlib
import hashlib
import json
import os
import random
import statistics
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import timezone, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

# Keep direct script execution independent of the caller's working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from benchmarks.cuda_compat_checker import run_cuda_compatibility_check
except Exception:  # pragma: no cover - fallback for direct script execution contexts
    from cuda_compat_checker import run_cuda_compatibility_check  # type: ignore[no-redef]

# ── paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(os.environ.get(
    "TTS_RESULTS_DIR",
    str(REPO_ROOT / "benchmarks" / "benchmarks" / "results" / "TTS" / "CUDA"),
)).expanduser()

_PIPER_MODEL_CANDIDATES = [
    REPO_ROOT / "models" / "piper" / "en_US-lessac-medium.onnx",
    REPO_ROOT / "models" / "en_US-lessac-medium.onnx",
]
PIPER_MODEL_PATH = os.environ.get("PIPER_MODEL_PATH", str(next(
    (p for p in _PIPER_MODEL_CANDIDATES if p.exists()), _PIPER_MODEL_CANDIDATES[0],
)))
PIPER_SAMPLE_RATE = 22050

# F5-TTS HTTP endpoint — read from env with fallback
F5_ENDPOINT = os.environ.get("F5_TTS_ENDPOINT", "http://localhost:8880/synthesize")
F5_TIMEOUT_S = float(os.environ.get("F5_TTS_TIMEOUT_S", "15"))
F5_VOICE = os.environ.get("F5_TTS_VOICE", "en_default")

# F5-TTS MLX local
F5_MLX_MODEL = os.environ.get("F5_MLX_MODEL", "lucasnewman/f5-tts-mlx")
F5_MLX_SAMPLE_RATE = 24000
F5_MLX_STEPS = int(os.environ.get("F5_MLX_STEPS", "8"))
REFERENCE_TEXT = (
    "Take a deep breath. When you feel overwhelmed, even small steps can help. "
    "Start with something simple: drink a glass of water and step outside."
)
DEFAULT_REFERENCE_PATH = RESULTS_DIR / "reference" / "piper_reference.wav"
F5_MLX_REF_AUDIO_PATH = os.environ.get("F5_MLX_REF_AUDIO_PATH", str(DEFAULT_REFERENCE_PATH))
F5_MLX_REF_AUDIO_TEXT = os.environ.get("F5_MLX_REF_AUDIO_TEXT", REFERENCE_TEXT)
_F5_MLX_REF_AUDIO_24K_PATH: str | None = None

# F5-TTS local CUDA
F5_CUDA_MODEL = os.environ.get("F5_CUDA_MODEL", "F5TTS_v1_Base")
F5_CUDA_DEVICE = os.environ.get("F5_CUDA_DEVICE", "cuda")
F5_CUDA_NFE_STEP = int(os.environ.get("F5_CUDA_NFE_STEP", "32"))
F5_CUDA_CFG_STRENGTH = float(os.environ.get("F5_CUDA_CFG_STRENGTH", "2.0"))
F5_CUDA_SPEED = float(os.environ.get("F5_CUDA_SPEED", "1.0"))
F5_CUDA_REF_AUDIO_PATH = os.environ.get("F5_CUDA_REF_AUDIO_PATH", F5_MLX_REF_AUDIO_PATH)
F5_CUDA_REF_AUDIO_TEXT = os.environ.get("F5_CUDA_REF_AUDIO_TEXT", F5_MLX_REF_AUDIO_TEXT)
F5_CUDA_SEED = int(os.environ.get("F5_CUDA_SEED", "42"))

SILENCE_DURATION_S = 2.0

# ── passages ──────────────────────────────────────────────────────────────────
PASSAGES: list[dict[str, str]] = [
    {
        "id": "easy",
        "label": "Easy",
        "text": (
            "Take a deep breath. "
            "When you feel overwhelmed, even small steps can help. "
            "Start with something simple: drink a glass of water, step outside, and notice one thing around you."
        ),
    },
    {
        "id": "moderate",
        "label": "Moderate",
        "text": (
            "Cognitive behavioral therapy teaches us to examine the link between our thoughts, feelings, and actions. "
            "By identifying and challenging unhelpful thought patterns, "
            "we can gradually shift our emotional responses and behavioral habits."
        ),
    },
    {
        "id": "difficult",
        "label": "Difficult",
        "text": (
            "Despite the considerable uncertainty surrounding the patient's prognosis "
            "and the competing recommendations from multiple specialists, "
            "the care team reached consensus on a modified treatment protocol "
            "that balanced efficacy, tolerability, and the patient's clearly stated preferences."
        ),
    },
]

WARMUP_TEXT = "Warming up the synthesis engine."
BENCHMARK_RUNS = int(os.environ.get("BENCHMARK_RUNS", "5"))


# ── result types ──────────────────────────────────────────────────────────────
@dataclass
class SynthesisResult:
    backend: str
    passage_id: str
    run_index: int
    latency_ms: float | None
    audio_bytes: int | None
    success: bool
    error: str | None = None
    phase: str = "warm"


@dataclass
class BenchmarkReport:
    timestamp_utc: str
    piper_model: str
    f5_endpoint: str
    f5_voice: str
    benchmark_runs: int
    results: list[SynthesisResult] = field(default_factory=list)

    # populated by summarise()
    summary: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    artifact_errors: dict[str, str] = field(default_factory=dict)

    def add(self, r: SynthesisResult) -> None:
        self.results.append(r)

    def summarise(self) -> None:
        for backend in ("piper", "f5", "f5_mlx", "f5_cuda_local", "polly"):
            for passage in PASSAGES:
                pid = passage["id"]
                runs = [
                    r for r in self.results
                    if r.backend == backend
                    and r.passage_id == pid
                    and r.phase == "warm"
                    and r.success
                ]
                failures = [
                    r for r in self.results
                    if r.backend == backend
                    and r.passage_id == pid
                    and r.phase == "warm"
                    and not r.success
                ]
                latencies = [r.latency_ms for r in runs if r.latency_ms is not None]
                key = f"{backend}/{pid}"
                self.summary[key] = {
                    "success_count": len(runs),
                    "failure_count": len(failures),
                    "failure_rate": (
                        len(failures) / (len(runs) + len(failures))
                        if (runs or failures) else None
                    ),
                    "p50_ms": statistics.median(latencies) if latencies else None,
                    "p95_ms": (
                        sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 2
                        else (latencies[0] if latencies else None)
                    ),
                    "mean_ms": statistics.mean(latencies) if latencies else None,
                    "min_ms": min(latencies) if latencies else None,
                    "max_ms": max(latencies) if latencies else None,
                    "failure_reasons": sorted({r.error for r in failures if r.error}),
                }


# ── piper synthesis ───────────────────────────────────────────────────────────
def _piper_voice():
    """Load piper voice (cached module-level after first call)."""
    if not hasattr(_piper_voice, "_cache"):
        import piper as piper_lib  # noqa: PLC0415
        _piper_voice._cache = piper_lib.PiperVoice.load(PIPER_MODEL_PATH)
    return _piper_voice._cache


def synthesize_piper(text: str) -> tuple[bytes, float]:
    """Return (wav_bytes, latency_ms). Raises on failure."""
    t0 = time.perf_counter()
    _seed_rngs()
    voice = _piper_voice()
    from piper.config import SynthesisConfig  # noqa: PLC0415

    # ONNX random operators keep their own state; NumPy seeding is insufficient.
    config = SynthesisConfig(length_scale=1.0, noise_scale=0.0, noise_w_scale=0.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=config)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return buf.getvalue(), latency_ms


# ── f5-tts synthesis ──────────────────────────────────────────────────────────
def synthesize_f5(text: str, voice: str = F5_VOICE) -> tuple[bytes, float]:
    """Return (raw_audio_bytes, latency_ms). Raises on failure."""
    payload = {
        "text": text,
        "voice": voice,
        "language": "en-US",
        "options": {"seed": F5_CUDA_SEED},
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=F5_TIMEOUT_S) as client:
        response = client.post(F5_ENDPOINT, json=payload)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(
            f"F5-TTS HTTP {response.status_code}: {response.text[:200]}"
        )
    content_type = response.headers.get("content-type", "").lower()
    audio_bytes = response.content
    if "application/json" in content_type:
        import base64  # noqa: PLC0415
        body = response.json()
        encoded = body.get("audio_base64") or body.get("audio") or body.get("data")
        if not encoded:
            raise RuntimeError("F5-TTS JSON response contains no audio field")
        audio_bytes = base64.b64decode(encoded)
    return audio_bytes, latency_ms


def synthesize_polly(text: str) -> tuple[bytes, float]:
    """Return (wav_bytes, latency_ms) through the application's Polly adapter.

    Latency is the full network round trip to the Polly API from this host.
    """
    from app.services import polly  # noqa: PLC0415

    t0 = time.perf_counter()
    samples, sample_rate = polly.synthesize(text)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return _pcm_float_to_wav_bytes(samples, sample_rate), latency_ms


def probe_polly_health() -> tuple[bool, str]:
    """Return (available, note) without calling Polly (no cost, no latency)."""
    try:
        boto3 = importlib.import_module("boto3")
    except ImportError:
        return False, "boto3 not installed; run: pip install -r requirements-polly.txt"
    try:
        credentials = boto3.Session().get_credentials()
    except Exception as exc:  # e.g. missing botocore[crt] for `aws login` credentials
        return False, f"AWS credential resolution failed ({type(exc).__name__}): {exc}"
    if credentials is None:
        return False, "no AWS credentials resolved (set AWS_PROFILE or credentials)"
    from app.core.config import settings  # noqa: PLC0415

    return True, (
        f"Amazon Polly voice={settings.polly_voice_id} engine={settings.polly_engine} "
        f"region={settings.polly_region}"
    )


# ── audio file helpers ────────────────────────────────────────────────────────
def _wav_bytes_to_pcm(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV to float32 PCM array + sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm, sr


def _silence(duration_s: float, sample_rate: int) -> np.ndarray:
    return np.zeros(int(duration_s * sample_rate), dtype=np.float32)


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    pcm_int16 = np.clip(pcm, -1.0, 1.0)
    pcm_int16 = (pcm_int16 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())


def _pcm_float_to_wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Encode float PCM to 16-bit mono WAV bytes."""
    pcm = np.asarray(pcm, dtype=np.float32)
    pcm_int16 = np.clip(pcm, -1.0, 1.0)
    pcm_int16 = (pcm_int16 * 32767).astype(np.int16)
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_int16.tobytes())
        return buf.getvalue()


def _seed_rngs() -> None:
    random.seed(F5_CUDA_SEED)
    np.random.seed(F5_CUDA_SEED)


def prepare_reference_audio() -> None:
    """Generate only the dedicated default reference; never modify user inputs.

    Exclusive creation also preserves a reference reused by subsequent runs.
    Explicit reference paths require explicit transcripts to avoid silent ASR
    or conditioning with an unrelated default transcript.
    """
    pairs = (
        (F5_MLX_REF_AUDIO_PATH, F5_MLX_REF_AUDIO_TEXT),
        (F5_CUDA_REF_AUDIO_PATH, F5_CUDA_REF_AUDIO_TEXT),
    )
    if (Path(F5_MLX_REF_AUDIO_PATH).resolve() == Path(F5_CUDA_REF_AUDIO_PATH).resolve()
            and F5_MLX_REF_AUDIO_TEXT != F5_CUDA_REF_AUDIO_TEXT):
        raise ValueError("The same reference audio requires the same transcript for both backends")
    if ("F5_CUDA_REF_AUDIO_PATH" in os.environ
            and F5_CUDA_REF_AUDIO_PATH != F5_MLX_REF_AUDIO_PATH
            and "F5_CUDA_REF_AUDIO_TEXT" not in os.environ):
        raise ValueError("Supply the matching F5_CUDA_REF_AUDIO_TEXT for the CUDA reference")
    for path, text in pairs:
        supplied = path != str(DEFAULT_REFERENCE_PATH) or any(
            os.environ.get(key) and Path(os.environ[key]).resolve() == Path(path).resolve()
            for key in ("F5_MLX_REF_AUDIO_PATH", "F5_CUDA_REF_AUDIO_PATH")
        )
        if supplied:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing supplied reference: {path}")
            transcript_supplied = (
                "F5_CUDA_REF_AUDIO_TEXT" in os.environ
                if path == F5_CUDA_REF_AUDIO_PATH and "F5_CUDA_REF_AUDIO_PATH" in os.environ
                else "F5_MLX_REF_AUDIO_TEXT" in os.environ
            )
            if not text.strip() or (text == REFERENCE_TEXT and not transcript_supplied):
                raise ValueError(f"Supply the matching F5_*_REF_AUDIO_TEXT for {path}")
            continue
        if text != REFERENCE_TEXT:
            raise ValueError("Default generated reference requires REFERENCE_TEXT")
        reference = Path(path)
        reference.parent.mkdir(parents=True, exist_ok=True)
        if not reference.exists():
            audio, _ = synthesize_piper(REFERENCE_TEXT)
            with reference.open("xb") as output:
                output.write(audio)


def _write_artifact(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    """Do not let legacy MOS names (or symlinks) overwrite conditioning audio."""
    if path.resolve() in {
        Path(F5_MLX_REF_AUDIO_PATH).resolve(), Path(F5_CUDA_REF_AUDIO_PATH).resolve(),
    }:
        raise ValueError(f"Artifact would overwrite reference audio: {path}")
    _write_wav(path, pcm, sample_rate)


def _prepare_f5_mlx_ref_audio_24k() -> str:
    """Return a 24kHz mono WAV path for f5-tts-mlx reference conditioning."""
    global _F5_MLX_REF_AUDIO_24K_PATH
    if _F5_MLX_REF_AUDIO_24K_PATH and os.path.exists(_F5_MLX_REF_AUDIO_24K_PATH):
        return _F5_MLX_REF_AUDIO_24K_PATH

    with wave.open(F5_MLX_REF_AUDIO_PATH, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise RuntimeError(
            f"Unsupported reference WAV sample width: {sample_width * 8} bits"
        )

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)

    if sample_rate != F5_MLX_SAMPLE_RATE:
        from scipy.signal import resample_poly  # noqa: PLC0415

        pcm = resample_poly(pcm, F5_MLX_SAMPLE_RATE, sample_rate).astype(np.float32)

    pcm_int16 = np.clip(pcm / 32768.0, -1.0, 1.0)
    pcm_int16 = (pcm_int16 * 32767).astype(np.int16)

    tmp_ref = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_ref.close()
    with wave.open(tmp_ref.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(F5_MLX_SAMPLE_RATE)
        wf.writeframes(pcm_int16.tobytes())

    _F5_MLX_REF_AUDIO_24K_PATH = tmp_ref.name
    return _F5_MLX_REF_AUDIO_24K_PATH


def _synth_label(text: str, sample_rate: int) -> np.ndarray:
    """Synthesise a spoken label via Piper and return float32 PCM."""
    audio, _ = synthesize_piper(text)
    pcm, sr = _wav_bytes_to_pcm(audio)
    if sr != sample_rate:
        from scipy.signal import resample_poly  # noqa: PLC0415
        pcm = resample_poly(pcm, sample_rate, sr).astype(np.float32)
    return pcm


def generate_mos_files(report: BenchmarkReport) -> dict[str, Path]:
    """Write independent successful backends and CUDA-first combined listening audio.

    Returns the legacy passage-to-Piper mapping; the report records all files.
    A fresh MOS failure falls back to another *successful* measured backend.
    """
    print("\n── Generating MOS audio files ──")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sample_rate = PIPER_SAMPLE_RATE
    paths: dict[str, Path] = {}
    combined_segments: list[np.ndarray] = []
    gap = _silence(SILENCE_DURATION_S, sample_rate)
    synthesizers = {
        "piper": synthesize_piper,
        "f5_cuda_local": synthesize_f5_cuda_local,
        "f5_mlx": synthesize_f5_mlx,
        "f5": synthesize_f5,
        "polly": synthesize_polly,
    }
    for passage in PASSAGES:
        pid = passage["id"]
        audio_by_backend: dict[str, np.ndarray] = {}
        for backend, synthesize in synthesizers.items():
            if backend != "piper" and not any(
                r.backend == backend and r.passage_id == pid and r.success
                and r.phase == "warm" for r in report.results
            ):
                continue
            try:
                audio, _ = synthesize(passage["text"])
                pcm, sr = _wav_bytes_to_pcm(audio)
                if sr != sample_rate:
                    from scipy.signal import resample_poly  # noqa: PLC0415
                    pcm = resample_poly(pcm, sample_rate, sr).astype(np.float32)
                path = RESULTS_DIR / f"MOS_{backend}_{pid}.wav"
                _write_artifact(path, pcm, sample_rate)
                report.artifacts[f"{backend}/{pid}"] = str(path)
                audio_by_backend[backend] = pcm
                if backend == "piper":
                    paths[pid] = path
            except Exception as exc:
                report.artifact_errors[f"{backend}/{pid}"] = str(exc)
        selected = next((name for name in ("f5_cuda_local", "f5_mlx", "f5")
                         if name in audio_by_backend), None)
        report.config.setdefault("mos_selected_backends", {})[pid] = selected
        for backend in ("piper", selected):
            if combined_segments:
                combined_segments.append(gap.copy())
            if backend in audio_by_backend:
                combined_segments.extend([
                    _synth_label(f"{backend}. {passage['label']} passage.", sample_rate),
                    audio_by_backend[backend],
                ])
            else:
                combined_segments.append(_synth_label(
                    f"{backend or 'F5-TTS'} backend not available.", sample_rate,
                ))

    combined_path = RESULTS_DIR / "MOS_combined.wav"
    _write_artifact(combined_path, np.concatenate(combined_segments), sample_rate)
    report.artifacts["combined"] = str(combined_path)
    _save_report(report)
    return paths


# ── F5-TTS MLX local synthesis ───────────────────────────────────────────────
def synthesize_f5_mlx(text: str, speed: float = 1.0) -> tuple[bytes, float]:
    """Synthesise via f5-tts-mlx (Apple Silicon / MLX). Return (wav_bytes, latency_ms)."""
    t0 = time.perf_counter()
    _seed_rngs()
    importlib.import_module("mlx.core").random.seed(F5_CUDA_SEED)
    generate = importlib.import_module("f5_tts_mlx.generate").generate

    ref_audio_path = _prepare_f5_mlx_ref_audio_24k()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        generate(
            generation_text=text,
            model_name=F5_MLX_MODEL,
            ref_audio_path=ref_audio_path,
            ref_audio_text=F5_MLX_REF_AUDIO_TEXT,
            speed=speed,
            steps=F5_MLX_STEPS,
            output_path=tmp_wav.name,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        tmp_wav.seek(0)
        wav_bytes = tmp_wav.read()

    if not wav_bytes:
        raise RuntimeError("f5-tts-mlx produced empty WAV output")
    return wav_bytes, latency_ms


def _f5_cuda_engine():
    """Load and cache local CUDA F5 engine."""
    if not hasattr(_f5_cuda_engine, "_cache"):
        from f5_tts.api import F5TTS  # noqa: PLC0415

        _f5_cuda_engine._cache = F5TTS(  # type: ignore[attr-defined]
            model=F5_CUDA_MODEL,
            device=F5_CUDA_DEVICE,
        )
    return _f5_cuda_engine._cache  # type: ignore[attr-defined]


def synthesize_f5_cuda_local(text: str) -> tuple[bytes, float]:
    """Prefer the application's sync CUDA API; retain standalone engine support.

    Older application revisions have neither this API nor CUDA settings. Do not
    monkey-patch those revisions; use F5TTS directly with the same parameters.
    """
    t0 = time.perf_counter()
    _seed_rngs()
    torch = importlib.import_module("torch")
    if F5_CUDA_DEVICE.startswith("cuda"):
        torch.cuda.synchronize(F5_CUDA_DEVICE)
    try:
        service = importlib.import_module("app.services.tts")
    except ImportError:
        # A standalone benchmark need not have the full web application stack.
        service = None
    shared = getattr(service, "_synthesize_f5_cuda_local_sync", None)
    if shared is not None:
        for key, value in {
            "model": F5_CUDA_MODEL, "device": F5_CUDA_DEVICE,
            "nfe_step": F5_CUDA_NFE_STEP, "cfg_strength": F5_CUDA_CFG_STRENGTH,
            "speed": F5_CUDA_SPEED, "ref_audio_path": F5_CUDA_REF_AUDIO_PATH,
            "ref_audio_text": F5_CUDA_REF_AUDIO_TEXT, "seed": F5_CUDA_SEED,
        }.items():
            setattr(service.settings, f"f5_cuda_{key}", value)
        pcm = np.asarray(shared(text, voice=F5_VOICE, language="en-US", options=None),
                         dtype=np.float32)
        audio = _pcm_float_to_wav_bytes(pcm, PIPER_SAMPLE_RATE)
    else:
        audio = _synthesize_f5_cuda_direct(text)
    if F5_CUDA_DEVICE.startswith("cuda"):
        torch.cuda.synchronize(F5_CUDA_DEVICE)
    return audio, (time.perf_counter() - t0) * 1000.0


def _synthesize_f5_cuda_direct(text: str) -> bytes:
    """Standalone implementation for application versions without a CUDA API."""
    engine = _f5_cuda_engine()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        wav, sample_rate, _spec = engine.infer(
            ref_file=F5_CUDA_REF_AUDIO_PATH,
            ref_text=F5_CUDA_REF_AUDIO_TEXT,
            gen_text=text,
            nfe_step=F5_CUDA_NFE_STEP,
            cfg_strength=F5_CUDA_CFG_STRENGTH,
            speed=F5_CUDA_SPEED,
            seed=F5_CUDA_SEED,
            file_wave=tmp_wav.name,
        )

        tmp_wav.seek(0)
        wav_bytes = tmp_wav.read()

    if not wav_bytes:
        # Defensive fallback: encode returned numpy waveform directly.
        wav_bytes = _pcm_float_to_wav_bytes(np.asarray(wav, dtype=np.float32), int(sample_rate))

    if not wav_bytes:
        raise RuntimeError("local f5-tts CUDA produced empty WAV output")
    return wav_bytes


# ── check f5 availability ─────────────────────────────────────────────────────
def probe_f5_mlx_health() -> tuple[bool, str]:
    """Return (available, note). Checks whether f5-tts-mlx is importable."""
    try:
        importlib.import_module("f5_tts_mlx")
        return True, f"f5-tts-mlx installed (model: {F5_MLX_MODEL})"
    except ImportError:
        return False, "f5-tts-mlx not installed — run: pip install f5-tts-mlx"


def probe_f5_http_health() -> tuple[bool, str]:
    """Return (available, note). Check F5-TTS HTTP endpoint."""
    try:
        # A non-synthesizing probe must not consume the first-use measurement.
        r = httpx.get(F5_ENDPOINT, timeout=1.0)
        if r.status_code < 500:
            return True, f"F5-TTS HTTP service at {F5_ENDPOINT}"
    except Exception:
        pass
    return False, f"F5-TTS HTTP not available at {F5_ENDPOINT}"


def probe_f5_cuda_local_health(cuda_report: dict[str, Any]) -> tuple[bool, str]:
    """Return (available, note). Checks whether local CUDA F5 is likely runnable."""
    if not cuda_report.get("compatible_for_local_cuda_f5", False):
        notes = "; ".join(cuda_report.get("notes", [])[:2])
        return False, f"CUDA compatibility failed ({notes})"

    if not os.path.exists(F5_CUDA_REF_AUDIO_PATH):
        return False, f"Missing F5_CUDA_REF_AUDIO_PATH at {F5_CUDA_REF_AUDIO_PATH}"

    try:
        import f5_tts  # noqa: PLC0415, F401
    except Exception as exc:
        return False, f"f5-tts not importable ({exc})"

    return True, f"local f5-tts CUDA ready (model={F5_CUDA_MODEL}, device={F5_CUDA_DEVICE})"


# ── main benchmark loop ───────────────────────────────────────────────────────
def _measure_phase(report: BenchmarkReport, backend: str, synthesize, phase: str) -> None:
    """Time the whole first use (including imports/load), never just inference."""
    start = time.perf_counter()
    try:
        audio, _ = synthesize(WARMUP_TEXT)
        report.add(SynthesisResult(
            backend, "first_use", -1, (time.perf_counter() - start) * 1000,
            len(audio), True, phase=phase,
        ))
    except Exception as exc:
        report.add(SynthesisResult(
            backend, "first_use", -1, (time.perf_counter() - start) * 1000,
            None, False, str(exc), phase=phase,
        ))


def _save_report(report: BenchmarkReport) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"TTS_benchmark_raw_{report.timestamp_utc}.json"
    with path.open("w", encoding="utf-8") as output:
        json.dump(asdict(report), output, indent=2)


def run_benchmark() -> BenchmarkReport:
    if BENCHMARK_RUNS < 1:
        raise ValueError("BENCHMARK_RUNS must be positive")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = BenchmarkReport(
        timestamp_utc=ts,
        piper_model=PIPER_MODEL_PATH,
        f5_endpoint=F5_ENDPOINT,
        f5_voice=F5_VOICE,
        benchmark_runs=BENCHMARK_RUNS,
    )

    report.config = {
        "seed": F5_CUDA_SEED, "results_dir": str(RESULTS_DIR),
        "passages": PASSAGES, "warmup_text": WARMUP_TEXT,
        "cold_scope": "process first use; HTTP excludes remote server initialization",
        "piper_model": PIPER_MODEL_PATH,
        "piper_options": {"length_scale": 1.0, "noise_scale": 0.0, "noise_w_scale": 0.0},
        "f5_cuda": {
            "model": F5_CUDA_MODEL, "device": F5_CUDA_DEVICE,
            "nfe_step": F5_CUDA_NFE_STEP, "cfg_strength": F5_CUDA_CFG_STRENGTH,
            "speed": F5_CUDA_SPEED, "seed": F5_CUDA_SEED,
            "ref_audio_path": F5_CUDA_REF_AUDIO_PATH,
            "ref_audio_text": F5_CUDA_REF_AUDIO_TEXT,
        },
        "f5_mlx": {"model": F5_MLX_MODEL, "steps": F5_MLX_STEPS,
                   "ref_audio_path": F5_MLX_REF_AUDIO_PATH,
                   "ref_audio_text": F5_MLX_REF_AUDIO_TEXT},
        "f5_http": {"endpoint": F5_ENDPOINT, "timeout_s": F5_TIMEOUT_S,
                    "seed_enforcement": "server-dependent"},
    }
    # Piper must be measured before reference preparation or spoken labels load it.
    _measure_phase(report, "piper", synthesize_piper, "cold")
    _measure_phase(report, "piper", synthesize_piper, "warmup")
    prepare_reference_audio()
    report.config["reference_sha256"] = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in {F5_MLX_REF_AUDIO_PATH, F5_CUDA_REF_AUDIO_PATH}
    }

    # ── F5-TTS availability probes ────────────────────────────────────────────
    cuda_report = run_cuda_compatibility_check()
    cuda_ok = bool(cuda_report.get("compatible_for_local_cuda_f5", False))
    print(
        "── CUDA compatibility … "
        f"{'ok' if cuda_ok else 'UNAVAILABLE'} — "
        f"torch_cuda={cuda_report.get('torch', {}).get('cuda_available', False)}"
    )

    print("── Probing local f5-tts CUDA …", end=" ", flush=True)
    f5_cuda_available, f5_cuda_probe_note = probe_f5_cuda_local_health(cuda_report)
    print(f"{'available' if f5_cuda_available else 'UNAVAILABLE'} — {f5_cuda_probe_note}")

    print("── Probing f5-tts-mlx …", end=" ", flush=True)
    f5_mlx_available, f5_mlx_probe_note = probe_f5_mlx_health()
    print(f"{'available' if f5_mlx_available else 'UNAVAILABLE'} — {f5_mlx_probe_note}")

    print(f"── Probing F5-TTS HTTP at {F5_ENDPOINT} …", end=" ", flush=True)
    f5_http_available, f5_http_probe_note = probe_f5_http_health()
    print(f"{'available' if f5_http_available else 'UNAVAILABLE'} — {f5_http_probe_note}")

    f5_available = f5_cuda_available or f5_mlx_available or f5_http_available
    f5_probe_note = (
        f5_cuda_probe_note
        if f5_cuda_available
        else (f5_mlx_probe_note if f5_mlx_available else f5_http_probe_note)
    )

    print("── Probing Amazon Polly …", end=" ", flush=True)
    polly_available, polly_probe_note = probe_polly_health()
    print(f"{'available' if polly_available else 'UNAVAILABLE'} — {polly_probe_note}")

    report.config.update({
        "cuda_compatibility": cuda_report,
        "f5_any_available": f5_available, "f5_any_probe_note": f5_probe_note,
        "availability": {
            "f5_cuda_local": {"available": f5_cuda_available, "note": f5_cuda_probe_note},
            "f5_mlx": {"available": f5_mlx_available, "note": f5_mlx_probe_note},
            "f5": {"available": f5_http_available, "note": f5_http_probe_note},
            "polly": {"available": polly_available, "note": polly_probe_note},
        },
    })
    for backend, available, synthesize in (
        ("f5_cuda_local", f5_cuda_available, synthesize_f5_cuda_local),
        ("f5_mlx", f5_mlx_available, synthesize_f5_mlx),
        ("f5", f5_http_available, synthesize_f5),
        ("polly", polly_available, synthesize_polly),
    ):
        if available:
            _measure_phase(report, backend, synthesize, "cold")
            _measure_phase(report, backend, synthesize, "warmup")

    # ── Benchmark runs ────────────────────────────────────────────────────────
    for passage in PASSAGES:
        pid = passage["id"]
        text = passage["text"]
        label = passage["label"]
        print(f"\n── Passage: {label} ({len(text)} chars) ──")

        for run in range(BENCHMARK_RUNS):
            # Piper
            try:
                wav_bytes, latency_ms = synthesize_piper(text)
                report.add(SynthesisResult(
                    backend="piper",
                    passage_id=pid,
                    run_index=run,
                    latency_ms=latency_ms,
                    audio_bytes=len(wav_bytes),
                    success=True,
                ))
                print(f"  piper run {run}: {latency_ms:.1f} ms  {len(wav_bytes)//1024} KB")
            except Exception as exc:
                report.add(SynthesisResult(
                    backend="piper",
                    passage_id=pid,
                    run_index=run,
                    latency_ms=None,
                    audio_bytes=None,
                    success=False,
                    error=str(exc),
                ))
                print(f"  piper run {run}: FAILED — {exc}")

            # F5-TTS MLX local
            if f5_mlx_available:
                try:
                    audio_bytes, latency_ms = synthesize_f5_mlx(text)
                    report.add(SynthesisResult(
                        backend="f5_mlx",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=latency_ms,
                        audio_bytes=len(audio_bytes),
                        success=True,
                    ))
                    print(f"  f5_mlx run {run}: {latency_ms:.1f} ms  {len(audio_bytes)//1024} KB")
                except Exception as exc:
                    report.add(SynthesisResult(
                        backend="f5_mlx",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=None,
                        audio_bytes=None,
                        success=False,
                        error=str(exc),
                    ))
                    print(f"  f5_mlx run {run}: FAILED — {exc}")
            else:
                report.add(SynthesisResult(
                    backend="f5_mlx",
                    passage_id=pid,
                    run_index=run,
                    latency_ms=None,
                    audio_bytes=None,
                    success=False,
                    error=f"f5-tts-mlx not available: {f5_mlx_probe_note}",
                ))

            # F5-TTS local CUDA (PyTorch)
            if f5_cuda_available:
                try:
                    audio_bytes, latency_ms = synthesize_f5_cuda_local(text)
                    report.add(SynthesisResult(
                        backend="f5_cuda_local",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=latency_ms,
                        audio_bytes=len(audio_bytes),
                        success=True,
                    ))
                    print(f"  f5_cuda run {run}: {latency_ms:.1f} ms  {len(audio_bytes)//1024} KB")
                except Exception as exc:
                    report.add(SynthesisResult(
                        backend="f5_cuda_local",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=None,
                        audio_bytes=None,
                        success=False,
                        error=str(exc),
                    ))
                    print(f"  f5_cuda run {run}: FAILED — {exc}")
            else:
                report.add(SynthesisResult(
                    backend="f5_cuda_local",
                    passage_id=pid,
                    run_index=run,
                    latency_ms=None,
                    audio_bytes=None,
                    success=False,
                    error=f"local f5-tts CUDA not available: {f5_cuda_probe_note}",
                ))

            # F5-TTS HTTP (kept for completeness; usually not available in this env)
            if f5_http_available:
                try:
                    audio_bytes, latency_ms = synthesize_f5(text)
                    report.add(SynthesisResult(
                        backend="f5",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=latency_ms,
                        audio_bytes=len(audio_bytes),
                        success=True,
                    ))
                    print(f"  f5_http run {run}: {latency_ms:.1f} ms  {len(audio_bytes)//1024} KB")
                except Exception as exc:
                    report.add(SynthesisResult(
                        backend="f5",
                        passage_id=pid,
                        run_index=run,
                        latency_ms=None,
                        audio_bytes=None,
                        success=False,
                        error=str(exc),
                    ))
                    print(f"  f5_http run {run}: FAILED — {exc}")

            # Amazon Polly (network call; opt-in via available credentials)
            if polly_available:
                try:
                    audio_bytes, latency_ms = synthesize_polly(text)
                    report.add(SynthesisResult(
                        "polly", pid, run, latency_ms, len(audio_bytes), True,
                    ))
                    print(f"  polly run {run}: {latency_ms:.1f} ms  {len(audio_bytes)//1024} KB")
                except Exception as exc:
                    report.add(SynthesisResult(
                        "polly", pid, run, None, None, False, str(exc),
                    ))
                    print(f"  polly run {run}: FAILED — {exc}")

    report.summarise()

    _save_report(report)
    print(f"\n── Raw results saved → TTS_benchmark_raw_{ts}.json")

    # print summary table
    print("\n── Summary ──")
    fmt = "{:<20} {:<12} {:>10} {:>10} {:>10} {:>10} {:>8}"
    print(fmt.format("backend/passage", "successes", "mean_ms", "p50_ms", "p95_ms", "max_ms", "fail%"))
    print("─" * 90)
    for key, s in report.summary.items():
        fail_pct = f"{s['failure_rate']*100:.0f}%" if s["failure_rate"] is not None else "N/A"
        mean = f"{s['mean_ms']:.1f}" if s["mean_ms"] is not None else "—"
        p50 = f"{s['p50_ms']:.1f}" if s["p50_ms"] is not None else "—"
        p95 = f"{s['p95_ms']:.1f}" if s["p95_ms"] is not None else "—"
        mx = f"{s['max_ms']:.1f}" if s["max_ms"] is not None else "—"
        print(fmt.format(key, str(s["success_count"]), mean, p50, p95, mx, fail_pct))

    return report


if __name__ == "__main__":
    report = run_benchmark()
    generate_mos_files(report)
    print("\nDone.")
