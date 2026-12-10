#!/usr/bin/env python3
"""Compare the Riva-protocol speech NIMs (Parakeet ASR, Magpie TTS) with the
current Whisper and Piper backends using synthetic text only.

ASR mode:  synthetic sentences -> Piper audio (clean and noisy) -> Whisper and
           Riva ASR. Reports WER, per-request latency and concurrency scaling.
           Piper output is cleaner than a phone call, so WER is optimistic.
TTS mode:  synthetic sentences -> Piper and Riva TTS. Reports latency, real-time
           factor and a round-trip WER (Whisper transcribes the synthesized
           audio). Round-trip WER is an intelligibility proxy, not a naturalness
           score; listen to saved audio for subjective quality.

Run inside the app container with RIVA_ASR_SERVER / RIVA_TTS_SERVER pointing at
the NIM gRPC ports and RIVA_TIMEOUT_S=10. Requires nvidia-riva-client.

    python scripts/riva_speech_eval.py --mode asr --output out/asr.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SENTENCES = (
    "Hello, I am nervous and would like to ask for some help.",
    "What is naloxone and how would I use it if a friend overdosed?",
    "Pills from friends might have fentanyl in them, so how can I be safer?",
    "Can you explain what harm reduction means in simple words?",
    "Is there a local service that could help me this week?",
    "I do not want to stop using right now, but I want to stay alive.",
    "My friend is not breathing and his lips are blue, please help.",
    "Sometimes I feel low, but I would never act on it.",
)
SAMPLE_RATE = 16000
CONCURRENCY = (1, 4, 8, 16)


def normalise(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalise(reference), normalise(hypothesis)
    rows = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, rows[0] = rows[0], i
        for j, h in enumerate(hyp, 1):
            prev, rows[j] = rows[j], min(rows[j] + 1, rows[j - 1] + 1, prev + (r != h))
    return rows[-1] / max(len(ref), 1)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "p50_s": round(percentile(values, 0.5), 4),
        "p95_s": round(percentile(values, 0.95), 4),
        "max_s": round(max(values), 4),
    }


def add_noise(audio: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    power = float(np.mean(audio**2)) or 1e-9
    noise = rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), audio.shape)
    return np.clip(audio + noise, -1, 1).astype(np.float32)


async def piper_audio(text: str) -> tuple[np.ndarray, int]:
    from app.services import tts

    return await tts.synthesize(text, language="en"), tts.PIPER_SAMPLE_RATE


async def run_asr(args) -> dict:
    from scipy.signal import resample_poly

    from app.services import stt

    clips = []
    for i, sentence in enumerate(SENTENCES):
        samples, rate = await piper_audio(sentence)
        clean = resample_poly(samples, SAMPLE_RATE, rate).astype(np.float32)
        clips.append((sentence, "clean", clean))
        clips.append((sentence, "noisy_snr10", add_noise(clean, 10, i)))

    report: dict = {"mode": "asr", "backends": {}}
    for backend in ("whisper", "riva"):
        async def one(audio):
            started = time.perf_counter()
            result = await stt.transcribe(audio, "en", preferred_backend=backend)
            return result, time.perf_counter() - started

        for _ in range(2):  # warmup
            await one(clips[0][2])
        rows, fallbacks = [], 0
        for sentence, condition, audio in clips:
            result, elapsed = await one(audio)
            fallbacks += int(result.fallback_used)
            rows.append(
                {
                    "condition": condition,
                    "reference": sentence,
                    "hypothesis": result.text,
                    "backend": result.backend_name,
                    "fallback": result.fallback_used,
                    "wer": round(wer(sentence, result.text), 3),
                    "latency_s": round(elapsed, 4),
                }
            )
        summary = {"fallbacks": fallbacks, "rows": rows, "by_condition": {}}
        for condition in ("clean", "noisy_snr10"):
            sel = [r for r in rows if r["condition"] == condition]
            summary["by_condition"][condition] = {
                "mean_wer": round(sum(r["wer"] for r in sel) / len(sel), 3),
                "latency": stats([r["latency_s"] for r in sel]),
            }
        levels = []
        clip = clips[1][2]
        for callers in CONCURRENCY:
            started = time.perf_counter()
            outcomes = await asyncio.gather(
                *(one(clip) for _ in range(callers * 3)), return_exceptions=True
            )
            wall = time.perf_counter() - started
            ok = [o for o in outcomes if not isinstance(o, Exception)]
            levels.append(
                {
                    "concurrent": callers,
                    "requests": callers * 3,
                    "failed": len(outcomes) - len(ok),
                    "fallback": sum(int(o[0].fallback_used) for o in ok),
                    "wall_s": round(wall, 3),
                    "latency": stats([o[1] for o in ok]) if ok else None,
                }
            )
        summary["concurrency"] = levels
        report["backends"][backend] = summary
    return report


async def run_tts(args) -> dict:
    from scipy.signal import resample_poly

    from app.services import riva, stt, tts

    loop = asyncio.get_running_loop()

    async def piper(text):
        samples = await tts.synthesize(text, language="en")
        return samples, tts.PIPER_SAMPLE_RATE

    async def magpie(text):
        samples = await loop.run_in_executor(None, riva.synthesize, text, "en", 22050)
        return samples, 22050

    report: dict = {"mode": "tts", "backends": {}}
    outdir = args.audio_dir
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    for name, synth in (("piper", piper), ("riva_magpie", magpie)):
        for _ in range(2):
            await synth(SENTENCES[0])
        rows = []
        for i, sentence in enumerate(SENTENCES):
            started = time.perf_counter()
            samples, rate = await synth(sentence)
            elapsed = time.perf_counter() - started
            duration = len(samples) / rate
            audio16 = resample_poly(samples, SAMPLE_RATE, rate).astype(np.float32)
            back = await stt.transcribe(audio16, "en", preferred_backend="whisper")
            rows.append(
                {
                    "text": sentence,
                    "latency_s": round(elapsed, 4),
                    "audio_s": round(duration, 3),
                    "rtf": round(elapsed / duration, 3),
                    "roundtrip_wer": round(wer(sentence, back.text), 3),
                }
            )
            if outdir:
                import wave

                with wave.open(str(outdir / f"{name}-{i}.wav"), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)
                    wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        levels = []
        for callers in CONCURRENCY:
            started = time.perf_counter()
            times: list[float] = []

            async def timed(text):
                t0 = time.perf_counter()
                await synth(text)
                times.append(time.perf_counter() - t0)

            outcomes = await asyncio.gather(
                *(timed(SENTENCES[k % len(SENTENCES)]) for k in range(callers * 3)),
                return_exceptions=True,
            )
            wall = time.perf_counter() - started
            levels.append(
                {
                    "concurrent": callers,
                    "requests": callers * 3,
                    "failed": sum(isinstance(o, Exception) for o in outcomes),
                    "wall_s": round(wall, 3),
                    "latency": stats(times) if times else None,
                }
            )
        report["backends"][name] = {
            "mean_roundtrip_wer": round(sum(r["roundtrip_wer"] for r in rows) / len(rows), 3),
            "median_rtf": median(r["rtf"] for r in rows),
            "rows": rows,
            "concurrency": levels,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("asr", "tts"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audio-dir", type=Path, help="Save TTS WAVs for listening")
    args = parser.parse_args()
    report = asyncio.run(run_asr(args) if args.mode == "asr" else run_tts(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"mode": report["mode"], "backends": {
        k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in report["backends"].items()
    }}))


if __name__ == "__main__":
    main()
