#!/usr/bin/env python3
"""Synthetic multi-caller load test for the STT -> LLM -> TTS turn pipeline.

Runs N simultaneous synthetic callers in one process through the same service
functions, executors and locks that live calls use, and reports per-stage and
end-to-end turn latency (p50/p95/max) plus failures at each concurrency level.
It does not exercise telephony transport or admission (use the sandbox for that).

Examples:
    python scripts/call_load_test.py --callers 1 2 4 --turns 3
    python scripts/call_load_test.py --callers 1 2 --audio caller.wav --language es

Run it on the target hardware with the same environment as the deployed app
(WHISPER_*, TTS_BACKEND, PIPER_*, OLLAMA_*). Results from a different machine
say nothing about the T4 host.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = (
    "I am nervous about asking for support. Where could I start?",
    "Can you explain what harm reduction means in simple words?",
    "Is there a local service that could help me this week?",
)
SAMPLE_RATE = 16000


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(values: Sequence[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "p50_s": round(percentile(values, 0.50), 4),
        "p95_s": round(percentile(values, 0.95), 4),
        "max_s": round(max(values), 4) if values else 0.0,
    }


@dataclass
class LevelResult:
    callers: int
    turns: int
    wall_s: float = 0.0
    stages: dict[str, list[float]] = field(default_factory=dict)
    turn_s: list[float] = field(default_factory=list)
    failures: dict[str, int] = field(default_factory=dict)

    def report(self) -> dict:
        completed = len(self.turn_s)
        return {
            "callers": self.callers,
            "turns_per_caller": self.turns,
            "turns_completed": completed,
            "turns_failed": sum(self.failures.values()),
            "failures": dict(sorted(self.failures.items())),
            "wall_s": round(self.wall_s, 3),
            "turns_per_second": round(completed / self.wall_s, 3) if self.wall_s else 0.0,
            "turn": summarize(self.turn_s),
            "stages": {name: summarize(values) for name, values in self.stages.items()},
        }


Stage = Callable[[], Awaitable[object]]


async def _timed(result: LevelResult, name: str, call: Stage):
    start = time.perf_counter()
    try:
        return await call()
    except Exception as exc:
        key = f"{name}:{type(exc).__name__}"
        result.failures[key] = result.failures.get(key, 0) + 1
        raise
    finally:
        result.stages.setdefault(name, []).append(time.perf_counter() - start)


async def run_level(
    callers: int,
    turns: int,
    *,
    stt: Callable[[], Awaitable[object]],
    llm: Callable[[int], Awaitable[str]],
    tts: Callable[[str], Awaitable[object]],
) -> LevelResult:
    """All callers start together; each runs *turns* sequential turns."""
    result = LevelResult(callers=callers, turns=turns)
    gate = asyncio.Event()

    async def caller(index: int) -> None:
        await gate.wait()
        for turn in range(turns):
            started = time.perf_counter()
            try:
                await _timed(result, "stt", stt)
                reply = await _timed(result, "llm", lambda: llm(index + turn))
                await _timed(result, "tts", lambda: tts(reply))
            except Exception:
                continue  # Already counted in result.failures.
            result.turn_s.append(time.perf_counter() - started)

    tasks = [asyncio.create_task(caller(i)) for i in range(callers)]
    start = time.perf_counter()
    gate.set()
    await asyncio.gather(*tasks)
    result.wall_s = time.perf_counter() - start
    return result


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise SystemExit("--audio must be 16-bit mono PCM WAV")
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    audio = samples.astype(np.float32) / 32768.0
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, SAMPLE_RATE, rate).astype(np.float32)
    return audio


async def _default_audio(language: str) -> np.ndarray:
    from scipy.signal import resample_poly

    from app.services import tts

    text = {"es": "Hola, estoy nervioso y quisiera pedir ayuda."}.get(
        language, "Hello, I am nervous and would like to ask for some help."
    )
    samples = await tts.synthesize(text, language=language)
    return resample_poly(samples, SAMPLE_RATE, tts.PIPER_SAMPLE_RATE).astype(np.float32)


async def amain(args: argparse.Namespace) -> dict:
    from app.core.config import settings
    from app.services import llm, stt, tts

    audio = _read_wav(args.audio) if args.audio else await _default_audio(args.language)

    async def do_stt():
        return await stt.transcribe(audio, args.language)

    async def do_llm(offset: int) -> str:
        prompt = PROMPTS[offset % len(PROMPTS)]
        return await llm.generate([{"role": "user", "content": prompt}], language=args.language)

    async def do_tts(text: str):
        return await tts.synthesize(text or "Okay.", language=args.language)

    for _ in range(args.warmup):  # Load models and prime caches before timing.
        await do_stt()
        await do_tts(await do_llm(0))

    levels = []
    for callers in args.callers:
        outcome = await run_level(callers, args.turns, stt=do_stt, llm=do_llm, tts=do_tts)
        levels.append(outcome.report())
        print(json.dumps(levels[-1]), flush=True)
    return {
        "config": {
            "whisper_device": settings.whisper_device,
            "whisper_model": settings.whisper_model,
            "whisper_num_workers": settings.whisper_num_workers,
            "tts_backend": settings.tts_backend,
            "piper_inprocess": settings.piper_inprocess_enabled,
            "piper_use_cuda": settings.piper_use_cuda,
            "tts_executor_workers": settings.tts_executor_workers,
            "llm_provider": settings.llm_provider,
            "language": args.language,
        },
        "levels": levels,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--callers", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--turns", type=int, default=3, help="Sequential turns per caller")
    parser.add_argument("--language", default="en", choices=["en", "es"])
    parser.add_argument("--audio", type=Path, help="16-bit mono WAV of caller speech (default: synthesized)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the full JSON report here")
    args = parser.parse_args(argv)
    if min(args.callers) < 1 or args.turns < 1:
        parser.error("--callers and --turns must be >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = asyncio.run(amain(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    failed = sum(level["turns_failed"] for level in report["levels"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
