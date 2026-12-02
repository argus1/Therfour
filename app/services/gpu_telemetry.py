"""Opt-in, content-blind GPU samples and aggregate pipeline activity.

No arguments, results, exception messages, identifiers or process lists are
recorded. NVIDIA metrics are host-wide, not attributable to an individual call.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import wraps
import io
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Awaitable, Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
PHASES = ("call", "turn", "stt", "llm", "tts")
QUERY = ("index", "name", "utilization.gpu", "memory.used", "memory.total",
         "temperature.gpu", "pstate", "ecc.errors.uncorrected.volatile.total")


class Activity:
    """Fixed-size counters shared by inference tasks and the sampler thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.enabled = False
        self.counters = {phase: {"active": 0, "completed": 0, "failed": 0,
                                 "elapsed_ms": 0.0} for phase in PHASES}

    def snapshot(self) -> dict:
        with self.lock:
            return {phase: dict(values) for phase, values in self.counters.items()}


activity = Activity()


def track(phase: str):
    """Measure an async operation without inspecting any of its content."""
    if phase not in PHASES:
        raise ValueError("Unknown telemetry phase")

    def decorate(function: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @wraps(function)
        async def measured(*args: P.args, **kwargs: P.kwargs) -> R:
            if not activity.enabled:
                return await function(*args, **kwargs)
            started = time.monotonic()
            with activity.lock:
                activity.counters[phase]["active"] += 1
            failed = True
            try:
                result = await function(*args, **kwargs)
                failed = False
                return result
            finally:
                with activity.lock:
                    values = activity.counters[phase]
                    values["active"] -= 1
                    values["completed"] += 1
                    values["failed"] += int(failed)
                    values["elapsed_ms"] += (time.monotonic() - started) * 1000
        return measured
    return decorate


def _number(value: str) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except ValueError:
        return None


def gpu_snapshot(timeout: float = 2.0) -> dict:
    """Bounded, shell-free fallback. Never serialize command output/errors."""
    started = time.monotonic()
    devices = []
    status = "ok"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(QUERY),
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        if result.returncode:
            status = "query_failed"
        else:
            for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
                if len(row) != len(QUERY) or not row[0].strip().isdigit():
                    status = "invalid_output"
                    continue
                # Bound and sanitize driver-provided labels (including terminal escapes).
                name = "".join(c for c in row[1] if c.isprintable() and c != "\x1b")[:100]
                pstate = row[6].strip()
                devices.append({
                    "index": int(row[0]), "name": name,
                    "utilization_pct": _number(row[2]), "memory_used_mib": _number(row[3]),
                    "memory_total_mib": _number(row[4]), "temperature_c": _number(row[5]),
                    "pstate": pstate if pstate in {f"P{i}" for i in range(16)} else None,
                    "ecc_uncorrected_volatile": _number(row[7]),
                    "health": "limited" if _number(row[7]) is None else (
                        "ecc_errors" if _number(row[7]) else "no_ecc_errors_reported"),
                })
            if not devices and status == "ok":
                status = "no_devices"
    except FileNotFoundError:
        status = "unavailable"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except (OSError, UnicodeError):
        status = "query_failed"
    return {"source": "nvidia-smi", "status": status, "devices": devices,
            "query_ms": round((time.monotonic() - started) * 1000, 3)}


class GPUSampler:
    """One bounded background query per interval; no inference-thread I/O.

    New files only, mode 0600, no symlink following. One owner per process;
    multi-worker applications must use distinct files/processes.
    """

    def __init__(self, output: Path, interval: float = 1.0, max_samples: int = 3600,
                 present: bool = False) -> None:
        if not math.isfinite(interval) or interval < 0.5 or max_samples < 1:
            raise ValueError("Telemetry requires interval >= 0.5s and max_samples >= 1")
        self.output = output
        self.interval = interval
        self.max_samples = max_samples
        self.present = present
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.file = None
        self.error: str | None = None

    def __enter__(self):
        with activity.lock:
            if activity.enabled:
                raise RuntimeError("Only one telemetry sampler per process is supported")
            # Do not reset counters: operations can finish after a previous capture.
            fd = os.open(self.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                self.file = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            activity.enabled = True
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="gpu-telemetry", daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.file.close()
            with activity.lock:
                activity.enabled = False
            raise
        return self

    def _sample(self) -> None:
        sample = {"schema_version": 1,
                  "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_s": round(time.monotonic() - self.started, 3),
                  **gpu_snapshot(), "activity": activity.snapshot()}
        self.file.write(json.dumps(sample, allow_nan=False) + "\n")
        self.file.flush()
        if self.present:
            print(terminal_line(sample), flush=True)

    def _run(self) -> None:
        try:
            for index in range(self.max_samples):
                started = time.monotonic()
                self._sample()
                if index + 1 == self.max_samples:
                    break
                if self.stop_event.wait(max(0.0, self.interval - (time.monotonic() - started))):
                    # Preserve short phases/calls that finish between regular samples.
                    self._sample()
                    break
        except Exception:
            self.error = "telemetry_write_failed"
        finally:
            with activity.lock:
                activity.enabled = False
            self.file.close()

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
        return False


def terminal_line(sample: dict) -> str:
    """Concise fixed-schema view; no arbitrary metadata or content formatting."""
    counters = sample["activity"]
    phases = " ".join(f"{phase}:{counters[phase]['active']}/{counters[phase]['completed']}"
                      for phase in PHASES)
    devices = " | ".join(
        f"GPU{gpu['index']} {gpu['name']} {gpu['utilization_pct']}% "
        f"VRAM {gpu['memory_used_mib']}/{gpu['memory_total_mib']}MiB "
        f"{gpu['temperature_c']}C {gpu['pstate']} health={gpu['health']}"
        for gpu in sample["devices"]
    )
    return f"{sample['elapsed_s']:7.1f}s {devices or sample['status']} | active/completed {phases}"